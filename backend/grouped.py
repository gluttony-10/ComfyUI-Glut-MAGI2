"""Grouped expert projections for single-device inference.

Inputs are already sorted by expert. The CUDA path uses a small table of row
tiles, so a busy expert never pads unrelated experts to its token count.
"""
import logging
from operator import index

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_devices = set()
_failed_swiglu = set()

if triton is not None:
    @triton.jit
    def _grouped_kernel(X, W, Y, Tiles,
                        N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc, mask=row[:, None] < end)


    @triton.jit
    def _grouped_swiglu_kernel(X, W, Y, Tiles, XIdx,
                               N: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                               HAS_IDX: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (F // BN)
        col = pid % (F // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        if HAS_IDX:
            xrow = tl.load(XIdx + row, mask=row < end, other=0)
        else:
            xrow = row
        acc_g = tl.zeros((BM, BN), tl.float32)
        acc_u = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + xrow[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            bg = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            bu = tl.load(base + (col[:, None] + F) * K + (kk[None, :] + t * BK))
            acc_g = tl.dot(a, tl.trans(bg), acc_g)
            acc_u = tl.dot(a, tl.trans(bu), acc_u)
        # Match the BF16 rounding of the unfused [gate | up] intermediate.
        g = tl.minimum(acc_g.to(tl.bfloat16).to(tl.float32), 7.0)
        u = tl.clamp(acc_u.to(tl.bfloat16).to(tl.float32), -7.0, 7.0)
        v = g * (1.0 / (1.0 + tl.exp(-1.702 * g))) * (u + 1.0)
        tl.store(Y + row[:, None] * F + col[None, :], v.to(tl.bfloat16),
                 mask=row[:, None] < end)


    @triton.jit
    def _swiglu7_kernel(Pairs, Out, count, D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        # Each source row is [gate | up]. Only gate has an unbounded lower tail.
        src = i + i // D * D
        gate = tl.load(Pairs + src, mask=i < count, other=0.0).to(tl.float32)
        up = tl.load(Pairs + src + D, mask=i < count, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out + i, v, mask=i < count)


    @triton.jit
    def _index_add_scaled_kernel(ACC, IDX, Y, SCALE, M,
                                 D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_d * BD + tl.arange(0, BD)
        mask = rows < M
        idx = tl.load(IDX + rows, mask=mask, other=0)
        sc = tl.load(SCALE + rows, mask=mask, other=0.0)
        y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        tl.atomic_add(ACC + idx[:, None] * D + cols[None, :], y * sc[:, None], mask=mask[:, None])


def swiglu7(pair, *, fast=True):
    """Apply MAGI-2's clamped SwiGLU in FP32, returning the input dtype."""
    if pair.ndim < 1 or not pair.shape[-1] or pair.shape[-1] % 2:
        raise ValueError("SwiGLU expects two equal projections along the last axis")
    if (fast and triton is not None and pair.is_cuda and pair.device not in _failed_swiglu
            and pair.dtype == torch.bfloat16 and pair.is_contiguous()
            and 0 < pair.numel() < 2**31 and not (torch.is_grad_enabled() and pair.requires_grad)
            and torch.cuda.get_device_capability(pair.device)[0] >= 8):
        try:
            d = pair.shape[-1] // 2
            with torch.cuda.device(pair.device):
                out = pair.new_empty((*pair.shape[:-1], d))
                _swiglu7_kernel[(triton.cdiv(out.numel(), 1024),)](
                    pair, out, out.numel(), d, 1024, num_warps=4)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_swiglu.add(pair.device)
            log.warning("MAGI-2 Triton SwiGLU unavailable on %s, using PyTorch: %s", pair.device, exc)
    gate, up = pair.chunk(2, dim=-1)
    gate, up = gate.float().clamp(max=7.0), up.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(pair.dtype)


def index_add_scaled(acc, idx, y, scale, *, fast=True):
    """acc[idx] += y * scale row-wise; fused Y decode/scale into the scatter for BF16 CUDA."""
    rows, d = y.shape
    if (fast and triton is not None and y.is_cuda and y.device not in _failed_devices
            and y.dtype == torch.bfloat16 and acc.dtype == torch.float32
            and y.is_contiguous() and acc.is_contiguous() and idx.dtype == torch.int64
            and scale.dtype == torch.float32 and idx.is_contiguous() and scale.is_contiguous()
            and rows and d % 128 == 0 and rows * d < 2**31
            and torch.cuda.get_device_capability(y.device)[0] >= 8):
        try:
            bm, bd = 64, 128
            with torch.cuda.device(y.device):
                _index_add_scaled_kernel[(triton.cdiv(rows, bm), d // bd)](
                    acc, idx, y, scale, rows, d, bm, bd, num_warps=4)
            return acc
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(y.device)
            log.warning("MAGI-2 Triton index_add unavailable on %s, using PyTorch: %s", y.device, exc)
    acc.index_add_(0, idx, y.float().mul_(scale[:, None]))
    return acc


class _Groups:
    """One routed row batch. Share its tile map across gate/up and down."""

    def __init__(self, counts):
        self.counts = tuple(index(n) for n in counts)
        if any(n < 0 for n in self.counts):
            raise ValueError("Expert row counts cannot be negative")
        self.rows = sum(self.counts)
        self.bm = 32 if self.rows <= len(self.counts) * 32 else 64
        self.table = self.stream = None
        self.extra_tables = {}

    def _make_table(self, device, bm):
        tiles, offset = [], 0
        for i, count in enumerate(self.counts):
            end = offset + count
            tiles.extend((start, end, i) for start in range(offset, end, bm))
            offset = end
        tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=True)
        return tab.to(device, non_blocking=True)

    def device_table(self, device, bm=None):
        # Keep the table local to this batch and stream. Portable execution
        # never builds a table or allocates pinned host memory.
        stream = torch.cuda.current_stream(device)
        if bm is None or bm == self.bm:
            if self.table is None or self.stream != stream:
                self.table = self._make_table(device, self.bm)
                self.stream = stream
            return self.table
        key = (stream, bm)
        entry = self.extra_tables.get(key)
        if entry is None:
            entry = self._make_table(device, bm)
            self.extra_tables[key] = entry
        return entry


def prepare_groups(counts):
    """Prepare a reusable per-batch grouping from a CPU list of row counts."""
    return counts if isinstance(counts, _Groups) else _Groups(counts)


def _fast(x, w, groups):
    _, n, k = w.shape
    bk = 64
    bm, bn, warps = groups.bm, 128, 4
    if n >= 512 and n % 256 == 0 and k >= 1024 and groups.rows >= 4096:
        # Wider output tiles reuse each activation row across a larger N slice
        # for the wide down projections.
        bm, bn, warps = 128, 256, 8
    with torch.cuda.device(x.device):
        tab = groups.device_table(x.device, bm if bm != groups.bm else None)
        out = x.new_empty((x.shape[0], n))
        _grouped_kernel[(len(tab) * (n // bn),)](
            x, w, out, tab, n, k, bm, bn, bk, num_warps=warps, num_stages=3)
    return out


def _fast_swiglu(x, w, groups, row_index=None):
    _, n, k = w.shape
    f = n // 2
    bn, bk = 64, 32
    with torch.cuda.device(x.device):
        tab = groups.device_table(x.device)
        out = x.new_empty((groups.rows, f))
        idx = row_index if row_index is not None else x
        _grouped_swiglu_kernel[(len(tab) * (f // bn),)](
            x, w, out, tab, idx, n, k, f, groups.bm, bn, bk,
            row_index is not None, num_warps=4, num_stages=4)
    return out


def grouped_swiglu(x, w, counts, *, fast=True, row_index=None):
    """grouped_mm(x, w) followed by swiglu7, fused in one CUDA kernel when possible.

    With ``row_index``, the M input rows are gathered from ``x`` by index inside
    the fused kernel instead of materializing a gathered copy."""
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[2]:
        raise ValueError(f"Expected x[M,K] and w[E,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device or x.dtype != w.dtype:
        raise ValueError("Inputs and weights must share a dtype and device")
    groups = prepare_groups(counts)
    counts = groups.counts
    if row_index is not None:
        if row_index.ndim != 1 or row_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a 1-D integer row index")
        if (row_index.device != x.device or row_index.dtype != torch.int64
                or not row_index.is_contiguous()):
            row_index = row_index.to(device=x.device, dtype=torch.int64).contiguous()
    rows = len(row_index) if row_index is not None else x.shape[0]
    if len(counts) != w.shape[0] or groups.rows != rows:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    _, n, k = w.shape
    if (fast and triton is not None and x.is_cuda and x.device not in _failed_devices
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and x.numel() and n and n % 256 == 0 and k % 64 == 0
            and max(x.numel(), w.numel(), rows * k, rows * n) < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        try:
            return _fast_swiglu(x, w, groups, row_index)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 Triton expert projection unavailable on %s, using PyTorch: %s", x.device, exc)
    if row_index is not None:
        x = x.index_select(0, row_index)
    return swiglu7(grouped_mm(x, w, groups, fast=fast), fast=fast)


def _portable(x, w, counts):
    # Avoid a second output-sized allocation for cat().
    out = x.new_empty((x.shape[0], w.shape[1]))
    start = 0
    for i, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end], w[i].T, out=out[start:end])
            start = end
    return out


def grouped_mm(x, w, counts, *, fast=True):
    """Apply [E,N,K] expert weights to consecutive groups of [M,K] tokens.

    counts is a CPU sequence of E row counts or prepare_groups output. Fast mode
    accelerates aligned BF16 inference on supported CUDA cards. Other devices
    use one PyTorch matmul per nonempty expert.
    """
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[2]:
        raise ValueError(f"Expected x[M,K] and w[E,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device or x.dtype != w.dtype:
        raise ValueError("Inputs and weights must share a dtype and device")
    groups = prepare_groups(counts)
    counts = groups.counts
    if len(counts) != w.shape[0] or groups.rows != x.shape[0]:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad) and counts:
        return torch.cat([torch.nn.functional.linear(a, b) for a, b in zip(x.split(counts), w)])
    _, n, k = w.shape
    if (fast and triton is not None and x.is_cuda and x.device not in _failed_devices
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and x.numel() and n and n % 128 == 0 and k % 64 == 0
            and max(x.numel(), w.numel(), x.shape[0] * n) < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        try:
            return _fast(x, w, groups)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 Triton expert projection unavailable on %s, using PyTorch: %s", x.device, exc)
    return _portable(x, w, counts)
