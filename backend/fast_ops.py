"""Fused Triton kernels for the streaming MAGI-2 inference path.

Every kernel preserves the FP32 accumulation order and dtypes of the
reference PyTorch code; unsupported devices or layouts fall back to it.
"""
from __future__ import annotations

import logging

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

failed = set()
_norm_rope_failed = set()
log = logging.getLogger(__name__)


def _usable(x):
    return (triton is not None and x.is_cuda and x.dtype == torch.bfloat16
            and x.is_contiguous() and x.numel() > 0
            and x.device not in failed
            and torch.cuda.get_device_capability(x.device)[0] >= 8)


if triton is not None:
    @triton.jit
    def _rms_norm_kernel(X, W, Out, D: tl.constexpr, BLOCK: tl.constexpr,
                         EPS: tl.constexpr, HAS_W: tl.constexpr, OUT_F32: tl.constexpr):
        row = tl.program_id(0)
        base = row * D
        acc = tl.zeros((BLOCK,), tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            v = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
            acc += v * v
        r = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / D + EPS)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            v = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
            y = v * r
            if HAS_W:
                y = y * tl.load(W + cols, mask=mask, other=0.0)
            if OUT_F32:
                tl.store(Out + base + cols, y, mask=mask)
            else:
                tl.store(Out + base + cols, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hc_mixed_kernel(S, Pre, Out, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
        t = tl.program_id(0)
        cb = tl.program_id(1)
        cols = cb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < C
        base = S + t * (N * C)
        acc = tl.zeros((BLOCK,), tl.float32)
        for j in range(N):
            p = tl.load(Pre + t * N + j).to(tl.float32)
            w = (1.0 / (1.0 + tl.exp(-p))).to(tl.bfloat16).to(tl.float32)
            v = tl.load(base + j * C + cols, mask=mask, other=0.0).to(tl.float32)
            acc += w * v
        tl.store(Out + t * C + cols, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hc_post_kernel(S, Out, HPost, HRes, C: tl.constexpr, BLOCK: tl.constexpr):
        t = tl.program_id(0)
        cb = tl.program_id(1)
        cols = cb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < C
        base = S + t * (4 * C)
        s0 = tl.load(base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Out + t * C + cols, mask=mask, other=0.0).to(tl.float32)
        for i in range(4):
            hp = tl.load(HPost + t * 4 + i).to(tl.float32)
            hb = HRes + t * 16 + i * 4
            acc = tl.load(hb + 0).to(tl.float32) * s0
            acc += tl.load(hb + 1).to(tl.float32) * s1
            acc += tl.load(hb + 2).to(tl.float32) * s2
            acc += tl.load(hb + 3).to(tl.float32) * s3
            acc += hp * ov
            tl.store(base + i * C + cols, acc.to(tl.bfloat16), mask=mask)


    @triton.jit
    def _norm_rope_kernel(Raw, Weight, Rope, Pos, Out,
                          H: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr,
                          OFFSET: tl.constexpr, BH: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        hb = tl.program_id(1) * BH
        heads = hb + tl.arange(0, BH)
        dd = tl.arange(0, D // 2)
        pos = tl.load(Pos + row)
        base = Raw + row * STRIDE + OFFSET
        x1 = tl.load(base + heads[:, None] * D + dd[None, :]).to(tl.float32)
        x2 = tl.load(base + heads[:, None] * D + (dd[None, :] + D // 2)).to(tl.float32)
        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
        r = 1.0 / tl.sqrt(ss / D + EPS)
        w1 = tl.load(Weight + dd)
        w2 = tl.load(Weight + dd + D // 2)
        y1 = x1 * r[:, None] * w1[None, :]
        y2 = x2 * r[:, None] * w2[None, :]
        sin = tl.load(Rope + pos * D + dd)
        cos = tl.load(Rope + pos * D + dd + D // 2)
        o1 = (y1 * cos[None, :] - y2 * sin[None, :]).to(tl.bfloat16)
        o2 = (y2 * cos[None, :] + y1 * sin[None, :]).to(tl.bfloat16)
        ob = Out + pos * (H * D) + heads[:, None] * D
        tl.store(ob + dd[None, :], o1)
        tl.store(ob + dd[None, :] + D // 2, o2)


    @triton.jit
    def _attn_gate_kernel(Att, Gates, Pos, Out,
                          H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr):
        row = tl.program_id(0)
        hb = tl.program_id(1) * BH
        heads = hb + tl.arange(0, BH)
        dd = tl.arange(0, D)
        pos = tl.load(Pos + row)
        g = tl.load(Gates + row * H + heads)
        v = tl.load(Att + pos * (H * D) + heads[:, None] * D + dd[None, :]).to(tl.float32)
        y = (v * g[:, None]).to(tl.bfloat16)
        tl.store(Out + row * (H * D) + heads[:, None] * D + dd[None, :], y)


def _bf16_block(d):
    return 1024 if d >= 1024 else (256 if d >= 256 else 128)


def norm_rope(raw, weight, rope, pos, out, heads, dim, offset, eps=1e-6):
    """Fuse per-head RMSNorm + RoPE of one slice of ``raw`` into ``out[pos]``."""
    if (triton is None or not raw.is_cuda or raw.dtype != torch.bfloat16
            or not raw.is_contiguous() or raw.device in _norm_rope_failed
            or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or out.device != raw.device or out.shape[1:] != (heads, dim)
            or weight.dtype != torch.float32 or not weight.is_contiguous()
            or weight.numel() != dim or rope.dtype != torch.float32
            or not rope.is_contiguous() or rope.shape[-1] != dim
            or rope.device != raw.device or pos.dtype != torch.int64
            or not pos.is_contiguous() or pos.device != raw.device
            or pos.shape[0] != raw.shape[0]
            or dim % 2 or dim > 256 or heads <= 0):
        return False
    bh = 8 if heads >= 8 and heads % 8 == 0 else 1
    try:
        with torch.cuda.device(raw.device):
            _norm_rope_kernel[(raw.shape[0], heads // bh)](
                raw, weight, rope, pos, out, heads, dim, raw.shape[1],
                offset, bh, float(eps), num_warps=4)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _norm_rope_failed.add(raw.device)
        log.warning("MAGI-2 Triton norm_rope unavailable on %s: %s", raw.device, exc)
        return False


def attn_gate(att, gates, pos, out, heads, dim):
    """Gather attention rows by ``pos``, apply the per-head sigmoid gate, cast BF16."""
    if (triton is None or not att.is_cuda or att.dtype != torch.bfloat16
            or not att.is_contiguous() or att.device in _norm_rope_failed
            or out.device != att.device or out.dtype != torch.bfloat16
            or not out.is_contiguous() or out.shape != (gates.shape[0], heads * dim)
            or gates.device != att.device or gates.dtype != torch.float32
            or not gates.is_contiguous() or gates.shape[1] != heads
            or pos.device != att.device or pos.dtype != torch.int64
            or not pos.is_contiguous() or pos.shape[0] != gates.shape[0]
            or att.shape[1:] != (heads, dim) or heads <= 0 or dim <= 0):
        return False
    bh = 8 if heads >= 8 and heads % 8 == 0 else 1
    try:
        with torch.cuda.device(att.device):
            _attn_gate_kernel[(gates.shape[0], heads // bh)](
                att, gates, pos, out, heads, dim, bh, num_warps=4)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _norm_rope_failed.add(att.device)
        log.warning("MAGI-2 Triton attn_gate unavailable on %s: %s", att.device, exc)
        return False


def rms_norm(x, weight, eps, out_dtype):
    """x [..., D] contiguous BF16 -> RMSNorm (optional FP32 weight [D]) in out_dtype."""
    if not _usable(x) or x.device in failed or triton is None:
        return None
    if weight is not None and (weight.dtype != torch.float32 or not weight.is_contiguous()
                               or weight.numel() != x.shape[-1]):
        return None
    d = x.shape[-1]
    if d <= 0 or d > 65536 or x.numel() // d > 2 ** 31 // max(d, 1):
        return None
    try:
        out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        with torch.cuda.device(x.device):
            _rms_norm_kernel[(x.numel() // d,)](
                x, weight if weight is not None else x, out,
                d, _bf16_block(d), float(eps), weight is not None,
                out_dtype == torch.float32, num_warps=4)
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        failed.add(x.device)
        log.warning("MAGI-2 Triton rms_norm unavailable on %s: %s", x.device, exc)
        return None


def hc_pre(s, weight, bias, n, c, eps=1e-6, sinkhorn_iters=20, route_scale=1.0):
    """HyperConnection.pre: streams s [T, n, c] -> (h_post, h_res, mixed)."""
    if not _usable(s) or s.shape[1:] != (n, c) or weight.dtype != torch.float32 or not weight.is_contiguous():
        return None
    t = s.shape[0]
    x = rms_norm(s.view(t, n * c), None, eps, torch.float32)
    if x is None:
        x = s.view(t, n * c).float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    h = torch.nn.functional.linear(x, weight) + bias
    pre, post, res = h.split([n, n, n * n], dim=-1)
    m = torch.softmax(res.view(t, n, n), dim=-1) + 1e-12
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
    mixed = hc_mixed(s, pre.contiguous(), n, c)
    if mixed is None:
        return None
    return (2 * torch.sigmoid(post)).to(torch.bfloat16), m.to(torch.bfloat16), mixed


def hc_mixed(s, pre, n, c):
    """einsum("tn,tnc->tc", sigmoid(pre).bf16.float(), s.float()).bf16"""
    t = s.shape[0]
    if not _usable(s) or s.shape[1:] != (n, c) or pre.shape != (t, n) or pre.dtype != torch.float32:
        return None
    block = 1024 if c >= 1024 else (256 if c >= 256 else 128)
    if c % 16 or not pre.is_contiguous() or t == 0:
        return None
    try:
        out = torch.empty((t, c), device=s.device, dtype=torch.bfloat16)
        with torch.cuda.device(s.device):
            _hc_mixed_kernel[(t, triton.cdiv(c, block))](
                s, pre, out, c, n, block, num_warps=4)
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        failed.add(s.device)
        log.warning("MAGI-2 Triton mHC mix unavailable on %s: %s", s.device, exc)
        return None


def hc_post_inplace(s, out, h_post, h_res, n, c):
    """s <- einsum("tij,tjc->tic", h_res, s) + h_post * out, in FP32 then BF16."""
    t = s.shape[0]
    if n != 4 or (not _usable(s) or not _usable(out) or s.shape[1:] != (n, c)
            or out.shape != (t, c) or h_post.shape != (t, n) or h_res.shape != (t, n, n)
            or h_post.dtype != torch.bfloat16 or h_res.dtype != torch.bfloat16
            or not h_post.is_contiguous() or not h_res.is_contiguous() or t == 0):
        return False
    block = 1024 if c >= 1024 else (256 if c >= 256 else 128)
    try:
        with torch.cuda.device(s.device):
            _hc_post_kernel[(t, triton.cdiv(c, block))](
                s, out, h_post, h_res, c, block, num_warps=4)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        failed.add(s.device)
        log.warning("MAGI-2 Triton mHC post unavailable on %s: %s", s.device, exc)
        return False
