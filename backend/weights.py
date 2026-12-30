"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .unpack import fast_unpack

_GIB = 1024**3
_MIN_CACHE_BYTES = 1024**2
PREFETCH_WORKERS = 4
PREFETCH_DEPTH = 4
_SMALL_CACHE_MAX = 512 * 1024**2
_SMALL_VRAM_RESERVE = 13 * _GIB
_VRAM_BASE_RESERVE = 8 * _GIB
_LOG = logging.getLogger(__name__)
_ATTENTION_BACKENDS = ("Default", "FlashAttention-2", "SageAttention", "Sol Sparse", "Spark Sparse")
_BACKEND_RESERVE_PER_TOKEN = {
    "Default": 0,
    "FlashAttention-2": 20 * 1024,
    "Flash H8": 20 * 1024,
    "SageAttention": 32 * 1024,
    "Sol Sparse": 20 * 1024,
    "Spark Sparse": 24 * 1024,
    "Spark": 24 * 1024,
}


def activation_reserve_gb(tokens, cfg=None, attention_backend="Default"):
    """Estimate the VRAM needed by activations + temporaries at ``tokens`` rows.

    The streaming layers keep several full-sequence tensors alive at the attention
    peak (residual streams, branch input, Q/K/V, attended output) plus sequence
    bookkeeping (text Rows are small, but coords/RoPE/time features scale with the
    row count).  The 8 GiB baseline headroom covers the default 640x352/5 s workload;
    longer or higher-resolution sequences need a proportional reserve so HostCache
    stops caching packed weights before the sampling peak.  Always keep the old
    8 GiB floor so the measured fast preset is unchanged for small requests.
    """
    if not tokens:
        return _VRAM_BASE_RESERVE / _GIB
    if cfg is not None:
        hidden = cfg.hidden_size * cfg.mhc_config.num_stream * 2
        branch = cfg.hidden_size * 2
        attention = (2 * cfg.num_heads_q * cfg.head_dim + 2 * cfg.num_heads_kv * cfg.head_dim) * 2
        text = cfg.text_in_channels * 2
        per_token = hidden + branch + attention + text + 2048
    else:
        per_token = 128 * 1024
    # 1 GiB for chunked dense projections/attention scratch plus 25% safety.
    needed = 1.0 + tokens * per_token * 1.25 / _GIB
    reserve = max(_VRAM_BASE_RESERVE / _GIB, needed)
    extra = _BACKEND_RESERVE_PER_TOKEN.get(attention_backend, 0)
    return reserve + (tokens * extra / _GIB if tokens and extra else 0.0)


def _container_available(root=Path("/sys/fs/cgroup")):
    """Bound cache growth by the pod's memory limit, including reclaimable cache."""
    if not root.is_dir():
        return None
    try:
        # Docker with a private cgroup namespace exposes this process's limits
        # at the mount root. Honour v1 mounts on older Linux hosts as well.
        if (root / "memory.max").is_file():
            limit = (root / "memory.max").read_text().strip()
            if limit == "max":
                return None
            used = int((root / "memory.current").read_text())
            reclaimable = "inactive_file"
        else:
            root = root / "memory"
            limit = (root / "memory.limit_in_bytes").read_text()
            used = int((root / "memory.usage_in_bytes").read_text())
            reclaimable = "total_inactive_file"
        stats = dict(row.split() for row in (root / "memory.stat").read_text().splitlines())
        return max(0, int(limit) - used + min(used, int(stats.get(reclaimable, 0))))
    except (OSError, ValueError):
        return None


def _host_headroom():
    import psutil
    available = psutil.virtual_memory().available
    pod = _container_available()
    if pod is not None:
        available = min(available, pod)
    # Leave space for the OS, file cache, transient pinned batches and other apps.
    return max(0, available - 8 * _GIB)


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: int = 0
    vram_cache_gb: int = 0
    attention_backend: str = "Default"
    spark_keep_percent: int = 50

    def __post_init__(self):
        if min(self.ram_cache_gb, self.vram_cache_gb) < 0:
            raise ValueError("Cache sizes cannot be negative")
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")
        if self.attention_backend not in _ATTENTION_BACKENDS:
            raise ValueError(f"Unknown attention backend {self.attention_backend!r}")
        if not 1 <= int(self.spark_keep_percent) <= 100:
            raise ValueError("spark_keep_percent must be between 1 and 100")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                raise ValueError(f"Shard and index disagree for {name}")
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def unpack(fmt, data):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    fused = fast_unpack(fmt, data)
    if fused is not None:
        return fused
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class HostCache:
    """Hold packed tensors across steps in optional VRAM and host memory budgets.

    Use a fixed set of weights, as rotating LRU caches have no hits with
    repeated sequential passes over a model larger than host RAM.
    """
    def __init__(self, budget_gb, vram_gb=0, device="cpu", reserve_gb=0):
        self.remaining = int(budget_gb * _GIB)
        self.device = torch.device(device)
        self.vram_remaining = 0
        self.small_remaining = 0
        self.vram_reserve = 0
        self._guard_vram = False
        self._vram_stopped = False
        if vram_gb and self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(self.device)
            self.vram_reserve = max(_VRAM_BASE_RESERVE, int(float(reserve_gb) * _GIB))
            headroom = min(free + torch.cuda.memory_reserved(self.device), total * fraction)
            headroom -= torch.cuda.memory_allocated(self.device) + self.vram_reserve
            budget = int(max(0, min(vram_gb * _GIB, headroom)))
            # Small dense weights are re-read for every chunk and every step;
            # keep them resident and share only the remainder between banks.
            if budget >= 24 * _GIB:
                self.small_remaining = min(budget, _SMALL_VRAM_RESERVE)
                budget -= self.small_remaining
            self.vram_remaining = budget
            self._guard_vram = True
        self.tensors = {}
        self.frozen = False
        self.ram_used = self.vram_used = 0

    def limits_gib(self):
        """Effective startup budgets. Host headroom is also checked on every insertion."""
        ram = min(self.remaining, _host_headroom()) if self.remaining else 0
        return ram / _GIB, self.vram_remaining / _GIB

    def used_gib(self):
        # A safety stop can zero a remaining budget without using it.
        return self.ram_used / _GIB, self.vram_used / _GIB

    def _vram_room_ok(self, nbytes):
        """Honor the live activation reserve before growing the packed-weight cache."""
        if not self._guard_vram:
            return True
        if self._vram_stopped:
            return False
        free, total = torch.cuda.mem_get_info(self.device)
        fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(self.device)
        available = min(free + torch.cuda.memory_reserved(self.device), total * fraction)
        available -= torch.cuda.memory_allocated(self.device)
        if available - nbytes >= self.vram_reserve:
            return True
        self._vram_stopped = True
        self.vram_remaining = 0
        self.small_remaining = 0
        _LOG.warning(
            "Stopping MAGI-2 VRAM cache growth to reserve %.2f GiB for activations",
            self.vram_reserve / _GIB,
        )
        return False

    def get(self, handle, key):
        if key in self.tensors:
            return self.tensors[key]
        value = handle.get_tensor(key)
        if value.nbytes < _MIN_CACHE_BYTES:
            return value
        small = value.nbytes <= _SMALL_CACHE_MAX
        if small and value.nbytes <= self.small_remaining and self._vram_room_ok(value.nbytes):
            try:
                uploaded = None
                load_to = getattr(handle, "load_to", None)
                if load_to is not None and value.nbytes >= 8 << 20:
                    uploaded = load_to(key, self.device)
                self.tensors[key] = value.to(self.device) if uploaded is None else uploaded
                self.small_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.small_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if self.frozen:
            return value
        if value.nbytes <= self.vram_remaining and self._vram_room_ok(value.nbytes):
            try:
                uploaded = None
                load_to = getattr(handle, "load_to", None)
                if load_to is not None and value.nbytes >= 8 << 20:
                    uploaded = load_to(key, self.device)
                self.tensors[key] = value.to(self.device) if uploaded is None else uploaded
                self.vram_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if value.nbytes > self.remaining:
            return value
        if _host_headroom() < value.nbytes:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            # A later, smaller tensor can still fit in the GPU cache.
            self.remaining = 0
            self.frozen = self.vram_remaining < _MIN_CACHE_BYTES
            return value
        self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        self.ram_used += value.nbytes
        return self.tensors[key]


class Matrix:
    """Readers refer to a live CPU memory map. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape, cache=None):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]
        self.parts = [cache.get(handle, name) if cache else handle.get_tensor(name) for name in names]
        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8")

    def read(self, begin, end, pin=False):
        result = []
        for i, t in enumerate(self.parts):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


@lru_cache(maxsize=8)
def _copy_stream(device):
    # Reuse the same CUDA allocator pool for all heads, layers and steps.
    return torch.cuda.Stream(device=device)


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    The producer owns one copy stream for the layer. The main thread waits
    only for the current batch, and records the consuming stream so CUDA's
    allocator cannot reuse a buffer before the GEMM input has been decoded.
    """
    SLOTS = 4

    def __init__(self, gate, down, device, prefetch):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self.pool = None
        self.slots = None
        self.slot_events = None
        self.slot_capacity = 0
        self._slot_lock = None

    def __enter__(self):
        if self.stream is not None:
            self.pool = ThreadPoolExecutor(max_workers=PREFETCH_WORKERS, thread_name_prefix="magi-read")
            import threading
            self._slot_lock = threading.Lock()
            self.slots = [[] for _ in range(self.SLOTS)]
            self.slot_events = [None] * self.SLOTS
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        if self.slot_events is not None:
            for event in self.slot_events:
                if event is not None:
                    event.synchronize()
        self.slots = None

    def _prepare_slot(self, rows):
        """Allocate reusable pinned staging buffers sized for ``rows`` experts."""
        if rows <= self.slot_capacity:
            return
        with self._slot_lock:
            if rows <= self.slot_capacity:
                return
            for event in self.slot_events:
                if event is not None:
                    event.synchronize()
            banks = []
            for bank in (self.gate, self.down):
                parts = []
                for t in bank.parts:
                    parts.append(torch.empty((rows,) + tuple(t.shape[1:]),
                                             dtype=t.dtype, pin_memory=True))
                banks.append(parts)
            self.slots = [banks for _ in range(self.SLOTS)]
            self.slot_events = [None] * self.SLOTS
            self.slot_capacity = rows

    def _stage_slot(self, span, slot):
        a, b = span
        rows = b - a
        if rows > self.slot_capacity:
            self._prepare_slot(rows)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            old = self.slot_events[slot]
            if old is not None:
                old.synchronize()
            data = []
            for bank, slot_parts in zip((self.gate, self.down), self.slots[slot]):
                group = []
                for buf, t in zip(slot_parts, bank.parts):
                    dst = buf[:rows]
                    dst.copy_(t[a:b])
                    group.append(dst.to(self.device, non_blocking=True))
                data.append(tuple(group))
            self.slot_events[slot] = self.stream.record_event()
            return tuple(data), self.slot_events[slot]

    def _can_slot(self, span):
        if self.slot_capacity and span[1] - span[0] <= self.slot_capacity:
            return True
        for bank in (self.gate, self.down):
            for i, t in enumerate(bank.parts):
                if bank.fmt == "asym_w4a8_int8" and i == 3:
                    return False
                if bank.fmt == "nvfp4" and i == 2 and not bank.bank:
                    return False
        return True

    def _transfer(self, span, keep=None):
        a, b = span
        pin = self.stream is not None
        data = []
        for bank in (self.gate, self.down):
            group = []
            raw = bank.read(a, b, pin)
            for t in raw:
                if keep is not None and pin and t.device.type == "cpu":
                    keep.append(t)
                group.append(t.to(self.device, non_blocking=pin))
            data.append(tuple(group))
        return tuple(data)

    @torch.inference_mode()
    def _stage(self, span):
        keep = []
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            data = self._transfer(span, keep)
            event = self.stream.record_event()
        event.synchronize()
        del keep
        return data, event

    def batches(self, spans, depth=None):
        if depth is None:
            depth = PREFETCH_DEPTH
        if not spans:
            return iter(())
        if self.pool is None:
            return (self._transfer(span) for span in spans)
        return _Batches(self, spans, depth)


class _Batches:
    """Depth-limited prefetch iterator; submits the first stages immediately."""

    def __init__(self, reader, spans, depth):
        from collections import deque
        self.reader, self.spans, self.depth = reader, list(spans), depth
        self.pending = deque()
        self.nxt = 0
        self.slot_next = 0
        self.consumer = None
        self.use_slots = (reader.stream is not None
                          and all(t.device.type == "cpu" for bank in (reader.gate, reader.down) for t in bank.parts)
                          and all(reader._can_slot(s) for s in self.spans))
        self._fill()

    def _submit(self):
        if self.nxt == len(self.spans):
            return
        span = self.spans[self.nxt]
        self.nxt += 1
        if self.use_slots:
            slot = self.slot_next % self.reader.SLOTS
            self.slot_next += 1
            self.pending.append(self.reader.pool.submit(self.reader._stage_slot, span, slot))
        else:
            self.pending.append(self.reader.pool.submit(self.reader._stage, span))

    def _fill(self):
        while len(self.pending) < self.depth:
            before = self.nxt
            self._submit()
            if self.nxt == before:
                break

    def __iter__(self):
        return self

    def __next__(self):
        self._fill()
        if not self.pending:
            raise StopIteration
        result = self.pending.popleft().result()
        if self.use_slots:
            batch, ready = result
        else:
            batch, ready = result
        self._submit()
        if self.consumer is None:
            self.consumer = torch.cuda.current_stream(self.reader.device)
        self.consumer.wait_event(ready)
        for group in batch:
            for t in group:
                t.record_stream(self.consumer)
        return batch
