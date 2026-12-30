"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import fast_ops
from . import magi2 as m
from .grouped import grouped_mm, grouped_swiglu, index_add_scaled, prepare_groups, swiglu7
from .lora import apply_lora
from .magi2_config import load_config
from .weights import BankReader, HostCache, Matrix, Swap, activation_reserve_gb, inspect_checkpoint, rotate, unpack

log = logging.getLogger(__name__)


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    for i, size in enumerate(sizes):
        for offset in range(0, size, step):
            n = min(size - offset, step)
            yield slice(start + offset, start + offset + n), i, [n if j == i else 0 for j in range(len(sizes))]
        start += size


class Projector(torch.nn.Module):
    def __init__(self, source, matrix, lora=None):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality
        self.lora = lora

    def weight_for(self, kind, device):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        weight = self.matrix.materialize(i*d, (i+1)*d, device)
        return apply_lora(weight, self.lora, i, rotated=self.matrix.rotated)

    def forward(self, x, step):
        # Split/merge projections have one weight across all modalities.
        weight = self.weight_for(0, x.device)
        out = x.new_empty(len(x), self.out_features)
        for src, dst in zip(x.split(step), out.split(step)):
            torch.mm(rotate(src) if self.matrix.rotated else src, weight.T, out=dst)
        return out


def _load(handle, module, prefix, device, cache=None, lora=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        adapter = lora.get(prefix + name) if lora else None
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix, adapter))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            setattr(obj, "source_" + attr, Matrix(handle, prefix + name, param.shape, cache))
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = gate_up.weight_for(i, x.device) if hasattr(gate_up, "weight_for") else g.materialize(i*n, (i+1)*n, x.device)
        right = down.weight_for(i, x.device) if hasattr(down, "weight_for") else p.materialize(i*d, (i+1)*d, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            pair = F.linear(rotate(a) if g.rotated else a, left)
            h = swiglu7(pair, fast=options.fast_grouped_mm)
            del pair
            projected = rotate(h) if p.rotated else h
            if add_to is None:
                torch.mm(projected, right.T, out=b)
            else:
                b.add_(torch.mm(projected, right.T))
            del projected
            del h
        del left, right
    return result


def _experts(moe, x, options, interrupt):
    """Route one head at a time, then load paired gate/up and down tiles in expert order."""
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    batch = options.experts_per_batch
    # All spans are known up front, so the prefetcher can run across head
    # boundaries instead of stalling at each new head.
    spans = [(h * E + i, h * E + min(E, i + batch))
             for h in range(H) for i in range(0, E, batch)]
    with BankReader(gate, down, x.device, prefetch) as reader:
        return _heads(moe, options, interrupt, reader, src, out, routing, bias, spans, batch)


def _heads(moe, options, interrupt, reader, src, out, routing, bias, spans, batch):
    rows, H, d = src.shape
    E = moe.num_experts
    gate, down = reader.gate, reader.down
    batches = reader.batches(spans)
    per_head = (E + batch - 1) // batch
    # Route every head before the first host sync so the GPU keeps working
    # while the reader fills its prefetch ring.
    routes = []
    for h in range(H):
        head = src[:, h]
        scores = torch.sigmoid(F.linear(head.float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        counts = torch.bincount(flat, minlength=E)
        routes.append((order // moe.top_k, weights.flatten()[order], counts))
        del scores, flat, ids, order
    all_counts = torch.stack([c for _, _, c in routes]).cpu().tolist()
    for h in range(H):
        interrupt()
        head = src[:, h]
        tokens, weights, _ = routes[h]
        counts = all_counts[h]
        if gate.rotated:
            head = rotate(head)
        acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of pinned host reads.
        events = []
        for bi in range(per_head):
            gs, ds = next(batches)
            i = bi * batch
            lengths = counts[i:min(E, i + batch)]
            end = begin + sum(lengths)
            idx = tokens[begin:end]
            if not any(lengths):
                begin = end
                del gs, ds
                continue
            if len(events) >= 4:
                events.pop(0).synchronize()
            wg = unpack(gate.fmt, gs)
            wd = unpack(down.fmt, ds)
            if down.rotated:
                # (h H) W^T = h (W H^T)^T: rotate the smaller expert bank once
                # per batch instead of rotating every token row.
                wd = rotate(wd)
            # Bound the FP32 SwiGLU temporaries and keep each chunk's expert
            # working set inside L2.
            limit = max(2048, options.token_chunk * 4)
            for offset in range(0, len(idx), limit):
                take = idx[offset:offset+limit]
                size = lengths
                if len(idx) > limit:
                    size, cursor = [], 0
                    for n in lengths:
                        size.append(max(0, min(cursor+n, offset+limit) - max(cursor, offset)))
                        cursor += n
                groups = prepare_groups(size)
                hidden = grouped_swiglu(head, wg, groups, fast=options.fast_grouped_mm, row_index=take)
                y = grouped_mm(hidden, wd, groups, fast=options.fast_grouped_mm)
                scale = weights[begin+offset:begin+offset+len(take)]
                index_add_scaled(acc, take, y, scale, fast=options.fast_grouped_mm)
                del hidden, y
            if reader.stream is not None:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del wg, wd, gs, ds
            begin = end
        out[:, h].copy_(acc)
        del acc, head
        routes[h] = None
    return out.flatten(1)


def _mlp(module, x, ctx, options, interrupt):
    for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
        x[sl].copy_(module.pre_norm(x[sl], sizes))
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    routed = _experts(module.moe_mlp, module.split_linear(x, options.token_chunk), options, interrupt)
    routed = module.merge_linear(routed, options.token_chunk)
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options)
    _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options, add_to=shared)
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    gates = x.new_empty((len(x), H), dtype=torch.float32)
    q = x.new_empty((len(x), H, D))
    k = x.new_empty((len(x), G, D))
    v = torch.empty_like(k)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    active = -1
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device)
            active = idx
        rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = F.linear(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w)
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = ctx.perm[sl]
        midx = kind if a.q_norm.num_modality > 1 else 0
        wq = a.q_norm.weight.float()
        wk = a.k_norm.weight.float()
        if wq.numel() > D:
            wq = wq.view(-1, D)[midx]
            wk = wk.view(-1, D)[midx]
        fused = (fast_ops.norm_rope(raw, wq, rope, pos, q, H, D, 0, a.q_norm.eps)
                 and fast_ops.norm_rope(raw, wk, rope, pos, k, G, D, a.q_size, a.k_norm.eps))
        if not fused:
            coord = rope[pos]
            qr = qr.contiguous()
            kr = kr.contiguous()
            q[pos] = m.apply_rope(a.q_norm(qr.view(-1, H, D), sizes), coord)
            k[pos] = m.apply_rope(a.k_norm(kr.view(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del qr, kr, vr, raw, w, rows
    attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid,
                                      backend=options.attention_backend,
                                      spark_keep_percent=options.spark_keep_percent)
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device)
            active = idx
        pos_t = ctx.perm[sl]
        g_slice = gates[sl]
        part = x.new_empty((g_slice.shape[0], H * D), dtype=torch.bfloat16)
        if not fast_ops.attn_gate(attended, g_slice, pos_t, part, H, D):
            part = attended[pos_t].float().mul_(g_slice[:, :, None]).flatten(1).bfloat16()
        torch.mm(rotate(part) if a.linear_proj.matrix.rotated else part, w.T, out=x[sl])
    return x


_DTYPES = {"I8": torch.int8, "U8": torch.uint8, "F32": torch.float32,
           "BF16": torch.bfloat16, "F16": torch.float16, "I64": torch.int64}
_PAGE = 4096
_UPLOAD_CHUNK = 16 * 1024 * 1024
_UPLOAD_POOL = None
_ODIRECT = getattr(os, "O_DIRECT", 0)


def _upload_pool():
    global _UPLOAD_POOL
    if _UPLOAD_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _UPLOAD_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="magi-upload")
    return _UPLOAD_POOL


_TL = None


def _thread_buf(size, device):
    """Reusable page-aligned pinned buffer and copy stream for a worker thread."""
    import threading
    global _TL
    if _TL is None:
        _TL = threading.local()
    entry = getattr(_TL, "entry", None)
    if entry is None or entry[0] < size:
        raw = torch.empty(size + _PAGE, dtype=torch.uint8, pin_memory=True)
        shift = (raw.data_ptr() + _PAGE - 1) // _PAGE * _PAGE - raw.data_ptr()
        stream = torch.cuda.Stream(device=device)
        entry = (size, raw, raw[shift:shift + size], stream)
        _TL.entry = entry
    return entry[2], entry[3]


class _ShardHandle:
    """Keep one mmap per shard alive across steps so page tables stay mapped."""

    def __init__(self, path):
        self.path = str(path)
        self.lower = self.path
        self._file = safe_open(self.lower, framework="pt", device="cpu")
        self._keys = self._file.keys()
        self._tensors = {}
        self._info = {}
        self._dfd = None
        self._nfd = None
        try:
            with open(lower, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                header = json.loads(fh.read(n))
            base = 8 + n
            for k, v in header.items():
                if isinstance(v, dict) and "data_offsets" in v and v.get("dtype") in _DTYPES:
                    a, b = v["data_offsets"]
                    shape = tuple(v["shape"])
                    self._info[k] = (base + a, shape, _DTYPES[v["dtype"]], b - a)
        except Exception:
            self._info = {}

    def keys(self):
        return self._keys

    def get_tensor(self, name):
        value = self._tensors.get(name)
        if value is None:
            value = self._file.get_tensor(name)
            self._tensors[name] = value
        return value

    def _read_direct(self, fd, offset, size, buf):
        """Read [offset, offset+size) into pinned tensor buf; returns head or -1."""
        start = offset // _PAGE * _PAGE
        end = ((offset + size + _PAGE - 1) // _PAGE) * _PAGE
        if end - start > buf.numel():
            return -1
        head = offset - start
        np_view = memoryview(buf[:end - start].numpy()).cast("B")
        try:
            got = 0
            while got < head + size:
                part = os.preadv(fd, [np_view[got:]], start + got)
                if part <= 0:
                    break
                got += part
        except OSError:
            return -1
        return head if got >= head + size else -1

    def load_to(self, key, device):
        """Upload a large tensor straight from NFS with O_DIRECT (no page-cache pollution)."""
        info = self._info.get(key)
        if info is None or _ODIRECT == 0:
            return None
        offset, shape, dtype, nbytes = info
        if nbytes < (8 << 20):
            return None
        try:
            if self._nfd is None:
                self._nfd = os.open(self.lower, os.O_RDONLY)
            fd = self._nfd
            with torch.cuda.device(device):
                # The destination may reuse a block whose previous consumer is
                # still queued on the current stream.  Record an ordered wait
                # so worker copy streams do not overwrite it early.
                ready = torch.cuda.current_stream(device).record_event()
                out = torch.empty(shape, dtype=dtype, device=device)
            flat = out.view(torch.uint8).reshape(-1)
            chunks = []
            pos = 0
            while pos < nbytes:
                chunks.append((pos, min(nbytes, pos + _UPLOAD_CHUNK)))
                pos += _UPLOAD_CHUNK

            def run(chunk):
                p, q = chunk
                size = q - p
                try:
                    buf_all, stream = _thread_buf(_UPLOAD_CHUNK + 2 * _PAGE, device)
                    buf = buf_all[:size + 2 * _PAGE]
                    head = self._read_direct(fd, offset + p, size, buf)
                    with torch.cuda.device(device), torch.cuda.stream(stream):
                        stream.wait_event(ready)
                        if head >= 0:
                            flat[p:q].copy_(buf[head:head + size], non_blocking=True)
                            stream.synchronize()
                        else:
                            data = os.pread(fd, size, offset + p)
                            if len(data) != size:
                                return False
                            flat[p:q].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
                    return True
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception:
                    return False

            with torch.cuda.device(device):
                futures = [_upload_pool().submit(run, c) for c in chunks]
                ok = True
                for future in futures:
                    try:
                        ok = future.result() and ok
                    except torch.cuda.OutOfMemoryError:
                        raise
                if not ok:
                    return None
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            return None


_SHARDS = {}
_LAYERS = {}


def release_cache(device=None):
    """Drop cached layer modules and their VRAM weight tensors after a forward."""
    _LAYERS.clear()
    if device is not None and getattr(torch.device(device), "type", None) == "cuda":
        torch.cuda.empty_cache()


def _shard(path):
    key = str(path)
    handle = _SHARDS.get(key)
    if handle is None:
        if len(_SHARDS) > 128:
            _SHARDS.clear()
            _LAYERS.clear()
        handle = _ShardHandle(key)
        _SHARDS[key] = handle
    return handle


def _layer(f, path, i, cfg, device, cache, lora=None):
    key = (str(path), cache, str(device), id(lora) if lora is not None else None)
    layer = _LAYERS.get(key)
    if layer is None:
        if len(_LAYERS) > 256:
            _LAYERS.clear()
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        prefix = f"block.layers.{i}."
        if lora:
            for full_key in lora:
                if full_key.startswith(prefix):
                    rel = full_key[len(prefix):]
                    try:
                        target = layer.get_submodule(rel)
                    except AttributeError as exc:
                        raise ValueError(f"LoRA target {full_key} not found in MAGI-2 layer {i}") from exc
                    if not isinstance(target, m.GroupedLinear):
                        raise ValueError(f"LoRA target {full_key} is not a GroupedLinear projection")
        _load(f, layer, prefix, device, cache, lora)
        _LAYERS[key] = layer
    return layer


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None, lora=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    f = _shard(path)
    layer = _layer(f, path, i, cfg, hidden.device, cache, lora)
    if True:
        s = hidden.view(len(hidden), layer.n, -1)
        for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
            interrupt()
            x = hidden.new_empty((len(s), cfg.hidden_size))
            post = hidden.new_empty(len(s), layer.n)
            res = hidden.new_empty(len(s), layer.n, layer.n)
            fast_pre = (fast_ops.triton is not None and hidden.is_cuda
                        and hidden.dtype == torch.bfloat16
                        and branch.proj.weight.dtype == torch.float32)
            for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
                out_pre = None
                if fast_pre:
                    if branch.proj.num_modality == 1:
                        weight = branch.proj.weight
                    else:
                        weight = branch.proj.weight.view(
                            branch.proj.num_modality, branch.proj.out_features,
                            branch.proj.in_features)[kind]
                    out_pre = fast_ops.hc_pre(s[sl], weight, branch.bias, branch.n,
                                              branch.EPS, branch.SINKHORN_ITERS)
                if out_pre is None:
                    out_pre = branch.pre(s[sl], SimpleNamespace(sizes=sizes))
                post[sl], res[sl], x[sl] = out_pre
            out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                   else _mlp(layer.mlp, x, ctx, options, interrupt))
            del x
            fast_post = (fast_ops.triton is not None and hidden.is_cuda
                         and hidden.dtype == torch.bfloat16)
            for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                if fast_post and fast_ops.hc_post_inplace(
                        s[sl], out[sl], post[sl], res[sl], branch.n, cfg.hidden_size):
                    continue
                s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
            del out, res, post
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None, *, files=None, tokens=None, lora=None):
        self.cfg = cfg or config().arch_config
        # Drop layer modules from the previous prompt: their Matrix views keep a
        # HostCache alive, which otherwise leaves packed weights resident in VRAM
        # (and pinned host memory) across successive tasks in the same worker.
        release_cache(device)
        self.activation_reserve_gb = activation_reserve_gb(tokens, self.cfg, options.attention_backend)
        if tokens and getattr(torch.device(device), "type", None) == "cuda":
            log.info("MAGI-2 activation reserve %.2f GiB for %d tokens (attention_backend=%s)",
                     self.activation_reserve_gb, tokens, options.attention_backend)
        self.cache = (HostCache(options.ram_cache_gb, options.vram_cache_gb, device,
                                reserve_gb=self.activation_reserve_gb)
                      if options.ram_cache_gb or options.vram_cache_gb else None)
        # A model loader can pass inspect_checkpoint's ordered result directly.
        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        self.lora = lora
        if lora:
            log.info("MAGI-2 using %d LoRA adapters", len(lora))
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = sl if ctx.identity else ctx.perm[sl]
            n = sizes[m.TEXT]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT:
                emb = self.pre.text_embedder
                hidden[sl] = F.linear(text[p:p+n].float(), emb.weight.to(x.device), emb.bias.to(x.device))
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden[sl] = emb(x[idx, :emb.in_features].float())
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        for i, file in enumerate(self.files[1:]):
            run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt, self.cache,
                      self.lora)
            self.on_layer()
        if self.cache:
            self.cache.frozen = True
        out = x.new_zeros(len(x), self.post.out_dim)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl], None, [], 1e-6, torch.float32)
            out[sl if ctx.identity else ctx.perm[sl], :linear.out_features] = linear(normed).to(out.dtype)
        return out
