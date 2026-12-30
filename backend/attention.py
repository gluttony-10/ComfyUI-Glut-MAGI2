"""Grouped-query attention with MAGI-2's learned zero-value softmax sink.

No external FlashAttention build is required. The fused ATen entry points are
optional because their availability varies between PyTorch distributions.
"""
import logging
import math

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):  # CPU-only installs and older Triton builds
    triton = None
    tl = None

log = logging.getLogger(__name__)
ATTENTION_BACKENDS = ("Default", "FlashAttention-2", "SageAttention", "Sol Sparse", "Spark Sparse")
_BACKEND_ALIASES = {"Flash H8": "FlashAttention-2", "Spark": "Spark Sparse"}

# Limit temporary storage for the fp32 sink correction (256 MiB) and portable logits.
_FUSED_ELEMENTS = 64 * 1024**2
_QUERY_ROWS = 2048
_KEY_ROWS = 4096


def _fused(q, k, v, sinks, dst, op, *, grouped, efficient=False):
    """Use the log normalizer returned by PyTorch to add the sink exactly."""
    rows, heads, dim = q.shape
    groups = k.shape[1]
    per_kv = heads // groups
    span = heads if grouped else per_kv
    chunk = max(1, _FUSED_ELEMENTS // (span * dim))
    for h in range(0, heads, span):
        h_slice = slice(h, h + span)
        kv_slice = slice(h // per_kv, (h + span) // per_kv)
        key = k[:, kv_slice].transpose(0, 1).unsqueeze(0)
        val = v[:, kv_slice].transpose(0, 1).unsqueeze(0)
        if not grouped:
            # One KV head shared by a group of query heads. Never materialize
            # copies of the full key and value sequences for each query head.
            key = key.expand(1, span, -1, -1)
            val = val.expand(1, span, -1, -1)
        for start in range(0, rows, chunk):
            sl = slice(start, start + chunk)
            query = q[sl, h_slice].transpose(0, 1).unsqueeze(0)
            args = (None, True) if efficient else ()
            try:
                values, lse = op(query, key, val, *args)[:2]
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError):
                # Some builds export the operator but lack a kernel for
                # this device, head dimension or dtype.
                return False
            # The efficient CUDA kernel pads the row dimension of its LSE.
            norm = lse[0, :, :query.shape[2]].transpose(0, 1)
            mass = torch.sigmoid(norm.float() - sinks[h_slice])
            dst[sl, h_slice].copy_(values[0].transpose(0, 1).float().mul_(mass[..., None]))
            del values, lse, norm, mass
    return True


def _tiled(q, k, v, sinks, dst):
    """Exact online softmax in bounded FP32 tiles, including the sink at initialization."""
    rows, heads, dim = q.shape
    per_kv = heads // k.shape[1]
    step = max(1, _QUERY_ROWS // per_kv)
    for group in range(k.shape[1]):
        h = slice(group * per_kv, (group + 1) * per_kv)
        for start in range(0, rows, step):
            sl = slice(start, start + step)
            query = q[sl, h].reshape(-1, dim).float()
            peak = sinks[h].expand(q[sl].shape[0], -1).reshape(-1, 1)
            mass = torch.ones_like(peak)
            acc = torch.zeros_like(query)
            for offset in range(0, rows, _KEY_ROWS):
                ks = slice(offset, offset + _KEY_ROWS)
                scores = torch.mm(query, k[ks, group].float().t()).mul_(dim**-0.5)
                new_peak = torch.maximum(peak, scores.amax(-1, keepdim=True))
                factor = torch.where(peak == new_peak, 1., (peak - new_peak).exp())
                scores.sub_(new_peak).exp_()
                acc.mul_(factor).addmm_(scores, v[ks, group].float())
                mass.mul_(factor).add_(scores.sum(-1, keepdim=True))
                peak = new_peak
                del scores
            dst[sl, h].copy_(acc.div_(mass).reshape(-1, per_kv, dim))


if triton is not None:
    @triton.jit
    def _block_mean_kernel(X, Out, N, H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
        blk = tl.program_id(0)
        h = tl.program_id(1)
        rows = blk * BS + tl.arange(0, BS)
        cols = tl.arange(0, D)
        mask = rows < N
        x = tl.load(X + (rows[:, None] * H + h) * D + cols[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        denom = tl.minimum(BS, N - blk * BS).to(tl.float32)
        val = tl.sum(x, axis=0) / denom
        tl.store(Out + (blk * H + h) * D + cols, val.to(tl.bfloat16))

    @triton.jit
    def _block_sum_kernel(X, Out, N, H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
        blk = tl.program_id(0)
        h = tl.program_id(1)
        rows = blk * BS + tl.arange(0, BS)
        cols = tl.arange(0, D)
        mask = rows < N
        x = tl.load(X + (rows[:, None] * H + h) * D + cols[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        val = tl.sum(x, axis=0)
        tl.store(Out + (blk * H + h) * D + cols, val)

    @triton.jit
    def _sol_sparse_kernel(Q, K, V, KC, VC, KCM, KCV, SINKS, OUT, N,
                           scale_log2, tau,
                           Hq: tl.constexpr, Hkv: tl.constexpr, GQA: tl.constexpr,
                           D: tl.constexpr, BS: tl.constexpr, BG: tl.constexpr):
        qblk = tl.program_id(0)
        hq = tl.program_id(1)
        kv = hq // GQA
        qrows = qblk * BS + tl.arange(0, BS)
        cols = tl.arange(0, D)
        qmask = qrows < N
        q = tl.load(Q + (qrows[:, None] * Hq + hq) * D + cols[None, :],
                    mask=qmask[:, None], other=0.0)
        sink = tl.load(SINKS + hq).to(tl.float32) * 1.4426950408889634
        row_max = tl.full((BS,), sink, tl.float32)
        row_sum = tl.full((BS,), 1.0, tl.float32)
        output = tl.zeros((BS, D), tl.float32)
        qlen = tl.minimum(BS, N - qblk * BS).to(tl.float32)
        qmean = tl.sum(q.to(tl.float32), axis=0) / qlen
        kcm = tl.load(KCM + kv * D + cols).to(tl.float32)
        kcv = tl.load(KCV + kv * D + cols).to(tl.float32)
        mean_s = tl.sum(qmean * kcm) * scale_log2
        var_s = tl.sum(qmean * qmean * kcv) * (scale_log2 * scale_log2)
        threshold = mean_s + tau * tl.sqrt(tl.maximum(var_s, 0.0) + 1e-6)
        nblk = (N + BS - 1) // BS
        boffs = tl.arange(0, BG)
        koffs = tl.arange(0, BS)
        for gstart in range(0, nblk, BG):
            bidx = gstart + boffs
            valid = bidx < nblk
            kc = tl.load(KC + (bidx[:, None] * Hkv + kv) * D + cols[None, :],
                         mask=valid[:, None], other=0.0)
            vc = tl.load(VC + (bidx[:, None] * Hkv + kv) * D + cols[None, :],
                         mask=valid[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(q, kc.T).to(tl.float32) * scale_log2
            routed = (tl.sum(scores, axis=0) / qlen > threshold) | (tl.abs(qblk - bidx) <= 1)
            exact = routed & valid
            approximate = valid & (~exact)
            approximate_scores = tl.where(approximate[None, :], scores, -float("inf"))
            new_max = tl.maximum(row_max, tl.max(approximate_scores, axis=1))
            alpha = tl.math.exp2(row_max - new_max)
            probability = tl.where(approximate[None, :],
                                   tl.math.exp2(approximate_scores - new_max[:, None]), 0.0)
            output = output * alpha[:, None] + tl.dot(probability.to(tl.bfloat16), vc)
            tail_len = N - (nblk - 1) * BS
            lengths = tl.where(bidx == nblk - 1, tail_len, BS).to(tl.float32)
            row_sum = row_sum * alpha + tl.sum(probability * lengths[None, :], axis=1)
            row_max = new_max
            exact_offsets = tl.where(exact, boffs, BG)
            n_exact = tl.sum(exact.to(tl.int32))
            for _ in range(n_exact):
                off = tl.min(exact_offsets)
                blk = gstart + off
                exact_offsets = tl.where(boffs == off, BG, exact_offsets)
                krows = blk * BS + koffs
                kmask = krows < N
                kk = tl.load(K + (krows[:, None] * Hkv + kv) * D + cols[None, :],
                             mask=kmask[:, None], other=0.0)
                es = tl.dot(q, kk.T).to(tl.float32) * scale_log2
                es = tl.where(kmask[None, :], es, -float("inf"))
                nm = tl.maximum(row_max, tl.max(es, axis=1))
                aa = tl.math.exp2(row_max - nm)
                ep = tl.math.exp2(es - nm[:, None])
                row_sum = row_sum * aa + tl.sum(ep, axis=1)
                vv = tl.load(V + (krows[:, None] * Hkv + kv) * D + cols[None, :],
                             mask=kmask[:, None], other=0.0)
                output = output * aa[:, None] + tl.dot(ep.to(tl.bfloat16), vv)
                row_max = nm
        tl.store(OUT + (qrows[:, None] * Hq + hq) * D + cols[None, :],
                 (output / row_sum[:, None]).to(tl.bfloat16), mask=qmask[:, None])


    @triton.jit
    def _spark_sparse_kernel(Q, K, V, KC, SINKS, OUT, N,
                             scale_log2, z,
                             Hq: tl.constexpr, Hkv: tl.constexpr, GQA: tl.constexpr,
                             D: tl.constexpr, BS: tl.constexpr, BG: tl.constexpr):
        qblk = tl.program_id(0)
        hq = tl.program_id(1)
        kv = hq // GQA
        qrows = qblk * BS + tl.arange(0, BS)
        cols = tl.arange(0, D)
        qmask = qrows < N
        q = tl.load(Q + (qrows[:, None] * Hq + hq) * D + cols[None, :],
                    mask=qmask[:, None], other=0.0)
        sink = tl.load(SINKS + hq).to(tl.float32) * 1.4426950408889634
        row_max = tl.full((BS,), sink, tl.float32)
        row_sum = tl.full((BS,), 1.0, tl.float32)
        output = tl.zeros((BS, D), tl.float32)
        qlen = tl.minimum(BS, N - qblk * BS).to(tl.float32)
        qmean = tl.sum(q.to(tl.float32), axis=0) / qlen
        nblk = (N + BS - 1) // BS
        boffs = tl.arange(0, BG)
        koffs = tl.arange(0, BS)
        tot = tl.full((), 0.0, tl.float32)
        totsq = tl.full((), 0.0, tl.float32)
        count = tl.full((), 0.0, tl.float32)
        for gstart in range(0, nblk, BG):
            bidx = gstart + boffs
            valid = bidx < nblk
            kc = tl.load(KC + (bidx[:, None] * Hkv + kv) * D + cols[None, :],
                         mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.sum(kc * qmean[None, :], axis=1) * scale_log2
            s = tl.where(valid, s, 0.0)
            tot += tl.sum(s)
            totsq += tl.sum(s * s)
            count += tl.sum(valid.to(tl.float32))
        mean = tot / tl.maximum(count, 1.0)
        var = tl.maximum(totsq / tl.maximum(count, 1.0) - mean * mean, 0.0)
        threshold = mean + z * tl.sqrt(var + 1e-6)
        for gstart in range(0, nblk, BG):
            bidx = gstart + boffs
            valid = bidx < nblk
            kc = tl.load(KC + (bidx[:, None] * Hkv + kv) * D + cols[None, :],
                         mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.sum(kc * qmean[None, :], axis=1) * scale_log2
            selected = ((s > threshold) | (tl.abs(qblk - bidx) <= 1) | (bidx == 0)) & valid
            exact_offsets = tl.where(selected, boffs, BG)
            nsel = tl.sum(selected.to(tl.int32))
            for _ in range(nsel):
                off = tl.min(exact_offsets)
                blk = gstart + off
                exact_offsets = tl.where(boffs == off, BG, exact_offsets)
                krows = blk * BS + koffs
                kmask = krows < N
                kk = tl.load(K + (krows[:, None] * Hkv + kv) * D + cols[None, :],
                             mask=kmask[:, None], other=0.0)
                es = tl.dot(q, kk.T).to(tl.float32) * scale_log2
                es = tl.where(kmask[None, :], es, -float("inf"))
                nm = tl.maximum(row_max, tl.max(es, axis=1))
                aa = tl.math.exp2(row_max - nm)
                ep = tl.math.exp2(es - nm[:, None])
                row_sum = row_sum * aa + tl.sum(ep, axis=1)
                vv = tl.load(V + (krows[:, None] * Hkv + kv) * D + cols[None, :],
                             mask=kmask[:, None], other=0.0)
                output = output * aa[:, None] + tl.dot(ep.to(tl.bfloat16), vv)
                row_max = nm
        tl.store(OUT + (qrows[:, None] * Hq + hq) * D + cols[None, :],
                 (output / row_sum[:, None]).to(tl.bfloat16), mask=qmask[:, None])


def _sink_correct_nhd(out, lse, sinks):
    """Apply MAGI-2's learned zero-value sink to an NHD [1, N, H, D] attention result."""
    if out.ndim == 4:
        out = out[0]
    out = out.contiguous()
    rows, heads, dim = out.shape
    sinks = sinks.to(device=out.device, dtype=torch.float32)
    chunk = max(1, _FUSED_ELEMENTS // max(1, heads * dim))
    for start in range(0, rows, chunk):
        sl = slice(start, min(rows, start + chunk))
        logz = lse[0, :, sl].transpose(0, 1).float()
        mass = torch.sigmoid(logz - sinks)
        part = out[sl].float().mul_(mass.unsqueeze(-1))
        out[sl].copy_(part.to(out.dtype))
    return out


def _flash_attention(q, k, v, sinks):
    try:
        from flash_attn import flash_attn_func
    except ImportError as exc:
        log.warning("MAGI-2 FlashAttention-2 backend unavailable (flash_attn): %s", exc)
        return None
    out, lse, _ = flash_attn_func(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
        dropout_p=0.0, softmax_scale=q.shape[-1] ** -0.5, causal=False, return_attn_probs=True)
    return _sink_correct_nhd(out, lse, sinks)


def _sage_attention(q, k, v, sinks):
    try:
        from sageattention import sageattn
    except ImportError as exc:
        log.warning("MAGI-2 SageAttention backend unavailable: %s", exc)
        return None
    out, lse = sageattn(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
        tensor_layout="NHD", is_causal=False, sm_scale=q.shape[-1] ** -0.5,
        return_lse=True, smooth_k=True)
    return _sink_correct_nhd(out, lse, sinks)


def _block_mean_bf16(x, block_size):
    n, heads, dim = x.shape
    blocks = (n + block_size - 1) // block_size
    out = torch.empty((blocks, heads, dim), device=x.device, dtype=torch.bfloat16)
    _block_mean_kernel[(blocks, heads)](x, out, n, heads, dim, block_size, num_warps=4)
    return out


def _sol_sparse(q, k, v, sinks):
    if triton is None or q.device.type != "cuda" or q.dtype != torch.bfloat16 or q.shape[-1] != 128:
        log.warning("MAGI-2 Sol Sparse requires CUDA BF16 with head_dim=128 and Triton; using Default.")
        return None
    n, heads_q, dim = q.shape
    heads_kv = k.shape[1]
    if heads_q % heads_kv:
        log.warning("MAGI-2 Sol Sparse requires heads_q divisible by heads_kv; using Default.")
        return None
    group = heads_q // heads_kv
    block = 64
    nblk = (n + block - 1) // block
    kc = _block_mean_bf16(k, block)
    vc = torch.empty((nblk, heads_kv, dim), device=q.device, dtype=torch.float32)
    _block_sum_kernel[(nblk, heads_kv)](v, vc, n, heads_kv, dim, block, num_warps=4)
    kcf = kc.float()
    kcm = kcf.mean(dim=0)
    kcv = (kcf - kcm[None]).square().mean(dim=0)
    out = torch.empty_like(q)
    scale_log2 = (dim ** -0.5) * 1.4426950408889634
    _sol_sparse_kernel[(triton.cdiv(n, block), heads_q)](
        q, k, v, kc, vc, kcm, kcv, sinks.float(), out, n,
        scale_log2, 1.0,
        heads_q, heads_kv, group, dim, block, 32,
        num_warps=4, num_stages=2,
    )
    return out


def _spark_attention(q, k, v, sinks, keep_percent):
    if triton is None or q.device.type != "cuda" or q.dtype != torch.bfloat16 or q.shape[-1] != 128:
        log.warning("MAGI-2 Spark Sparse requires CUDA BF16 with head_dim=128 and Triton; using Default.")
        return None
    n, heads_q, dim = q.shape
    heads_kv = k.shape[1]
    if heads_q % heads_kv:
        log.warning("MAGI-2 Spark Sparse requires heads_q divisible by heads_kv; using Default.")
        return None
    group = heads_q // heads_kv
    keep = max(1, min(100, int(keep_percent)))
    z = -1e9 if keep >= 100 else __import__("statistics").NormalDist().inv_cdf(1.0 - keep / 100.0)
    block = 64
    kc = _block_mean_bf16(k, block)
    out = torch.empty_like(q)
    scale_log2 = (dim ** -0.5) * 1.4426950408889634
    _spark_sparse_kernel[(triton.cdiv(n, block), heads_q)](
        q, k, v, kc, sinks.float(), out, n, scale_log2, float(z),
        heads_q, heads_kv, group, dim, block, 32,
        num_warps=4, num_stages=2,
    )
    return out

def _backend_attention(backend, q, k, v, sinks, spark_keep_percent=50):
    if backend == "FlashAttention-2":
        return _flash_attention(q, k, v, sinks)
    if backend == "SageAttention":
        return _sage_attention(q, k, v, sinks)
    if backend == "Sol Sparse":
        return _sol_sparse(q, k, v, sinks)
    if backend == "Spark Sparse":
        return _spark_attention(q, k, v, sinks, spark_keep_percent)
    raise ValueError(f"Unknown MAGI-2 attention backend {backend!r}")


@torch.no_grad()
def attention_with_sinks(q, k, v, sinks, valid, backend="Default", spark_keep_percent=50):
    """Attend over the valid prefix of [tokens, heads, dim] and zero all padding."""
    backend = _BACKEND_ALIASES.get(backend, backend)
    rows, heads, dim = q.shape
    if (not heads or not dim or k.shape != v.shape or k.ndim != 3 or k.shape[0] != rows or k.shape[2] != dim
            or not k.shape[1] or heads % k.shape[1] or sinks.shape != (heads,)
            or not 0 <= valid <= rows):
        raise ValueError("Invalid grouped-query attention shapes or valid length")
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(f"Unknown MAGI-2 attention backend {backend!r}")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    out[valid:].zero_()
    if not valid:
        return out
    q, k, v, sinks = q[:valid], k[:valid], v[:valid], sinks.float()
    if backend != "Default":
        result = _backend_attention(backend, q, k, v, sinks, spark_keep_percent)
        if result is not None:
            if result.shape != (valid, heads, dim):
                raise RuntimeError(f"Unexpected {backend} output shape {tuple(result.shape)}")
            out[:valid].copy_(result.to(out.dtype))
            return out
    options = []
    if q.is_cuda and dim % 8 == 0 and dim <= 256:
        if q.dtype in (torch.float16, torch.bfloat16):
            options.append(("_scaled_dot_product_flash_attention", True, False))
        options.append(("_scaled_dot_product_efficient_attention", False, True))
    elif q.device.type == "cpu":
        options.append(("_scaled_dot_product_flash_attention_for_cpu", False, False))
    for name, grouped, efficient in options:
        op = getattr(torch.ops.aten, name, None)
        if op is not None and _fused(q, k, v, sinks, out[:valid], op, grouped=grouped, efficient=efficient):
            return out
    with torch.autocast(device_type=q.device.type, enabled=False):
        _tiled(q, k, v, sinks, out[:valid])
    return out
