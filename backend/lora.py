"""LoRA adapters for MAGI-2 streamed projections.

The MAGI-2 DMD2 LoRAs use keys like
``block.layers.<i>.attention.linear_qkv.lora_A`` / ``.lora_B`` with
``lora_rank`` / ``lora_alpha`` in the safetensors metadata.  Projections
with a per-modality weight (layers 0/1/38/39) store an extra leading
``[video, audio, text]`` axis on both A and B.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from safetensors import safe_open

from .weights import rotate

log = logging.getLogger(__name__)


def load_lora(path):
    """Read all adapter pairs from a safetensors LoRA into CPU tensors.

    Returns ``(adapters, meta)`` where ``adapters`` maps the module prefix
    (e.g. ``block.layers.3.attention.linear_qkv``) to ``(A, B, scale)``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MAGI-2 LoRA file not found: {path}")
    adapters = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        keys = set(f.keys())
        rank = metadata.get("lora_rank")
        alpha = metadata.get("lora_alpha")
        prefixes = sorted({k.rsplit(".", 1)[0] for k in keys
                           if k.endswith(".lora_A") or k.endswith(".lora_B")})
        if not prefixes:
            raise ValueError(f"MAGI-2 LoRA {path.name} has no .lora_A/.lora_B tensors")
        for prefix in prefixes:
            a_key, b_key = prefix + ".lora_A", prefix + ".lora_B"
            if a_key not in keys or b_key not in keys:
                raise ValueError(f"MAGI-2 LoRA {path.name} is missing a pair for {prefix}")
            a = f.get_tensor(a_key).detach().clone().cpu()
            b = f.get_tensor(b_key).detach().clone().cpu()
            if a.ndim not in (2, 3) or b.ndim != a.ndim:
                raise ValueError(f"Unsupported MAGI-2 LoRA shapes for {prefix}: {tuple(a.shape)} / {tuple(b.shape)}")
            a_rank = a.shape[1] if a.ndim == 3 else a.shape[0]
            if b.shape[-1] != a_rank:
                raise ValueError(f"LoRA rank mismatch for {prefix}: {tuple(a.shape)} / {tuple(b.shape)}")
            if rank is None:
                rank = a_rank
            adapters[prefix] = (a, b, 0.0)  # scale filled below
        rank = int(rank)
        alpha = float(alpha) if alpha is not None else float(rank)
        if rank <= 0:
            raise ValueError(f"Invalid MAGI-2 LoRA rank in {path.name}: {rank}")
        scale = alpha / rank
        adapters = {k: (a, b, scale) for k, (a, b, _) in adapters.items()}
        extra = [k for k in keys if not (k.endswith(".lora_A") or k.endswith(".lora_B"))]
        if extra:
            log.warning("MAGI-2 LoRA %s has %d non-adapter tensors (ignored, first: %s)",
                        path.name, len(extra), extra[0])
    meta = {"path": str(path), "rank": rank, "alpha": alpha, "scale": scale,
            "adapters": len(adapters), "metadata": metadata}
    log.info("MAGI-2 LoRA %s: %d adapters, rank=%d alpha=%.1f scale=%.4g",
             path.name, len(adapters), rank, alpha, scale)
    return adapters, meta


def apply_lora(weight, adapter, kind=0, rotated=False):
    """Merge one LoRA pair into a materialized BF16/FP16/FP32 weight in place.

    ConvRot checkpoints store ``W_stored = W @ H``; forward rotates activations
    (``x @ H``) so the effective original weight is ``W_stored @ H``.  A LoRA
    delta trained against the original basis therefore enters the stored basis
    as ``B @ (A @ H)`` when ``rotated`` is true.
    """
    if adapter is None:
        return weight
    a, b, scale = adapter
    if a.ndim == 3:
        if kind >= a.shape[0] or kind >= b.shape[0]:
            raise ValueError(f"LoRA modality {kind} out of range for {tuple(a.shape)} / {tuple(b.shape)}")
        a, b = a[kind], b[kind]
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected a 2-D (or per-modality 3-D) LoRA pair, got {tuple(a.shape)} / {tuple(b.shape)}")
    rank, in_features = a.shape
    out_features, b_rank = b.shape
    if b_rank != rank or tuple(weight.shape) != (out_features, in_features):
        raise ValueError(
            f"LoRA shape mismatch: A={tuple(a.shape)} B={tuple(b.shape)} weight={tuple(weight.shape)}")
    a = a.to(device=weight.device, dtype=torch.float32)
    if rotated:
        a = rotate(a)
    b = b.to(device=weight.device, dtype=torch.float32)
    rows = max(128, (16 * 1024**2) // max(1, in_features * 4))
    for start in range(0, out_features, rows):
        end = min(out_features, start + rows)
        part = weight[start:end].float()
        part.addmm_(b[start:end], a, beta=1.0, alpha=scale)
        weight[start:end].copy_(part.to(weight.dtype))
    return weight
