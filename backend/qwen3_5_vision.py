"""Bundled Qwen3.5 vision tower and multimodal position helpers.

Adapted from transformers 5.17.0 ``models/qwen3_5`` (Apache-2.0) so R2V
visual references also work on transformers 4.x hosts.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


class Qwen3_5VisionConfig:
    """Vision sub-config of Qwen3.5 (fields mirror transformers 5.17 Qwen3_5VisionConfig)."""

    model_type = "qwen3_5_vision"

    def __init__(self, **kwargs):
        self.depth = int(kwargs.pop("depth", 27))
        self.hidden_size = int(kwargs.pop("hidden_size", 1152))
        self.hidden_act = kwargs.pop("hidden_act", "gelu_pytorch_tanh")
        self.intermediate_size = int(kwargs.pop("intermediate_size", 4304))
        self.num_heads = int(kwargs.pop("num_heads", 16))
        self.in_channels = int(kwargs.pop("in_channels", 3))
        self.patch_size = int(kwargs.pop("patch_size", 16))
        self.spatial_merge_size = int(kwargs.pop("spatial_merge_size", 2))
        self.temporal_patch_size = int(kwargs.pop("temporal_patch_size", 2))
        self.out_hidden_size = int(kwargs.pop("out_hidden_size", 5120))
        self.num_position_embeddings = int(kwargs.pop("num_position_embeddings", 2304))
        self.initializer_range = float(kwargs.pop("initializer_range", 0.02))
        rope = kwargs.pop("rope_parameters", None) or {}
        self.rope_parameters = {"rope_type": "axial", "rope_theta": 10000.0, **dict(rope)}
        self._attn_implementation = kwargs.pop("_attn_implementation", "sdpa")
        for name, value in kwargs.items():
            setattr(self, name, value)


class Qwen3_5Config:
    """Minimal Qwen3.5 config wrapper (text + vision sub-configs)."""

    def __init__(self, raw):
        from .qwen3_5 import Qwen3_5TextConfig

        self.image_token_id = int(raw.get("image_token_id", 248056))
        self.video_token_id = int(raw.get("video_token_id", 248057))
        self.vision_start_token_id = int(raw.get("vision_start_token_id", 248053))
        self.vision_end_token_id = int(raw.get("vision_end_token_id", 248054))
        vision = dict(raw.get("vision_config") or {})
        vision.pop("model_type", None)
        self.vision_config = Qwen3_5VisionConfig(**vision)
        text = dict(raw.get("text_config") or raw)
        text.pop("model_type", None)
        text.pop("vision_config", None)
        self.text_config = Qwen3_5TextConfig(**text)

    @classmethod
    def from_pretrained(cls, path, local_files_only=True, **kwargs):
        raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return cls(raw)


_ACT2FN = {
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
}


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class Qwen3_5VisionRotaryEmbedding(nn.Module):
    """Axial 2D RoPE for Qwen3.5 vision (transformers 5.17 compatible)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        rope = getattr(config, "rope_parameters", None) or {}
        if rope.get("rope_type", "axial") != "axial":
            raise ValueError(f"Unsupported vision rope type {rope.get('rope_type')!r}")
        base = rope.get("rope_theta", 10000.0)
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_heads
        spatial_dim = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        self.attention_scaling = 1.0
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        position_ids_expanded = position_ids[..., None].float()
        freqs = position_ids_expanded * self.inv_freq.float()
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling
        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq):
        freq_h, freq_w = freq[:, 0], freq[:, 1]
        freq_hw = torch.cat([freq_h, freq_w], dim=-1)
        return torch.cat([freq_hw, freq_hw], dim=-1)


class Qwen3_5VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = _ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3_5VisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3_5VisionPatchMerger(nn.Module):
    def __init__(self, config, use_postshuffle_norm=False):
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size ** 2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x):
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class Qwen3_5VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim ** -0.5
        self.config = config

    def forward(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        starts = cu_seqlens[:-1].tolist() if cu_seqlens is not None else [0]
        ends = cu_seqlens[1:].tolist() if cu_seqlens is not None else [seq_length]
        outputs = []
        for start, end in zip(starts, ends):
            qs = q[start:end].transpose(0, 1).unsqueeze(0)
            ks = k[start:end].transpose(0, 1).unsqueeze(0)
            vs = v[start:end].transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(qs, ks, vs, scale=self.scaling)
            outputs.append(out[0].transpose(0, 1))
        attn_output = torch.cat(outputs, dim=0).reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class Qwen3_5VisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config)
        self.mlp = Qwen3_5VisionMLP(config)

    def forward(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


def _interpolation_axis_taps_weights(index, size, side, align_corners=True, padding="border"):
    index = index.to(torch.float32)
    if align_corners:
        src = index * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1 - distance).clamp(min=0)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def get_vision_interpolation_indices_and_weights(grid_thw, num_grid_per_side, align_corners=True, spatial_merge_size=2):
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum(), device=device) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col
    h_taps, h_weights = _interpolation_axis_taps_weights(row, heights, side, align_corners)
    w_taps, w_weights = _interpolation_axis_taps_weights(col, widths, side, align_corners)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


def get_vision_position_ids(grid_thw, spatial_merge_size):
    device = grid_thw.device
    merge_size = torch.tensor([spatial_merge_size], device=device).expand(len(grid_thw))
    position_ids = []
    for (t, h, w), merge in zip(grid_thw.tolist(), merge_size.tolist()):
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        block_shape = (h // merge, merge, w // merge, merge)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def get_vision_cu_seqlens(grid_thw):
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


class Qwen3_5VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
        self.patch_embed = Qwen3_5VisionPatchEmbed(config=config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings ** 0.5)
        self.interpolation_align_corners = True
        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([Qwen3_5VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3_5VisionPatchMerger(config=config, use_postshuffle_norm=False)

    def forward(self, hidden_states, grid_thw, **kwargs):
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw, self.num_grid_per_side, align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.spatial_merge_size,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens = get_vision_cu_seqlens(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)
        hidden_states = hidden_states.reshape(hidden_states.shape[0], -1)
        for blk in self.blocks:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs)
        merged = self.merger(hidden_states)
        return SimpleNamespace(last_hidden_state=hidden_states, pooler_output=merged)


class Qwen3_5Model:
    """Minimal multimodal model providing Qwen3.5 3D position computation."""

    def __init__(self, config):
        self.config = config
        self.rope_deltas = None

    def get_vision_position_ids(self, start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1,
                                time_interval=1, device=None):
        llm_grid_t = grid_thw[0].item() // temp_merge_size
        llm_grid_h = grid_thw[1].item() // spatial_merge_size
        llm_grid_w = grid_thw[2].item() // spatial_merge_size
        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position
        t_grid, h_grid, w_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position
        return vision_position_ids

    def get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None,
                       attention_mask=None, **kwargs):
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        position_ids = torch.zeros(3, input_ids.shape[0], input_ids.shape[1], dtype=torch.long,
                                   device=input_ids.device)
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                keep = attention_mask[batch_idx].bool()
                current_input_ids = current_input_ids[keep]
                input_token_type = input_token_type[keep]
            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                input_type_group.append((key, group[0][0], group[-1][0] + 1))
            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(grid_thw[1], grid_thw[2]).item() // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
        return position_ids

    def compute_3d_position_ids(self, input_ids=None, inputs_embeds=None, image_grid_thw=None,
                                video_grid_thw=None, attention_mask=None, past_key_values=None,
                                mm_token_type_ids=None):
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if input_ids is not None and mm_token_type_ids is not None and has_multimodal:
            position_ids = self.get_rope_index(
                input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                attention_mask=attention_mask, mm_token_type_ids=mm_token_type_ids,
            )
            return position_ids
        return None
