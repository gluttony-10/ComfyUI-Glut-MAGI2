"""Stream llama.cpp Qwen3.5 GGUF tensors into one HF decoder block at a time.

The inverse transforms follow ggml-org/llama.cpp conversion/qwen.py
(Qwen3NextModel, _LinearAttentionVReorderBase and Qwen3_5TextModel).
The GGUF token list is not used. MAGI's tokenizer and chat template are fixed.
"""

import os
from pathlib import Path

import torch

_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.norm.weight": "ssm_norm.weight",
}
# Newer converters may concatenate projections sharing an input.
_MERGED = {
    "attn_qkv.weight": ("attn_qkv_gate.weight", False),
    "attn_gate.weight": ("attn_qkv_gate.weight", True),
    "ssm_beta.weight": ("ssm_beta_alpha.weight", False),
    "ssm_alpha.weight": ("ssm_beta_alpha.weight", True),
}
_FAST = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}
_CHUNK_ELEMENTS = 16 << 20
_STAGE = {}
_FDS = {}
_POOL = None


def _read_pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gguf-read")
    return _POOL
_ODIRECT = 0
_PAGE = 4096


def _unpack(data, kind):
    """Expand a chunk of complete GGML blocks on the GPU, in float32."""
    def fp16(b):
        return b.contiguous().view(torch.float16).float()

    if kind == "Q8_0":
        b = data.reshape(-1, 34)
        return fp16(b[:, :2]) * b[:, 2:].view(torch.int8).float()
    if kind == "Q6_K":
        b = data.reshape(-1, 210)
        low = b[:, :128].reshape(-1, 2, 1, 64)
        high = b[:, 128:192].reshape(-1, 2, 1, 32)
        scale = fp16(b[:, -2:]) * b[:, 192:208].view(torch.int8).float()
        shifts = torch.arange(4, device=b.device, dtype=torch.uint8)
        lo = ((low >> (shifts[::2] * 2)[:, None]) & 15).reshape(-1, 2, 4, 32)
        hi = ((high >> (shifts * 2)[:, None]) & 3) << 4
        codes = (lo | hi).reshape(-1, 16, 16).float() - 32
        return (codes * scale.unsqueeze(-1)).reshape(-1, 256)
    if kind not in ("Q4_K", "Q5_K"):
        raise ValueError(f"Unknown GGML block layout {kind}")
    b = data.reshape(-1, 144 if kind == "Q4_K" else 176)
    # Eight 6-bit scales and eight 6-bit minima are interleaved in 12 bytes.
    a, m, tail = b[:, 4:16].split(4, dim=1)
    scale = torch.cat((a & 63, (tail & 15) | ((a >> 6) << 4)), dim=1)
    minimum = torch.cat((m & 63, (tail >> 4) | ((m >> 6) << 4)), dim=1)
    scale = fp16(b[:, :2]) * scale
    minimum = fp16(b[:, 2:4]) * minimum
    low = b[:, -128:].reshape(-1, 4, 32)
    codes = torch.stack((low & 15, low >> 4), dim=2).reshape(-1, 8, 32)
    if kind == "Q5_K":
        shifts = torch.arange(8, device=b.device, dtype=torch.uint8)
        codes |= ((b[:, None, 16:48] >> shifts[:, None]) & 1) << 4
    return (scale.unsqueeze(-1) * codes - minimum.unsqueeze(-1)).reshape(-1, 256)


def _stage(device, nbytes):
    """Two reusable pinned host slots and a copy stream for overlapped H2D."""
    import numpy as np

    key = (device.index, torch.cuda.current_device())
    entry = _STAGE.get(key)
    if entry is None:
        stream = torch.cuda.Stream(device=device)
        entry = {"stream": stream, "bufs": [None, None], "np": [None, None],
                 "events": [None, None], "cap": 0}
        _STAGE[key] = entry
    if entry["cap"] < nbytes + 2 * _PAGE:
        for ev in entry["events"]:
            if ev is not None:
                ev.synchronize()
        cap = (nbytes + 2 * _PAGE + (8 << 20) - 1) // (8 << 20) * (8 << 20)
        bufs = []
        for _ in range(2):
            raw = torch.empty(cap + _PAGE, dtype=torch.uint8, pin_memory=True)
            shift = (raw.data_ptr() + _PAGE - 1) // _PAGE * _PAGE - raw.data_ptr()
            bufs.append(raw[shift:shift + cap])
        entry["bufs"] = bufs
        entry["np"] = [b.numpy() for b in bufs]
        entry["events"] = [None, None]
        entry["cap"] = cap
    return entry


def _decode(tensor, raw, shape, device, file_offset=None):
    """Transfer only packed chunks for common CUDA formats. Other types use GGUF's reference decoder."""
    import gguf
    import numpy as np

    kind = tensor.tensor_type.name
    device = torch.device(device)
    # Keep vector norms and A coefficients in float32 until the inverse transforms.
    dtype = torch.float32 if len(shape) == 1 else torch.bfloat16
    result = torch.empty(shape, dtype=dtype, device=device)
    step = max(1, _CHUNK_ELEMENTS // shape[-1]) if len(shape) > 1 else shape[0]
    if device.type == "cuda" and kind in _FAST:
        current = torch.cuda.current_stream(device)
        paced = file_offset is not None and isinstance(raw, np.ndarray) and raw.ndim == 2
        if paced:
            row_bytes = raw.shape[1] * raw.dtype.itemsize
            name = str(raw.filename)
            fd = _FDS.get(name)
            if fd is None:
                fd = os.open(name, os.O_RDONLY)
                _FDS[name] = fd
            dfd = None
        for index, start in enumerate(range(0, shape[0], step)):
            target = result[start:start + step]
            rows = min(step, shape[0] - start)
            entry = _stage(device, raw.nbytes // max(1, shape[0]) * rows)
            slot = index & 1
            old = entry["events"][slot]
            if old is not None:
                old.synchronize()
            if paced:
                nbytes = rows * row_bytes
                offset = file_offset + start * row_bytes
                buf = entry["bufs"][slot]
                head = 0
                got = 0
                if dfd is not None:
                    start_page = offset // _PAGE * _PAGE
                    end_page = (offset + nbytes + _PAGE - 1) // _PAGE * _PAGE
                    total = end_page - start_page
                    if total <= buf.numel():
                        head = offset - start_page
                        arr = entry["np"][slot][:total]
                        view = memoryview(arr).cast("B")
                        pieces = []
                        base = 0
                        while base < total:
                            step_piece = ((total - base + 7) // 8 + _PAGE - 1) // _PAGE * _PAGE
                            step_piece = min(step_piece, total - base)
                            pieces.append((base, base + step_piece))
                            base += step_piece
                        def _read_piece(lo, hi):
                            view_piece = memoryview(arr[lo:hi]).cast("B")
                            pos = lo
                            while pos < hi:
                                part = os.preadv(dfd, [view_piece[pos - lo:]], start_page + pos)
                                if part <= 0:
                                    return False
                                pos += part
                            return True
                        try:
                            ok = all(_read_pool().submit(_read_piece, lo, hi).result()
                                     for lo, hi in pieces)
                        except OSError:
                            ok = False
                        if ok:
                            got = head + nbytes
                if got < head + nbytes:
                    head = 0
                    view = memoryview(entry["np"][slot][:nbytes]).cast("B")
                    got = 0
                    while got < nbytes:
                        part = os.preadv(fd, [view[got:]], offset + got)
                        if part <= 0:
                            break
                        got += part
                    if got < nbytes:
                        flat = np.ascontiguousarray(raw[start:start + rows]).reshape(-1)
                        entry["np"][slot][got:nbytes] = flat.view(np.uint8)[got:nbytes]
                src = buf[head:head + nbytes]
            else:
                chunk = raw[start:start + step]
                flat = np.ascontiguousarray(chunk).reshape(-1)
                nbytes = flat.nbytes
                entry["np"][slot][:nbytes] = flat.view(np.uint8)
                src = entry["bufs"][slot][:nbytes]
            with torch.cuda.stream(entry["stream"]):
                packed = src.to(device, non_blocking=True)
                entry["events"][slot] = entry["stream"].record_event()
            packed.record_stream(current)
            current.wait_event(entry["events"][slot])
            target.copy_(_unpack(packed, kind).reshape(target.shape))
        return result
    for start in range(0, shape[0], step):
        chunk = raw[start:start + step]
        target = result[start:start + step]
        try:
            values = gguf.dequantize(chunk, tensor.tensor_type)
        except NotImplementedError as exc:
            raise ValueError(f"Unsupported GGUF encoding {kind} for {tensor.name}") from exc
        if not values.flags.writeable:
            values = values.copy()
        target.copy_(torch.from_numpy(values).reshape(target.shape))
    return result


def _restore(name, data, config):
    """Undo GGML's tiled V heads, RMSNorm offset, and SSM coefficient transform."""
    def untile(t, axis, width):
        keys = config.linear_num_key_heads
        repeats = config.linear_num_value_heads // keys
        return t.unflatten(axis, (repeats, keys, width)).transpose(axis, axis + 1).reshape(t.shape)

    if name == "ssm_a":
        data = (-data).log()
    elif name.endswith("norm.weight") and name != "ssm_norm.weight":
        data = data - 1
    if name in ("ssm_a", "ssm_dt.bias", "ssm_alpha.weight", "ssm_beta.weight"):
        data = untile(data, 0, 1)
    elif name in ("ssm_conv1d.weight", "attn_qkv.weight"):
        qk = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        data = torch.cat((data[:qk], untile(data[qk:], 0, config.linear_value_head_dim)))
        if name == "ssm_conv1d.weight":
            data = data.unsqueeze(1)
    elif name == "attn_gate.weight":
        data = untile(data, 0, config.linear_value_head_dim)
    elif name == "ssm_out.weight":
        data = untile(data, 1, config.linear_value_head_dim)
    return data.bfloat16().contiguous()


_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def _read_gguf(path):
    """Parse only the GGUF header, tensor directory and a few scalar metadata fields."""
    import mmap
    import struct
    import numpy as np
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
    from gguf.quants import quant_shape_to_byte_shape

    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version = struct.unpack_from("<II", mm, 0)
        if magic != 0x46554747:
            raise ValueError("GGUF magic invalid")
        if version not in (2, 3):
            raise ValueError(f"Sorry, file appears to be version {version} which we cannot handle")
        count_tensors, count_kv = struct.unpack_from("<QQ", mm, 8)
        offs = 24
        fields = {}

        def skip(offs, vtype):
            if vtype == 8:
                (n,) = struct.unpack_from("<Q", mm, offs)
                return offs + 8 + n
            if vtype == 9:
                etype, n = struct.unpack_from("<IQ", mm, offs)
                offs += 12
                if etype == 8:
                    for _ in range(n):
                        (ln,) = struct.unpack_from("<Q", mm, offs)
                        offs += 8 + ln
                    return offs
                if etype not in _SCALAR:
                    raise ValueError(f"Unknown/unhandled field type {etype}")
                return offs + n * _SCALAR[etype]
            if vtype not in _SCALAR:
                raise ValueError(f"Unknown/unhandled field type {vtype}")
            return offs + _SCALAR[vtype]

        for _ in range(count_kv):
            (klen,) = struct.unpack_from("<Q", mm, offs)
            offs += 8
            key = mm[offs:offs + klen].decode("utf-8")
            offs += klen
            (vtype,) = struct.unpack_from("<I", mm, offs)
            offs += 4
            if key in ("general.architecture", "split.count", "general.alignment"):
                if vtype == 8:
                    (n,) = struct.unpack_from("<Q", mm, offs)
                    val = mm[offs + 8:offs + 8 + n].decode("utf-8")
                elif vtype in (4, 5, 10, 11):
                    fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
                    val = struct.unpack_from(fmt, mm, offs)[0]
                else:
                    val = None
                fields[key] = val
            offs = skip(offs, vtype)
        infos = []
        for _ in range(count_tensors):
            (nlen,) = struct.unpack_from("<Q", mm, offs)
            offs += 8
            name = mm[offs:offs + nlen].decode("utf-8")
            offs += nlen
            (ndims,) = struct.unpack_from("<I", mm, offs)
            offs += 4
            dims = struct.unpack_from("<" + "Q" * ndims, mm, offs) if ndims else ()
            offs += 8 * ndims
            raw_dtype, tensor_off = struct.unpack_from("<IQ", mm, offs)
            offs += 12
            infos.append((name, dims, raw_dtype, tensor_off))
    alignment = fields.get("general.alignment")
    alignment = int(alignment) if alignment else 32
    if offs % alignment:
        offs += alignment - offs % alignment
    data_start = offs
    base = np.memmap(path, mode="r")
    tensors = {}
    for name, dims, raw_dtype, tensor_off in infos:
        if name in tensors:
            raise ValueError(f"Found duplicated tensor with name {name}")
        ggml_type = GGMLQuantizationType(raw_dtype)
        shape = np.array(dims, dtype=np.uint64)
        n_elems = int(np.prod(dims)) if dims else 1
        np_dims = tuple(reversed(dims))
        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
        n_bytes = n_elems * type_size // block_size
        data_offs = data_start + int(tensor_off)
        if ggml_type.name in ("F16", "F32", "F64", "I8", "I16", "I32", "I64"):
            item_type = {"F16": np.float16, "F32": np.float32, "F64": np.float64,
                         "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64}[ggml_type.name]
            item_count = n_elems
            arr = base[data_offs:data_offs + item_count * np.dtype(item_type).itemsize]
            data = arr.view(item_type).reshape(np_dims)
        else:
            byte_shape = quant_shape_to_byte_shape(np_dims, ggml_type)
            arr = base[data_offs:data_offs + n_bytes]
            data = arr.view(np.uint8).reshape(byte_shape)
        tensors[name] = _ReaderTensor(name, ggml_type, shape, n_elems, n_bytes, data_offs, data)
    if (fields.get("split.count") or 1) > 1:
        raise ValueError("Select a single-file Qwen3.5-27B GGUF. Split GGUF archives are not supported.")
    return fields.get("general.architecture"), tensors


class _ReaderTensor:
    __slots__ = ("name", "tensor_type", "shape", "n_elements", "n_bytes", "data_offset", "data")

    def __init__(self, name, tensor_type, shape, n_elements, n_bytes, data_offset, data):
        self.name, self.tensor_type, self.shape = name, tensor_type, shape
        self.n_elements, self.n_bytes, self.data_offset, self.data = n_elements, n_bytes, data_offset, data


class GGUFWeights:
    def __init__(self, path, config):
        try:
            import gguf
        except ImportError as exc:
            raise RuntimeError("Install gguf>=0.19.0 in ComfyUI's Python environment to use GGUF text encoders.") from exc

        path = Path(path)
        arch, tensors = _read_gguf(path)
        if arch != "qwen35":
            raise ValueError(f"Expected a Qwen3.5-27B language GGUF, got {path.name}")
        self.config = config
        # The tensor views keep their mmap alive; token metadata is skipped.
        self.tensors = tensors
        embed = self.tensors.get("token_embd.weight")
        if embed is None or tuple(embed.shape) != (config.hidden_size, config.vocab_size):
            raise ValueError("Expected a Qwen3.5-27B GGUF with the matching token embedding shape.")

    def embeddings(self, token_ids, device):
        embed = self.tensors["token_embd.weight"]
        ids = token_ids.reshape(-1).cpu().numpy()
        rows = embed.data[ids]
        return _decode(embed, rows, (len(ids), self.config.hidden_size), device).unsqueeze(0)

    def layer(self, i, module, device):
        state = {}
        prefix = f"blk.{i}."
        for key, parameter in module.state_dict().items():
            name = _NAMES[key]
            tensor = self.tensors.get(prefix + name)
            shape = tuple(parameter.shape)
            expected = (shape[0], shape[-1]) if name == "ssm_conv1d.weight" else shape
            merged = None
            if tensor is None and name in _MERGED:
                merged, trailing = _MERGED[name]
                tensor = self.tensors.get(prefix + merged)
            if tensor is None:
                raise ValueError(f"Qwen3.5 GGUF is missing {prefix}{name}")
            actual = tuple(reversed(tensor.shape.tolist()))
            raw = tensor.data
            file_offset = getattr(tensor, "data_offset", None)
            if merged is not None:
                c = self.config
                combined = (2 * c.linear_num_value_heads if merged == "ssm_beta_alpha.weight" else
                            2 * (c.linear_num_key_heads * c.linear_key_head_dim +
                                 c.linear_num_value_heads * c.linear_value_head_dim))
                if actual != (combined, c.hidden_size):
                    raise ValueError(f"Unexpected merged shape for {tensor.name}: {actual}")
                skip = actual[0] - shape[0] if trailing else 0
                raw = raw[-shape[0]:] if trailing else raw[:shape[0]]
                if file_offset is not None and raw.ndim == 2:
                    file_offset += skip * raw.shape[1] * raw.dtype.itemsize
            elif actual != expected:
                raise ValueError(f"Unexpected shape for {tensor.name}: {actual}, expected {expected}")
            state[key] = _restore(name, _decode(tensor, raw, expected, device, file_offset), self.config)
        module.load_state_dict(state, strict=True, assign=True)
