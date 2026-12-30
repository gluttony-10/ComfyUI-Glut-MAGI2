"""Small, offline checks for the Qwen3.5 GGUF reader and streaming path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from backend import qwen_gguf, text

try:
    import gguf
except ImportError:
    gguf = None

try:
    import transformers
except ImportError:
    transformers = None


def _ggml_tensor(name, weight, config):
    """Simulate llama.cpp's forward conversion using explicit V-head indices."""
    w = weight.detach().float()
    if name.endswith("norm.weight") and name != "ssm_norm.weight":
        w = w + 1
    if name == "ssm_a":
        w = -w.exp()

    keys, values = config.linear_num_key_heads, config.linear_num_value_heads
    ratio = values // keys
    order = [k * ratio + v for v in range(ratio) for k in range(keys)]
    width = config.linear_value_head_dim
    channels = [v * width + d for v in order for d in range(width)]
    if name in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
        w = w[order]
    elif name in ("ssm_conv1d.weight", "attn_qkv.weight"):
        qk = 2 * keys * config.linear_key_head_dim
        w = w[list(range(qk)) + [qk + c for c in channels]]
        if name == "ssm_conv1d.weight":
            w = w.squeeze(1)
    elif name == "attn_gate.weight":
        w = w[channels]
    elif name == "ssm_out.weight":
        w = w[:, channels]
    return w.contiguous().numpy()


def _write(path, model, merged):
    writer = gguf.GGUFWriter(path, "qwen35")
    q8 = gguf.GGMLQuantizationType.Q8_0
    embedding = gguf.quantize(model.embed_tokens.weight.detach().float().numpy(), q8)
    writer.add_tensor("token_embd.weight", embedding, raw_dtype=q8)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(torch.from_numpy(gguf.dequantize(embedding, q8)))

    for i, layer in enumerate(model.layers[:2]):
        tensors = {qwen_gguf._NAMES[k]: _ggml_tensor(qwen_gguf._NAMES[k], v, model.config)
                   for k, v in layer.state_dict().items()}
        if merged and i == 0:
            tensors["attn_qkv_gate.weight"] = np.concatenate(
                [tensors.pop("attn_qkv.weight"), tensors.pop("attn_gate.weight")])
            tensors["ssm_beta_alpha.weight"] = np.concatenate(
                [tensors.pop("ssm_beta.weight"), tensors.pop("ssm_alpha.weight")])
        for name, array in tensors.items():
            writer.add_tensor(f"blk.{i}.{name}", array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@unittest.skipUnless(gguf, "Requires gguf")
class QwenGGUFTest(unittest.TestCase):
    def compare_blocks(self, device):
        rng = np.random.default_rng(42)
        for name in sorted(qwen_gguf._FAST):
            qtype = gguf.GGMLQuantizationType[name]
            _, size = gguf.GGML_QUANT_SIZES[qtype]
            raw = rng.integers(0, 256, (33, size), dtype=np.uint8)
            # Finite FP16 scales. The remaining bytes exercise every bit plane.
            if name == "Q6_K":
                raw[:, -2:] = [31, 29]
            else:
                raw[:, :2] = [127, 48]
                if name != "Q8_0":
                    raw[:, 2:4] = [101, 34]
            expected = gguf.dequantize(raw, qtype)
            actual = qwen_gguf._unpack(torch.from_numpy(raw).to(device), name)
            torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected), rtol=0, atol=0)

    def test_packed_cpu(self):
        self.compare_blocks("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_packed_cuda(self):
        self.compare_blocks("cuda")

    @unittest.skipUnless(transformers and transformers.__version__ == text.TRANSFORMERS_VERSION,
                         "Requires MAGI-2's Qwen dependencies")
    def test_matches_hf_with_split_and_merged_projections(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        config = Qwen3_5TextConfig(
            vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                             "mrope_section": [1, 1, 1], "partial_rotary_factor": 0.25},
            attn_implementation="sdpa",
        )
        for merged in (False, True):
            with self.subTest(merged=merged), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(167)
                model = Qwen3_5TextModel(config).eval().requires_grad_(False).bfloat16()
                model.layers[0].linear_attn.dt_bias.normal_(std=0.1)
                model.layers[0].linear_attn.norm.weight.uniform_(0.7, 1.1)
                model.layers[1].self_attn.q_norm.weight.normal_(std=0.1)
                path = Path(tmp) / "qwen.gguf"
                _write(path, model, merged)
                loader = qwen_gguf.GGUFWeights(path, config)
                ids = torch.tensor([[10, 4, 33, 88, 4, 41, 74, 30, 42, 0]])
                # Read only requested token rows and decoder blocks 0 and 1.
                expected = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 use_cache=False, output_hidden_states=[1]).hidden_states[-3][0, 3:]
                with patch.object(qwen_gguf, "_CHUNK_ELEMENTS", 512):
                    actual = text._stream(config, loader, ids, 3, "cpu", lambda: None, feature_layer=1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                del loader


if __name__ == "__main__":
    unittest.main()
