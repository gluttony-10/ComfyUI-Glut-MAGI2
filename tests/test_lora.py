"""LoRA safetensors parsing and ConvRot-aware merge tests (CPU only)."""
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from backend.lora import apply_lora, load_lora
from backend.weights import rotate


class LoraTests(unittest.TestCase):
    def test_load_and_apply(self):
        torch.manual_seed(7)
        a = torch.randn(4, 256, dtype=torch.bfloat16)
        b = torch.randn(32, 4, dtype=torch.bfloat16)
        w = torch.randn(32, 256, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            save_file({
                "block.layers.0.attention.linear_qkv.lora_A": a,
                "block.layers.0.attention.linear_qkv.lora_B": b,
            }, path, metadata={"lora_rank": "4", "lora_alpha": "8"})
            adapters, meta = load_lora(path)
        self.assertEqual((meta["rank"], meta["alpha"]), (4, 8.0))
        adapter = adapters["block.layers.0.attention.linear_qkv"]
        self.assertAlmostEqual(adapter[2], 2.0)
        expected = (w.float() + 2.0 * (b.float() @ a.float())).bfloat16()
        got = apply_lora(w.clone(), adapter)
        torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)
        # ConvRot stores W @ H and rotates activations; LoRA A must enter in that basis.
        expected_rot = (w.float() + 2.0 * (b.float() @ rotate(a.float()))).bfloat16()
        got_rot = apply_lora(w.clone(), adapter, rotated=True)
        torch.testing.assert_close(got_rot, expected_rot, rtol=2e-2, atol=2e-2)

    def test_modality_axis(self):
        torch.manual_seed(11)
        a = torch.randn(3, 4, 256, dtype=torch.bfloat16)
        b = torch.randn(3, 32, 4, dtype=torch.bfloat16)
        w = torch.randn(32, 256, dtype=torch.bfloat16)
        adapter = (a, b, 1.0)
        expected = (w.float() + b[2].float() @ a[2].float()).bfloat16()
        got = apply_lora(w.clone(), adapter, kind=2)
        torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)
        with self.assertRaises(ValueError):
            apply_lora(w.clone(), adapter, kind=3)


if __name__ == "__main__":
    unittest.main()
