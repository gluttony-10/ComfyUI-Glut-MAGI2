"""Model discovery, offline tokenizers and workflow preflight."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import encoders


def folder(path, method=None, width=5120):
    path.mkdir(parents=True, exist_ok=True)
    data = {"text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "hidden_size": width}}
    if method:
        data["quantization_config"] = {"quant_method": method}
    for name in encoders.TOKENIZER_FILES:
        (path / name).write_text(json.dumps(data))
    (path / "model.safetensors").touch()
    return path


class EncoderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shared = self.root / "text_encoders"
        self.magi = self.root / "magi2"
        self.shared.mkdir()
        self.magi.mkdir()
        pkg = "_magi2_test"
        spec = importlib.util.spec_from_file_location(pkg, Path(__file__).resolve().parents[1] / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        paths = SimpleNamespace(models_dir=str(self.root), get_folder_paths=lambda key: [])
        mods = patch.dict(sys.modules, {pkg: module, "folder_paths": paths})
        mods.start()
        self.addCleanup(mods.stop)
        spec.loader.exec_module(module)
        self.nodes = module.nodes

    def test_auto_and_legacy(self):
        with self.assertRaises(FileNotFoundError) as missing:
            self.nodes._path("text_encoder", "auto")
        self.assertIn("Install Qwen3.5", str(missing.exception))
        self.assertIs(self.nodes.GlutMAGI2Generate.VALIDATE_INPUTS(model="MAGI-2-INT4-ConvRot"), True)
        raw = folder(self.magi / "text_encoder")
        (raw / "model.safetensors").unlink()
        folder(self.shared / "9B", width=4096)
        folder(self.shared / "unknown", method="unsupported")
        gguf = self.shared / "Qwen3.5-27B-Q4_K_M.gguf"
        gguf.write_bytes(b"GGUF")
        (self.shared / "Qwen3.5-27B-mmproj.gguf").touch()
        self.assertEqual(self.nodes._models("text_encoder"), {gguf.name: gguf})
        for choice in ["auto", "text_encoder", gguf.name]:
            self.assertEqual(self.nodes._path("text_encoder", choice), gguf)
        self.assertEqual(encoders.tokenizer_directory(gguf, [self.magi]), raw)
        (raw / "model.safetensors").touch()
        self.assertEqual(self.nodes._path("text_encoder", "auto"), raw)
        self.assertEqual(self.nodes._path("text_encoder", gguf.name), gguf)

    def test_shards_and_quant_config(self):
        for kind in ("awq", "gptq", "fp8"):
            path = folder(self.magi / kind, kind)
            self.assertEqual(encoders.config_for(path)["quant_method"], kind)
            self.assertIs(self.nodes.GlutMAGI2Generate.VALIDATE_INPUTS(model=kind), True)
            self.assertEqual(self.nodes._path("text_encoder", kind), path)
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": "lost.safetensors"}}))
            with self.assertRaises(FileNotFoundError) as lost:
                self.nodes._path("text_encoder", kind)
            self.assertIn("lost.safetensors", str(lost.exception))

    def test_early_errors(self):
        generate = self.nodes.GlutMAGI2Generate
        self.assertIs(generate.VALIDATE_INPUTS(width=640, height=352, fps=12.5), True)
        self.assertIn("height", generate.VALIDATE_INPUTS(width=640, height=360, fps=12.5))
        self.assertIn("fps", generate.VALIDATE_INPUTS(width=640, height=352, fps=24))
        self.assertIn("seconds", generate.VALIDATE_INPUTS(seconds=31))
        self.assertIn("steps", generate.VALIDATE_INPUTS(steps=0))
        self.assertIn("seed", generate.VALIDATE_INPUTS(seed=-1))
        self.assertIn("attention_backend", generate.VALIDATE_INPUTS(attention_backend="Unknown"))
        for backend in ("Default", "FlashAttention-2", "SageAttention", "Sol Sparse", "Spark Sparse"):
            self.assertIs(generate.VALIDATE_INPUTS(attention_backend=backend), True)
        for alias in ("Flash H8", "Spark"):
            self.assertIs(generate.VALIDATE_INPUTS(attention_backend=alias), True)
        self.assertIn("spark_keep_percent", generate.VALIDATE_INPUTS(spark_keep_percent=0))
        fields = generate.INPUT_TYPES()["required"]
        self.assertEqual(fields["attention_backend"][0],
                         ["Default", "FlashAttention-2", "SageAttention", "Sol Sparse", "Spark Sparse"])
        self.assertEqual(fields["lora"][0], ["None"])
        self.assertEqual(fields["lora"][1]["default"], "None")
        self.assertEqual(fields["spark_keep_percent"][1]["default"], 50)
        self.assertIs(generate.VALIDATE_INPUTS(model="../../etc/passwd"), True)
        with self.assertRaises(FileNotFoundError):
            self.nodes._path("model", "../../etc/passwd")
        with self.assertRaises(FileNotFoundError):
            self.nodes._path("video_decoder", "missing")
        with self.assertRaises(FileNotFoundError):
            self.nodes._path("audio_decoder", "missing")
        with self.assertRaises(FileNotFoundError):
            self.nodes._path("vae", "missing.pth")

    def test_lora_input_adapts_to_platform(self):
        generate = self.nodes.GlutMAGI2Generate
        lora_dir = self.magi / "lora"
        lora_dir.mkdir(parents=True, exist_ok=True)
        (lora_dir / "a.safetensors").write_bytes(b"x")
        choices, opts = generate.INPUT_TYPES()["required"]["lora"]
        self.assertEqual(choices, ["None", "a.safetensors"])
        self.assertEqual(opts["default"], "None")
        import folder_paths
        with patch.object(folder_paths, "get_personal_base_path", lambda: None, create=True):
            choices, opts = generate.INPUT_TYPES()["required"]["lora"]
            self.assertEqual(choices, [])
            self.assertEqual(opts["default"], "None")
            self.assertEqual(opts["rh_resource_model_picker"], "LORA")

    def test_single_node_and_adaptive(self):
        self.assertEqual(list(self.nodes.NODE_CLASS_MAPPINGS), ["GlutMAGI2Generate", "GlutMAGI2Reference"])
        self.assertEqual(self.nodes.NODE_DISPLAY_NAME_MAPPINGS,
                         {"GlutMAGI2Generate": "Glut MAGI-2 Generate",
                          "GlutMAGI2Reference": "Glut MAGI-2 Reference"})
        self.assertNotIn("MAGI2BlockSwap", self.nodes.NODE_CLASS_MAPPINGS)
        swap, tile = self.nodes._adaptive_settings(82.3, 200.0)
        self.assertEqual((swap.experts_per_batch, swap.token_chunk, swap.prefetch,
                          swap.fast_grouped_mm, swap.ram_cache_gb, swap.vram_cache_gb, tile),
                         (128, 4096, True, True, 0, 74, 0))
        swap, tile = self.nodes._adaptive_settings(24.0, 32.0)
        self.assertEqual((swap.experts_per_batch, swap.token_chunk, swap.vram_cache_gb, tile),
                         (64, 2048, 0, 512))
        swap, tile = self.nodes._adaptive_settings(15.5, 12.0)
        self.assertEqual((swap.experts_per_batch, swap.token_chunk, swap.prefetch, tile),
                         (32, 1024, False, 256))
        swap, tile = self.nodes._adaptive_settings(7.5, 8.0)
        self.assertEqual((swap.experts_per_batch, swap.token_chunk, swap.vram_cache_gb, tile),
                         (8, 512, 0, 128))
        lora_dir = self.magi / "lora"
        (lora_dir / "styles").mkdir(parents=True, exist_ok=True)
        (lora_dir / "styles" / "foo.safetensors").write_bytes(b"x")
        self.assertEqual(self.nodes._models("lora"), {"styles/foo.safetensors": lora_dir / "styles" / "foo.safetensors"})
        self.assertEqual(self.nodes._path("lora", "styles/foo.safetensors"), lora_dir / "styles" / "foo.safetensors")
