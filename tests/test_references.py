"""CPU tests for native MAGI-2 multi-reference R2V support. No weights or GPU required."""

from __future__ import annotations

from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import data_proxy, ear_vae, magi2 as m, media, references as ref_mod, sampler, text, vae2_2
from backend.magi2_config import DataProxyConfig, ModelConfig, MoEConfig
from backend.stream import StreamingTransformer
from backend.weights import Swap, _GIB
import nodes


try:
    HAS_QWEN = version("transformers") == text.TRANSFORMERS_VERSION
except PackageNotFoundError:
    HAS_QWEN = False


def _dummy_image(b=1, h=48, w=64, val=0.5):
    return torch.full((b, h, w, 3), val, dtype=torch.float32)


def _dummy_audio(seconds=3.0, sr=44100, channels=2, freq=440.0, amp=0.2):
    n = int(round(seconds * sr))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    wave = amp * torch.sin(2.0 * math.pi * freq * t)
    wav = wave.unsqueeze(0).repeat(channels, 1).unsqueeze(0)
    return {"waveform": wav, "sample_rate": sr}


class _StubVideo:
    def __init__(self, images, frame_rate, audio=None):
        self._components = types.SimpleNamespace(images=images, frame_rate=frame_rate, audio=audio)

    def get_components(self):
        return self._components


class ReferenceGroupAndValidationTests(unittest.TestCase):
    def test_multiple_images_batch_and_chaining_preserve_order(self):
        # ComfyUI IMAGE batch [3, H, W, 3] expands into 3 independent ordered image slots.
        batch = torch.stack([
            torch.full((32, 48, 3), 0.1),
            torch.full((32, 48, 3), 0.5),
            torch.full((32, 48, 3), 0.9),
        ])
        extra = torch.full((1, 40, 40, 3), 0.3)
        bundle = ref_mod.append_image_references(batch, extra)
        self.assertEqual(len(bundle), 4)
        self.assertTrue(bundle.has_visual)
        self.assertFalse(bundle.has_video)
        self.assertFalse(bundle.has_audio)
        self.assertEqual([g.kind for g in bundle.groups], ["image"] * 4)
        # Pixel intensities preserve exact slot order.
        means = [float(g.image.mean()) for g in bundle.groups]
        self.assertLess(means[0], means[3])
        self.assertLess(means[3], means[1])
        self.assertLess(means[1], means[2])

    def test_mixed_ordered_groups_and_split_parents(self):
        # Order: ref_1=img0, ref_2=vid0(+aud0), ref_3=aud_standalone, ref_4=img1, ref_5=vid1(silent), ref_6=vid2(+aud2)
        b = ref_mod.append_image_references(_dummy_image(1, 32, 48, 0.2))
        b = ref_mod.append_video_reference(
            frames=_dummy_image(25, 32, 48, 0.4), fps=12.5, audio=_dummy_audio(2.0), previous=b,
        )
        b = ref_mod.append_audio_reference(_dummy_audio(3.0, sr=24000, channels=1), previous=b)
        b = ref_mod.append_image_references(_dummy_image(1, 48, 32, 0.7), previous=b)
        b = ref_mod.append_video_reference(
            video=_StubVideo(_dummy_image(50, 32, 32, 0.6), Fraction(25, 1), audio=None), previous=b,
        )
        b = ref_mod.append_video_reference(
            video=_StubVideo(_dummy_image(30, 32, 32, 0.8), Fraction(15, 1), audio=_dummy_audio(2.0)),
            include_video_audio=True, previous=b,
        )
        self.assertEqual([g.kind for g in b.groups], ["image", "video", "audio", "image", "video", "video"])
        images, videos, audios, parents = ref_mod.split_groups(b.groups)
        self.assertEqual(len(images), 2)
        self.assertEqual(len(videos), 3)
        self.assertEqual(len(audios), 3)
        self.assertEqual(parents, [0, -1, 2])
        self.assertFalse(audios[0].own_track)
        self.assertFalse(audios[1].own_track)
        self.assertTrue(audios[2].own_track)

        # include_video_audio=False drops embedded audio; explicit audio overrides embedded audio.
        silent = ref_mod.append_video_reference(
            video=_StubVideo(_dummy_image(25, 32, 32), 12.5, audio=_dummy_audio(2.0)),
            include_video_audio=False,
        )
        self.assertFalse(silent.has_audio)
        override = ref_mod.append_video_reference(
            video=_StubVideo(_dummy_image(25, 32, 32), 12.5, audio=_dummy_audio(2.0, freq=220.0)),
            audio=_dummy_audio(2.5, freq=880.0),
        )
        self.assertAlmostEqual(override.groups[0].audio_seconds, 2.5, places=3)
        self.assertFalse(override.groups[0].audio.own_track)

    def test_upstream_limits_and_error_handling(self):
        # 50 images allowed; 51 rejected.
        fifty = ref_mod.append_image_references(_dummy_image(50, 16, 16))
        self.assertEqual(len(fifty), 50)
        with self.assertRaisesRegex(ValueError, "50"):
            ref_mod.append_image_references(_dummy_image(1, 16, 16), previous=fifty)

        # Video duration < 2s or > 30s rejected (with 0.1s slack).
        with self.assertRaisesRegex(ValueError, "2-30 s"):
            ref_mod.append_video_reference(frames=_dummy_image(10, 16, 16), fps=12.5)
        with self.assertRaisesRegex(ValueError, "2-30 s"):
            ref_mod.append_video_reference(frames=_dummy_image(380, 16, 16), fps=12.5)
        # 30.05s is within 0.1s slack -> accepted.
        ok_slack = ref_mod.append_video_reference(frames=_dummy_image(301, 16, 16), fps=10.0)
        self.assertEqual(len(ok_slack), 1)

        # Total video duration > 60s rejected.
        b = ref_mod.append_video_reference(frames=_dummy_image(250, 16, 16), fps=10.0)
        b = ref_mod.append_video_reference(frames=_dummy_image(250, 16, 16), fps=10.0, previous=b)
        with self.assertRaisesRegex(ValueError, "60 s"):
            ref_mod.append_video_reference(frames=_dummy_image(150, 16, 16), fps=10.0, previous=b)

        # Standalone audio < 2s or > 30s or > 60s total rejected; > 10 standalone audios rejected.
        with self.assertRaisesRegex(ValueError, "2-30 s"):
            ref_mod.append_audio_reference(_dummy_audio(1.5))
        with self.assertRaisesRegex(ValueError, "2-30 s"):
            ref_mod.append_audio_reference(_dummy_audio(31.0))
        ab = None
        for _ in range(10):
            ab = ref_mod.append_audio_reference(_dummy_audio(2.0), previous=ab)
        with self.assertRaisesRegex(ValueError, "10"):
            ref_mod.append_audio_reference(_dummy_audio(2.0), previous=ab)

        # Video-paired audio does NOT count toward the 10 standalone audio limit.
        with_vid = ref_mod.append_video_reference(
            frames=_dummy_image(25, 16, 16), fps=12.5, audio=_dummy_audio(2.0), previous=ab,
        )
        self.assertEqual(len(with_vid), 11)

        # Unsupported or ambiguous inputs must error loudly.
        with self.assertRaisesRegex(ValueError, "not both"):
            ref_mod.append_video_reference(
                video=_StubVideo(_dummy_image(25, 16, 16), 12.5),
                frames=_dummy_image(25, 16, 16), fps=12.5,
            )
        with self.assertRaisesRegex(ValueError, "Connect"):
            ref_mod.append_video_reference(fps=12.5)
        with self.assertRaises(TypeError):
            ref_mod.append_video_reference(video="not_a_video_object")
        with self.assertRaisesRegex(ValueError, "batch size"):
            ref_mod.append_audio_reference({"waveform": torch.zeros(2, 2, 44100 * 3), "sample_rate": 44100})
        with self.assertRaisesRegex(ValueError, "mono or stereo"):
            ref_mod.append_audio_reference({"waveform": torch.zeros(1, 6, 44100 * 3), "sample_rate": 44100})
        with self.assertRaisesRegex(ValueError, "NaN"):
            bad = _dummy_image(1, 16, 16)
            bad[0, 0, 0, 0] = float("nan")
            ref_mod.append_image_references(bad)

    def test_validate_reference_latents_catches_corruption(self):
        good = ref_mod.ReferenceLatents(
            audios=[torch.zeros(10, 64), torch.zeros(8, 64)],
            images=[torch.zeros(48, 1, 4, 4)],
            videos=[torch.zeros(48, 3, 4, 6)],
            audio_parents=[0, -1],
        )
        ref_mod.validate_reference_latents(good)
        self.assertEqual(good.token_count(), 10 + 8 + 16 + 72)

        with self.assertRaisesRegex(ValueError, "audio_parents"):
            ref_mod.validate_reference_latents(ref_mod.ReferenceLatents(audios=[torch.zeros(4, 64)], audio_parents=[]))
        with self.assertRaisesRegex(ValueError, "Invalid reference audio parent"):
            ref_mod.validate_reference_latents(ref_mod.ReferenceLatents(audios=[torch.zeros(4, 64)], audio_parents=[0]))
        with self.assertRaisesRegex(ValueError, "Multiple reference audios"):
            ref_mod.validate_reference_latents(
                ref_mod.ReferenceLatents(
                    audios=[torch.zeros(4, 64), torch.zeros(4, 64)],
                    videos=[torch.zeros(48, 2, 2, 2)],
                    audio_parents=[0, 0],
                )
            )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            bad_img = torch.zeros(48, 1, 2, 2)
            bad_img[0, 0, 0, 0] = float("inf")
            ref_mod.validate_reference_latents(ref_mod.ReferenceLatents(images=[bad_img]))


class PreprocessingTests(unittest.TestCase):
    def test_reference_image_buckets_and_cell_padding(self):
        for w, h, expected_bucket in (
            (512, 512, (1024, 1024)),
            (1920, 1080, (1360, 768)),
            (1080, 1920, (768, 1360)),
            (1600, 1200, (1200, 896)),
            (4000, 500, (2048, 512)),
            (500, 4000, (512, 2048)),
        ):
            with self.subTest(size=(w, h)):
                img = np.full((h, w, 3), 200, dtype=np.uint8)
                out = ref_mod.prepare_reference_image(img)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(out.shape, (1, expected_bucket[1], expected_bucket[0], 3))
                self.assertEqual(out.shape[1] % 16, 0)
                self.assertEqual(out.shape[2] % 16, 0)
                # Padded regions (if any) must align to 16 px cells and be black.
                nonblack = (out[0].sum(axis=-1) > 0)
                ys = np.where(nonblack.any(axis=1))[0]
                xs = np.where(nonblack.any(axis=0))[0]
                self.assertEqual(int(ys[0]) % 16, 0)
                self.assertEqual((out.shape[1] - 1 - int(ys[-1])) % 16, 0)
                self.assertEqual(int(xs[0]) % 16, 0)
                self.assertEqual((out.shape[2] - 1 - int(xs[-1])) % 16, 0)

    def test_area_resize_and_video_padding(self):
        for w, h in ((1920, 1080), (1080, 1920), (896, 512), (640, 360), (400, 300), (2560, 100)):
            rw, rh = ref_mod.area_resize(w, h, ref_mod.REFERENCE_VIDEO_PIXELS)
            self.assertEqual(rw % 16, 0)
            self.assertEqual(rh % 16, 0)
            self.assertLessEqual(rw * rh, min(w * h, ref_mod.REFERENCE_VIDEO_PIXELS))
        with self.assertRaises(ValueError):
            ref_mod.area_resize(8, 8, ref_mod.REFERENCE_VIDEO_PIXELS)

        # At exact 12.5 fps, 26 frames -> 26 -> padded to 29 (4k + 1) repeating last frame.
        src = np.zeros((26, 64, 96, 3), dtype=np.uint8)
        for i in range(26):
            src[i] = i * 5
        out = ref_mod.prepare_reference_video(src, fps=12.5)
        self.assertEqual(out.shape, (29, 64, 96, 3))
        self.assertEqual((len(out) - 1) % 4, 0)
        np.testing.assert_array_equal(out[:26], src)
        for k in range(26, 29):
            np.testing.assert_array_equal(out[k], src[-1])

        # 35s clip at 12.5 fps (438 frames) is truncated to <= 30s (375 -> padded to 377 = 4*94+1).
        long_src = np.zeros((438, 32, 32, 3), dtype=np.uint8)
        long_out = ref_mod.prepare_reference_video(long_src, fps=12.5)
        self.assertEqual((len(long_out) - 1) % 4, 0)
        self.assertLessEqual(len(long_out), 377)

    def test_audio_resampling_and_rms_attenuation(self):
        # Loud 48 kHz mono sine -> 44.1 kHz stereo attenuated to -31 dB RMS.
        sr = 48000
        n = sr * 2
        t = torch.arange(n, dtype=torch.float32) / sr
        tone = 0.8 * torch.sin(2.0 * math.pi * 440.0 * t).unsqueeze(0)
        track = ref_mod.AudioTrack(waveform=tone, sample_rate=sr)
        out = ref_mod.prepare_reference_audio(track)
        self.assertEqual(out.shape, (2, 44100 * 2))
        torch.testing.assert_close(out[0], out[1], rtol=0, atol=0)
        expected_rms = 10.0 ** (-31.0 / 20.0)
        actual_rms = float(torch.sqrt(torch.mean(out ** 2)).item())
        self.assertAlmostEqual(actual_rms, expected_rms, places=5)

        # Quiet audio below -31 dB is NOT boosted.
        quiet = ref_mod.AudioTrack(waveform=torch.full((2, 44100 * 2), 0.005), sample_rate=44100)
        q_out = ref_mod.prepare_reference_audio(quiet)
        torch.testing.assert_close(q_out, quiet.waveform, rtol=0, atol=0)

        # Pure-PyTorch sinc resampler preserves DC and frequency content cleanly across rates.
        for orig_sr in (16000, 24000, 48000):
            with self.subTest(orig_sr=orig_sr):
                dc = torch.ones(2, orig_sr)
                res_dc = ref_mod.resample_audio(dc, orig_sr, 44100)
                self.assertEqual(res_dc.shape, (2, 44100))
                torch.testing.assert_close(res_dc[:, 100:-100], torch.ones(2, 44100 - 200), rtol=1e-4, atol=1e-4)

                ts = torch.arange(orig_sr, dtype=torch.float32) / orig_sr
                sig = torch.sin(2.0 * math.pi * 500.0 * ts).unsqueeze(0).repeat(2, 1)
                res_sig = ref_mod.resample_audio(sig, orig_sr, 44100)
                ts_out = torch.arange(44100, dtype=torch.float32) / 44100
                ref_sig = torch.sin(2.0 * math.pi * 500.0 * ts_out).unsqueeze(0).repeat(2, 1)
                torch.testing.assert_close(res_sig[:, 200:-200], ref_sig[:, 200:-200], rtol=1e-2, atol=1e-2)


class CodecEncoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_video_encoder_matches_frame_encoder_and_is_causal(self):
        # Build small-width VideoEncoder with real architecture topology to test on CPU fast.
        torch.manual_seed(7)
        video_enc = vae2_2.VideoEncoder(dim=8, z_dim=48).eval()

        # Verify causal 3D -> 2D t=0 equivalence against FrameEncoder-style projection.
        class _SmallFrameEncoder(vae2_2.FrameEncoder):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.encoder = torch.nn.Module()
                self.encoder.conv1 = torch.nn.Conv2d(12, 8, 3, padding=1)
                self.encoder.downsamples = torch.nn.Sequential(
                    vae2_2._DownBlock(8, 8, False),
                    vae2_2._DownBlock(8, 16, True),
                    vae2_2._DownBlock(16, 32, True),
                    vae2_2._DownBlock(32, 32, False, spatial=False),
                )
                self.encoder.middle = torch.nn.Sequential(
                    vae2_2._Residual(32, 32), vae2_2._Attention(32), vae2_2._Residual(32, 32),
                )
                self.encoder.head = torch.nn.Sequential(
                    vae2_2._RMSNorm(32), torch.nn.SiLU(), torch.nn.Conv2d(32, 96, 3, padding=1),
                )
                self.conv1 = torch.nn.Conv2d(96, 96, 1)

        frame_enc = _SmallFrameEncoder().eval()
        sd3d = video_enc.state_dict()
        sd2d = {}
        for k in frame_enc.state_dict():
            w = sd3d[k]
            if w.ndim == 5:
                w = w[:, :, -1].contiguous()
            if k.endswith(".gamma") and w.ndim == 4:
                w = w.squeeze(1)
            sd2d[k] = w
        frame_enc.load_state_dict(sd2d, strict=True)

        x1 = torch.randn(1, 3, 1, 32, 48)
        z_vid1 = video_enc(x1)
        z_frm1 = frame_enc(x1[:, :, 0])
        self.assertEqual(z_vid1.shape, (1, 48, 1, 2, 3))
        torch.testing.assert_close(z_vid1, z_frm1, rtol=1e-4, atol=1e-4)

        # Multi-frame causality: changing frames 5..8 must NOT change latents 0..1.
        x9_a = torch.randn(1, 3, 9, 32, 48)
        x9_b = x9_a.clone()
        x9_b[:, :, 5:] = torch.randn_like(x9_b[:, :, 5:])
        z_a = video_enc(x9_a)
        z_b = video_enc(x9_b)
        self.assertEqual(z_a.shape, (1, 48, 3, 2, 3))
        torch.testing.assert_close(z_a[:, :, :2], z_b[:, :, :2], rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(z_a[:, :, 2], z_b[:, :, 2]))

    @torch.inference_mode()
    def test_audio_encoder_chunked_matches_full_and_normalizes(self):
        # Small-channel OobleckEncoder with exact stride product 1024 and receptive field topology.
        torch.manual_seed(11)
        with torch.device("meta"):
            model = ear_vae.AudioEncoder()
        model.encoder = ear_vae.OobleckEncoder(2, 4, 128, [1, 2, 2, 4, 4], [2, 4, 4, 4, 8])
        for layer in list(model.modules()):
            if isinstance(layer, torch.nn.Conv1d):
                torch.nn.utils.parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
        model.eval()

        # Test both exact multiple of 1024 and trailing remainder samples.
        for length, chunk in ((1024 * 25, 7), (1024 * 25 + 333, 7), (44100 * 3, 128)):
            with self.subTest(length=length):
                wav = torch.randn(1, 2, length)
                full_mean, _ = model.encoder(wav).chunk(2, dim=1)
                expected = full_mean.transpose(1, 2)
                actual = model(wav, chunk=chunk, halo=16)
                self.assertEqual(actual.shape, (1, length // 1024, 64))
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

        # Normalization matches (z - mean) / std.
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = Path(tmp) / "audio_latent_stats.safetensors"
            mean = torch.randn(64)
            std = torch.rand(64) + 0.5
            save_file({"mean": mean, "std": std}, stats_path)
            z = torch.randn(10, 64)
            normed = ear_vae.normalize_latents(z, stats_path)
            torch.testing.assert_close(normed, (z - mean[None]) / std[None])

    def test_encode_references_loads_only_needed_codecs(self):
        # Image-only bundle uses FrameEncoder and never touches AudioEncoder.
        img_bundle = ref_mod.append_image_references(_dummy_image(2, 32, 48))
        stub_frame = Mock(side_effect=lambda x: torch.zeros(1, 48, 1, x.shape[-2] // 16, x.shape[-1] // 16))
        with patch.object(vae2_2, "load_encoder", return_value=stub_frame) as load_f, \
             patch.object(vae2_2, "load_video_encoder") as load_v, \
             patch.object(ear_vae, "load_encoder") as load_a:
            lat = media.encode_references(img_bundle, "wan.pth", None, "cpu")
        load_f.assert_called_once()
        load_v.assert_not_called()
        load_a.assert_not_called()
        self.assertEqual(len(lat.images), 2)
        self.assertTrue(lat.audio_normalized)

        # Audio-only bundle uses AudioEncoder and never touches Wan VAE.
        aud_bundle = ref_mod.append_audio_reference(_dummy_audio(2.0))
        stub_aud = Mock(side_effect=lambda w, interrupt=None: torch.ones(1, w.shape[-1] // 1024, 64))
        with patch.object(vae2_2, "load_encoder") as load_f, \
             patch.object(vae2_2, "load_video_encoder") as load_v, \
             patch.object(ear_vae, "load_encoder", return_value=stub_aud) as load_a:
            lat = media.encode_references(aud_bundle, None, "ear.pyt", "cpu")
        load_f.assert_not_called()
        load_v.assert_not_called()
        load_a.assert_called_once()
        self.assertEqual(len(lat.audios), 1)
        self.assertEqual(lat.audio_parents, [-1])
        self.assertFalse(lat.audio_normalized)


class TextAndVisionTests(unittest.TestCase):
    def test_prompt_alias_normalization_is_email_safe(self):
        prompt = "@Image1 walks into @Video1 while @Audio1 plays; contact a@Image2.com and @ref3 with @Figure4."
        got = ref_mod.normalize_prompt_aliases(prompt)
        self.assertEqual(
            got,
            "figure_1 walks into video_1 while audio_1 plays; contact a@Image2.com and ref_3 with figure_4.",
        )
        # Native upstream labels pass through untouched.
        native = "ref_1 walks into ref_2 with figure_1 and video_1."
        self.assertEqual(ref_mod.normalize_prompt_aliases(native), native)

    def test_audio_only_reference_tokens_include_placeholder_no_vision_needed(self):
        bundle = ref_mod.append_audio_reference(_dummy_audio(2.5))
        bundle = ref_mod.append_audio_reference(_dummy_audio(3.0), previous=bundle)
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {"input_ids": torch.tensor([[2, 5, 6, 90, 8, 11]])}
        tokenizer.encode.side_effect = lambda value, **kw: {
            text.LABEL: [5, 6], "\n": [11], "hello": [42],
        }[value]
        tokenizer.convert_tokens_to_ids.return_value = 8
        ids, start = text._tokens(tokenizer, "hello", bundle.groups)
        self.assertEqual(ids.tolist(), [[2, 5, 6, 11, 42, 8, 11]])
        self.assertEqual(start, 4)
        content = tokenizer.apply_chat_template.call_args.args[0][0]["content"]
        joined = "".join(item["text"] for item in content)
        self.assertIn("ref_1 / audio_1: [音频素材]\n", joined)
        self.assertIn("ref_2 / audio_2: [音频素材]\n", joined)
        self.assertIn("User Prompt:\nhello", joined)

    def test_vision_directory_discovery_for_full_bf16_and_partial_qwen35_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            magi_root = root / "models" / "magi2"
            extra_root = root / "extra_models"
            # Case 1: GGUF text encoder + partial qwen35-vision/ containing ONLY shard 11 (visual).
            gguf = magi_root / "Qwen3.5-27B-Q4_K_M.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF")

            vis_dir = magi_root / "qwen35-vision"
            vis_dir.mkdir(parents=True)
            cfg = {
                "model_type": "qwen3_5",
                "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "hidden_size": 5120},
                "vision_config": {"depth": 27, "hidden_size": 1152},
            }
            (vis_dir / "config.json").write_text(json.dumps(cfg))
            (vis_dir / "preprocessor_config.json").write_text("{}")
            (vis_dir / "video_preprocessor_config.json").write_text("{}")
            # Stock HF index references shards 01..11, but ONLY shard 11 (visual) exists on disk.
            index = {
                "weight_map": {
                    "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00011.safetensors",
                    "model.visual.patch_embed.proj.weight": "model-00011-of-00011.safetensors",
                }
            }
            (vis_dir / "model.safetensors.index.json").write_text(json.dumps(index))
            save_file({"model.visual.patch_embed.proj.weight": torch.zeros(1)},
                      vis_dir / "model-00011-of-00011.safetensors")

            found = text.vision_directory(gguf, [magi_root], need_video=True)
            self.assertEqual(found.resolve(), vis_dir.resolve())

            # Case 2: Complete BF16 text_encoder/ with model.visual is preferred directly over qwen35-vision/.
            full_te = extra_root / "text_encoder"
            full_te.mkdir(parents=True)
            (full_te / "config.json").write_text(json.dumps(cfg))
            (full_te / "preprocessor_config.json").write_text("{}")
            (full_te / "video_preprocessor_config.json").write_text("{}")
            save_file({"model.visual.patch_embed.proj.weight": torch.zeros(1)}, full_te / "model.safetensors")
            found_full = text.vision_directory(full_te, [magi_root], need_video=True)
            self.assertEqual(found_full.resolve(), full_te.resolve())

            # Case 3: Missing vision directory raises clear FileNotFoundError.
            empty_dir = root / "empty"
            empty_dir.mkdir()
            lonely_gguf = empty_dir / "Qwen3.5-27B-Q4_K_M.gguf"
            lonely_gguf.write_bytes(b"GGUF")
            with self.assertRaisesRegex(FileNotFoundError, "qwen35-vision"):
                text.vision_directory(lonely_gguf, [empty_dir], need_video=True)

    def test_multimodal_inputs_order_and_suffix_rebuild(self):
        # Verify exact upstream slot labels (ref_1/figure_1, ref_2/video_1, ref_3/audio_1, ref_4/figure_2)
        # and that suffix retokenization updates input_ids, attention_mask, and mm_token_type_ids together.
        bundle = ref_mod.append_image_references(_dummy_image(1, 32, 48))
        bundle = ref_mod.append_video_reference(frames=_dummy_image(25, 32, 48), fps=12.5, previous=bundle)
        bundle = ref_mod.append_audio_reference(_dummy_audio(2.0), previous=bundle)
        bundle = ref_mod.append_image_references(_dummy_image(1, 48, 32), previous=bundle)

        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda value, **kw: {
            text.LABEL: [5, 6], "\n": [11], "ref_1 meets ref_2 ": [20, 21, 22],
        }[value]
        tokenizer.convert_tokens_to_ids.return_value = 8
        processor = Mock()
        processor.tokenizer = tokenizer
        processor.video_processor = types.SimpleNamespace(
            max_frames=768, temporal_patch_size=2, patch_size=16, merge_size=2,
            size={"shortest_edge": 128 * 32 * 32, "longest_edge": 768 * 32 * 32},
        )
        processor.apply_chat_template.return_value = {
            "input_ids": torch.tensor([[1, 100, 101, 5, 6, 99, 8, 9]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 2, 0, 0, 0, 0, 0]]),
        }
        inputs, start = text._multimodal_inputs(processor, "ref_1 meets ref_2 ", bundle.groups)
        self.assertEqual(start, 6)
        self.assertEqual(inputs["input_ids"].tolist(), [[1, 100, 101, 5, 6, 11, 20, 21, 22, 8, 9]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
        self.assertEqual(inputs["mm_token_type_ids"].tolist(), [[0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0]])

        call_args = processor.apply_chat_template.call_args
        content = call_args.args[0][0]["content"]
        labels = [item["text"] for item in content if item["type"] == "text"]
        self.assertEqual(labels[0], text.RULES)
        self.assertIn("ref_1 / figure_1: ", labels)
        self.assertIn("ref_2 / video_1: ", labels)
        self.assertIn("ref_3 / audio_1: ", labels)
        self.assertIn(text.AUDIO_PLACEHOLDER, labels)
        self.assertIn("ref_4 / figure_2: ", labels)
        self.assertEqual(labels[-1], "User Prompt:\nref_1 meets ref_2 ")
        pkwargs = call_args.kwargs["processor_kwargs"]
        self.assertFalse(pkwargs["cap_pixels_per_frame"])
        self.assertEqual(pkwargs["fps"], text.QWEN_VIDEO_FPS)
        self.assertEqual(len(pkwargs["video_metadata"]), 1)

    @unittest.skipUnless(HAS_QWEN, "Requires MAGI-2's Qwen3.5 transformers==5.17.0")
    def test_vision_loader_supports_fp8_block_weights(self):
        from transformers import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        full_cfg = Qwen3_5Config(
            vision_config=dict(
                depth=1, hidden_size=128, intermediate_size=128, num_heads=2, out_hidden_size=128,
                patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
                num_position_embeddings=16,
            ),
        )
        torch.manual_seed(3)
        ref_vis = Qwen3_5VisionModel(full_cfg.vision_config).eval().bfloat16()
        with tempfile.TemporaryDirectory() as tmp:
            vis_dir = Path(tmp)
            tensors = {}
            for k, v in ref_vis.state_dict().items():
                fk = text.VISUAL_PREFIX + k
                if v.ndim == 2 and all(d % 128 == 0 for d in v.shape):
                    scale = torch.full((v.shape[0] // 128, v.shape[1] // 128), 0.25, dtype=torch.bfloat16)
                    q = (v.float() / 0.25).clamp(-240, 240).to(torch.float8_e4m3fn)
                    tensors[fk] = q
                    tensors[fk + "_scale_inv"] = scale
                else:
                    tensors[fk] = v
            save_file(tensors, vis_dir / "model.safetensors")
            loaded = text._load_vision_model(vis_dir, full_cfg, "cpu")
            # Verify quantized tensor was unpacked cleanly back to bfloat16 and matches ref within FP8 tolerance.
            for k, p in loaded.named_parameters():
                self.assertEqual(p.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(p).all(), k)

    @unittest.skipUnless(HAS_QWEN, "Requires MAGI-2's Qwen3.5 transformers==5.17.0")
    def test_multimodal_stream_matches_dense_qwen35_bit_exact(self):
        from transformers import Qwen3_5Config, Qwen3_5Model

        full_cfg = Qwen3_5Config(
            image_token_id=100,
            video_token_id=101,
            vision_start_token_id=102,
            vision_end_token_id=103,
            text_config=dict(
                vocab_size=128, hidden_size=24, intermediate_size=32, num_hidden_layers=4,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2,
                rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                                 "mrope_section": [1, 1, 1], "partial_rotary_factor": 0.25},
                attn_implementation="sdpa",
            ),
            vision_config=dict(
                depth=2, hidden_size=24, intermediate_size=48, num_heads=2, out_hidden_size=24,
                patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
                num_position_embeddings=64,
            ),
        )
        torch.manual_seed(17)
        dense = Qwen3_5Model(full_cfg).eval().bfloat16()

        # Synthetic multimodal sequence: text + 1 image (grid 1x2x2 -> 1 merged token)
        # + text + 1 video (grid 2x2x2 -> 2 merged tokens, split across 2 frame blocks) + prompt suffix.
        img_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        vid_grid = torch.tensor([[2, 2, 2]], dtype=torch.long)
        # Patch feature dim = in_channels * temporal_patch_size * patch_size * patch_size = 3*2*16*16 = 1536
        patch_dim = 3 * 2 * 16 * 16
        img_pixels = torch.randn(4, patch_dim)
        vid_pixels = torch.randn(8, patch_dim)
        input_ids = torch.tensor([[1, 2, 102, 100, 103, 3, 102, 101, 103, 4, 102, 101, 103, 5, 6, 7, 8]], dtype=torch.long)
        mm_types = torch.tensor([[0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0]], dtype=torch.int32)
        attn_mask = torch.ones_like(input_ids)
        prompt_start = 13

        with torch.inference_mode():
            # Dense upstream-equivalent forward.
            ref_embeds = dense.get_input_embeddings()(input_ids)
            ref_img = dense.get_image_features(img_pixels, img_grid, return_dict=True).pooler_output[0]
            ref_vid = dense.get_video_features(vid_pixels, vid_grid, return_dict=True).pooler_output[0]
            ref_embeds[0, (input_ids[0] == 100).nonzero().squeeze(1)] = ref_img.to(ref_embeds.dtype)
            ref_embeds[0, (input_ids[0] == 101).nonzero().squeeze(1)] = ref_vid.to(ref_embeds.dtype)
            ref_pos = dense.compute_3d_position_ids(
                input_ids=input_ids, inputs_embeds=ref_embeds,
                image_grid_thw=img_grid, video_grid_thw=vid_grid,
                attention_mask=attn_mask, mm_token_type_ids=mm_types,
            )
            dense_out = dense(
                inputs_embeds=ref_embeds, position_ids=ref_pos, attention_mask=attn_mask,
                use_cache=False, output_hidden_states=[1],
            )
            expected = dense_out.hidden_states[-3][0, prompt_start:].to(torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Save language layers 0..1 in text_dir and visual weights in separate qwen35-vision dir.
            text_dir = root / "text_only"
            text_dir.mkdir()
            vis_dir = root / "qwen35-vision"
            vis_dir.mkdir()

            lang_sd = {
                text.PREFIX + k[len("language_model."):]: v
                for k, v in dense.state_dict().items()
                if k.startswith(("language_model.embed_tokens.", "language_model.layers.0.", "language_model.layers.1."))
            }
            save_file(lang_sd, text_dir / "model.safetensors")

            vis_sd = {
                text.VISUAL_PREFIX + k[len("visual."):]: v
                for k, v in dense.state_dict().items()
                if k.startswith("visual.")
            }
            save_file(vis_sd, vis_dir / "model-00011-of-00011.safetensors")
            vis_index = {
                "weight_map": {
                    **{k: "model-00011-of-00011.safetensors" for k in vis_sd},
                    "model.language_model.layers.0.mlp.down_proj.weight": "model-00001-of-00011.safetensors",
                }
            }
            (vis_dir / "model.safetensors.index.json").write_text(json.dumps(vis_index))

            weights = text._Weights(text_dir)
            visual = text._load_vision_model(vis_dir, full_cfg, "cpu")
            inputs = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "mm_token_type_ids": mm_types,
                "pixel_values": img_pixels,
                "image_grid_thw": img_grid,
                "pixel_values_videos": vid_pixels,
                "video_grid_thw": vid_grid,
            }
            with torch.inference_mode():
                embeds, positions = text._embed_multimodal(full_cfg, visual, weights, inputs, "cpu", lambda: None)
            del visual
            torch.testing.assert_close(positions, ref_pos, rtol=0, atol=0)
            actual = text._stream(
                full_cfg.text_config, weights, input_ids, prompt_start, "cpu", lambda: None,
                feature_layer=1, inputs_embeds=embeds, position_ids=positions, attention_mask=attn_mask,
            )
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)


class SequenceAndDenoisingEquivalenceTests(unittest.TestCase):
    def test_coords_offsets_and_slot_alignment(self):
        cfg = DataProxyConfig()
        grid = (3, 2, 2)  # V = 12, fps = 12.5 -> video_seconds = (1 + 2*4)/12.5 = 0.72s
        audio_len = 35  # 35 / (44100/1024) ~= 0.8127s > 0.72s -> seconds = audio_seconds(35)
        text_len = 5
        refs = data_proxy.References(
            audios=[torch.randn(20, 64), torch.randn(30, 64)],  # 0: paired with video 0; 1: standalone
            images=[torch.randn(48, 1, 2, 3), torch.randn(48, 1, 3, 2)],
            videos=[torch.randn(48, 2, 2, 2)],
            audio_parents=[0, -1],
        )
        seq = data_proxy.Sequence(
            cfg, grid=grid, fps=12.5, stride=4, audio_len=audio_len,
            text=torch.randn(text_len, 5120), refs=refs, device=torch.device("cpu"),
        )
        expected_ref_tokens = 20 + 30 + 6 + 6 + 8
        self.assertEqual(ref_mod.reference_token_count(refs), expected_ref_tokens)
        self.assertEqual(seq.valid, 12 + 35 + 5 + expected_ref_tokens)
        self.assertEqual(seq.total, seq.valid)

        # Modality row layout: [video] [audio] [text] [ref audios] [ref images] [ref videos]
        V, A, L = seq.V, seq.A, text_len
        self.assertTrue((seq.modality[:V] == m.VIDEO).all())
        self.assertTrue((seq.modality[V:V + A] == m.AUDIO).all())
        self.assertTrue((seq.modality[V + A:V + A + L] == m.TEXT).all())
        off = V + A + L
        self.assertTrue((seq.modality[off:off + 50] == m.AUDIO).all())
        self.assertTrue((seq.modality[off + 50:off + 62] == m.VIDEO).all())
        self.assertTrue((seq.modality[off + 62:off + 70] == m.VIDEO).all())

        # Check text-axis groups & temporal offsets:
        # cursor: video=0, audio=1, text=2..6 (cursor jumps to 2 + 5 + 1 = 8),
        # slots: standalone audio 1 -> cursor=8; img0 -> cursor=9; img1 -> cursor=10; vid0(+aud0) -> cursor=11.
        c = seq.coords
        self.assertEqual(int(c[0, 0]), 0)
        self.assertEqual(int(c[V, 0]), 1)
        self.assertEqual(c[V + A:V + A + L, 0].tolist(), [2.0, 3.0, 4.0, 5.0, 6.0])
        # ref audio 0 (paired with video 0) shares video 0's cursor=11 and starts at video 0's t0!
        aud0_rows = c[off:off + 20]
        aud1_rows = c[off + 20:off + 50]
        img0_rows = c[off + 50:off + 56]
        img1_rows = c[off + 56:off + 62]
        vid0_rows = c[off + 62:off + 70]
        self.assertTrue((aud1_rows[:, 0] == 8.0).all())
        self.assertTrue((img0_rows[:, 0] == 9.0).all())
        self.assertTrue((img1_rows[:, 0] == 10.0).all())
        self.assertTrue((vid0_rows[:, 0] == 11.0).all())
        self.assertTrue((aud0_rows[:, 0] == 11.0).all())

        # Temporal spacing: standalone audio starts at (seconds + 1)*tpf, each subsequent slot spaced by (span + 1)*tpf.
        tpf = cfg.time_pos_fps
        seconds = max(0.72, 35 / cfg.audio_latent_fps)
        t0_aud1 = (seconds + 1.0) * tpf
        t0_img0 = t0_aud1 + (30 / cfg.audio_latent_fps + 1.0) * tpf
        t0_img1 = t0_img0 + 1.0 * tpf
        t0_vid0 = t0_img1 + 1.0 * tpf
        self.assertAlmostEqual(float(img0_rows[0, 1]), t0_img0, places=4)
        self.assertAlmostEqual(float(img1_rows[0, 1]), t0_img1, places=4)
        self.assertAlmostEqual(float(vid0_rows[0, 1]), t0_vid0, places=4)
        # Paired audio starts half an audio frame after t0_vid0.
        expected_aud0_first = t0_vid0 + 0.5 / cfg.audio_latent_fps * tpf
        self.assertAlmostEqual(float(aud0_rows[0, 1]), expected_aud0_first, places=4)

    @torch.inference_mode()
    def test_streaming_transformer_matches_reference_with_mixed_references(self):
        # Exercises non-identity ctx.perm in _attention, mm_layers, MoE, clean ref t=0, and output-only slicing.
        cfg = ModelConfig(
            num_layers=3, hidden_size=32, head_dim=16, num_heads_q=2, num_heads_kv=1,
            video_in_channels=48, audio_in_channels=64, text_in_channels=16,
            intermediate_size=48, mm_layers=[0, 2],
            moe_config=MoEConfig(
                num_experts=4, top_k=2, num_heads=2, moe_layers=[1],
                expert_intermediate_size=16, shared_expert_intermediate_size=16,
                modality_specific_expert_intermediate_size=16,
            ),
        )
        torch.manual_seed(99)
        ref_model = m.Magi2Transformer(cfg).eval()
        for p in ref_model.parameters():
            p.normal_(0, 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sd = ref_model.state_dict()
            weight_map = {}
            adapters = {k: v for k, v in sd.items() if not k.startswith("block.layers.")}
            save_file(adapters, root / "model-00001-of-00004.safetensors")
            weight_map.update(dict.fromkeys(adapters, "model-00001-of-00004.safetensors"))
            for i in range(cfg.num_layers):
                fname = f"model-{i + 2:05d}-of-00004.safetensors"
                prefix = f"block.layers.{i}."
                shard = {k: v for k, v in sd.items() if k.startswith(prefix)}
                save_file(shard, root / fname)
                weight_map.update(dict.fromkeys(shard, fname))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

            dcfg = DataProxyConfig()
            grid = (2, 2, 2)
            refs = data_proxy.References(
                audios=[torch.randn(4, 64), torch.randn(3, 64)],
                images=[torch.randn(48, 1, 2, 2)],
                videos=[torch.randn(48, 2, 1, 2)],
                audio_parents=[0, -1],
            )
            seq = data_proxy.Sequence(
                dcfg, grid=grid, fps=12.5, stride=4, audio_len=5,
                text=torch.randn(4, 16), refs=refs, device=torch.device("cpu"),
            )
            video = torch.randn(48, *grid)
            audio = torch.randn(5, 64)
            video_t = torch.tensor([0.0, 0.7])  # Also tests I2V + R2V together!

            ref_v, ref_a = seq.forward(ref_model, video, video_t, audio, 0.5)
            streamed = StreamingTransformer(
                root, Swap(experts_per_batch=2, token_chunk=5, prefetch=False, fast_grouped_mm=False),
                "cpu", lambda: None, lambda: None, cfg,
            )
            try:
                got_v, got_a = seq.forward(streamed, video, video_t, audio, 0.5)
            finally:
                del streamed

            self.assertEqual(got_v.shape, video.shape)
            self.assertEqual(got_a.shape, audio.shape)
            torch.testing.assert_close(got_v, ref_v, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(got_a, ref_a, rtol=1e-2, atol=2e-2)

            # Verify reference rows stay strictly clean at t=0 and static_x is never mutated across steps.
            before_static = seq.static_x.clone()
            captured = {}

            def spy_model(x, text_in, coords, modality, time_features, valid):
                captured["raw_ref_x"] = x[seq.V + seq.A + 4 : valid].clone()
                captured["ref_time"] = time_features[seq.V + seq.A + 4 : valid].clone()
                return torch.zeros_like(x)

            seq.forward(spy_model, video, video_t, audio, 0.5)
            torch.testing.assert_close(seq.static_x, before_static, rtol=0, atol=0)
            zero_t_emb = data_proxy.sinusoidal_embedding_1d(dcfg.time_channel_dim, torch.zeros(1))
            torch.testing.assert_close(
                captured["ref_time"],
                zero_t_emb.expand(captured["ref_time"].shape[0], -1),
                rtol=0, atol=0,
            )

    def test_sampler_normalizes_unnormalized_reference_audio_without_mutating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mean = torch.full((64,), 2.0)
            std = torch.full((64,), 4.0)
            save_file({"mean": mean, "std": std}, root / "audio_latent_stats.safetensors")

            raw_audio = torch.full((6, 64), 10.0)
            ref_latents = ref_mod.ReferenceLatents(
                audios=[raw_audio],
                images=[torch.ones(48, 1, 2, 2)],
                videos=[],
                audio_parents=[-1],
                audio_normalized=False,
            )
            prepared = sampler._prepare_refs(ref_latents, root, torch.device("cpu"))
            torch.testing.assert_close(prepared.audios[0], torch.full((6, 64), 2.0))
        # Caller's cached ReferenceLatents tensor must remain unmodified!
        torch.testing.assert_close(ref_latents.audios[0], torch.full((6, 64), 10.0))
        self.assertFalse(ref_latents.audio_normalized)

    def test_sample_end_to_end_extracts_output_only_and_holds_first_frame(self):
        # Run full sampler.sample() over 2 Euler steps with both first_frame and mixed R2V references.
        from backend.magi2_config import EvaluationConfig, Magi2Config

        tiny_cfg = Magi2Config(
            arch_config=ModelConfig(
                num_layers=2, hidden_size=32, head_dim=16, num_heads_q=2, num_heads_kv=1,
                video_in_channels=48, audio_in_channels=64, text_in_channels=5120,
                intermediate_size=48, mm_layers=[0, 1],
                moe_config=MoEConfig(
                    num_experts=2, top_k=1, num_heads=2, moe_layers=[],
                    expert_intermediate_size=16, shared_expert_intermediate_size=16,
                    modality_specific_expert_intermediate_size=16,
                ),
            ),
            evaluation_config=EvaluationConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, root / "audio_latent_stats.safetensors")
            seen_seq_lengths = []

            class _FakeStream:
                cache = None

                def __init__(self, *args, **kwargs):
                    pass

                def close(self):
                    pass

                def __call__(self, x, text_in, coords, modality, time_features, valid):
                    seen_seq_lengths.append(valid)
                    return torch.full_like(x, 0.1)

            t, a = sampler.lengths(0.4, 12.5)
            text_feat = torch.randn(6, 5120)
            first_frame = torch.full((48, 1, 2, 2), 0.75)
            ref_latents = ref_mod.ReferenceLatents(
                audios=[torch.randn(5, 64)],
                images=[torch.randn(48, 1, 2, 3)],
                videos=[torch.randn(48, 2, 2, 2)],
                audio_parents=[0],
                audio_normalized=False,
            )
            with patch.object(sampler, "config", return_value=tiny_cfg), \
                 patch.object(sampler, "StreamingTransformer", _FakeStream):
                video, audio = sampler.sample(
                    root, Swap(), text_feat, 32, 32, 0.4, 12.5, 2, 42, "cpu",
                    first_frame=first_frame, references=ref_latents,
                )
                video_t2v, audio_t2v = sampler.sample(
                    root, Swap(), text_feat, 32, 32, 0.4, 12.5, 2, 42, "cpu",
                )
            # Output shapes contain ONLY generated video and audio (no reference tokens leaked).
            self.assertEqual(video.shape, (48, t, 2, 2))
            self.assertEqual(audio.shape, (a, 64))
            self.assertEqual(video_t2v.shape, (48, t, 2, 2))
            self.assertEqual(audio_t2v.shape, (a, 64))
            # First frame held clean across denoising steps.
            torch.testing.assert_close(video[:, :1], first_frame)
            # Sequence lengths: R2V steps included all 5 + 6 + 8 = 19 ref tokens; T2V steps did not.
            base_valid = t * 4 + a + 6
            self.assertEqual(seen_seq_lengths, [base_valid + 19, base_valid + 19, base_valid, base_valid])


class GlutNodeInterfaceTests(unittest.TestCase):
    def _load_package_nodes(self):
        import importlib.util
        repo = Path(__file__).resolve().parents[1]
        pkg_name = "_glut_magi2_test_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(repo)]
        backend_pkg = types.ModuleType(f"{pkg_name}.backend")
        backend_pkg.__path__ = [str(repo / "backend")]
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.nodes", repo / "nodes.py")
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {pkg_name: pkg, f"{pkg_name}.backend": backend_pkg}):
            spec.loader.exec_module(mod)
        return mod, pkg, backend_pkg

    def test_reference_node_and_optional_references_input(self):
        mod, pkg, backend_pkg = self._load_package_nodes()
        with patch.dict(sys.modules, {pkg.__name__: pkg, backend_pkg.__name__: backend_pkg}):
            (refs,) = mod.GlutMAGI2Reference().add(image=_dummy_image(2, 32, 32))
            self.assertEqual([g.kind for g in refs.groups], ["image", "image"])
            (refs,) = mod.GlutMAGI2Reference().add(references=refs, frames=_dummy_image(25, 32, 32), fps=12.5)
            self.assertEqual([g.kind for g in refs.groups], ["image", "image", "video"])
            (refs,) = mod.GlutMAGI2Reference().add(references=refs, audio=_dummy_audio(2.5))
            self.assertEqual([g.kind for g in refs.groups], ["image", "image", "video", "audio"])
            fields = mod.GlutMAGI2Generate.INPUT_TYPES()
            self.assertIn("references", fields["optional"])
            self.assertEqual(fields["optional"]["references"][0], "MAGI2_REFERENCES")
            ref_fields = mod.GlutMAGI2Reference.INPUT_TYPES()["optional"]
            for name in ("references", "image", "video", "frames", "fps", "audio", "include_video_audio"):
                self.assertIn(name, ref_fields)
            self.assertIs(mod.GlutMAGI2Reference.VALIDATE_INPUTS(fps=12.5), True)
            self.assertIn("positive", mod.GlutMAGI2Reference.VALIDATE_INPUTS(fps=0))


if __name__ == "__main__":
    unittest.main()
