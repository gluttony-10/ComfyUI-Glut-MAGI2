# ComfyUI-Glut-MAGI2

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)
[![English](https://img.shields.io/badge/Language-English-2563EB)](./README.md)
[![简体中文](https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-EF4444)](./README_CN.md)
[![License](https://img.shields.io/badge/License-MAGI%20Community-green)](LICENSE)

ComfyUI plugin for the Sand AI MAGI-2 audio-video model, using the INT4 ConvRot quantized weights from [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) ([weights](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)). A single **Glut MAGI-2 Generate** node generates video and stereo audio together from a text prompt or a first frame on a single GPU. Packed INT4 expert weights are streamed layer by layer from local disk or shared storage, so the model never has to fit in VRAM. Streaming batches, token chunks, VRAM cache and decode tiling are chosen automatically from the GPU and host memory configuration.

## ✨ Features

- One node (`GlutMAGI2Generate`) covers prompt encoding, sampling, decoding and optional first-frame encoding.
- Local PyTorch inference with streamed MoE experts; no external API or serving process.
- Automatic memory planning for 8 GiB to 40+ GiB GPUs, including high-resolution token reservations and OOM-safe tiled decoding.
- Selectable attention backends: `Default` (SDPA), `FlashAttention-2`, `SageAttention`, `Sol Sparse`, `Spark Sparse`.
- Optional R2V reference conditioning (images, videos, audio) with the Glut MAGI-2 Reference node.
- Optional DMD2 LoRA support.

## 📝 Node Reference

The plugin exposes two nodes: `GlutMAGI2Generate` / **Glut MAGI-2 Generate** and the optional `GlutMAGI2Reference` / **Glut MAGI-2 Reference**.

| Node | Inputs | Outputs |
| --- | --- | --- |
| `GlutMAGI2Generate` / Glut MAGI-2 Generate | `model`, `lora`, `prompt`, `width`, `height`, `seconds`, `fps`, `steps`, `attention_backend`, `spark_keep_percent`, `video_decoder`, `audio_decoder`; optional `vae`, `seed`, `image`, `references` | `images` (`IMAGE`), `audio` (`AUDIO`), `fps` (`FLOAT`) |
| `GlutMAGI2Reference` / Glut MAGI-2 Reference | optional `references`, `image`, `video`, `frames`, `fps`, `audio`, `include_video_audio` | `references` (`MAGI2_REFERENCES`) |

- `model` — transformer folder under `models/magi2` (default `MAGI-2-INT4-ConvRot`).
- `lora` — optional LoRA filename under `models/magi2/lora` or `models/loras`; `None` (default) disables LoRA.
- `prompt` — text description of action, camera and sound.
- `width` / `height` — multiples of 16 from 64 to 2048.
- `seconds` / `fps` / `steps` — clip length (0.1–30 s), frame rate (12.5 or 25 fps), Euler steps (1–100, 16 default).
- `attention_backend` / `spark_keep_percent` — sparse/optimized attention selection (see below).
- `video_decoder` / `audio_decoder` — `turbo_vae` and `ear_vae.pyt`; optional `vae` (`Wan2.2_VAE.pth`) enables first-frame encoding with `image`.
- Optional `references` — R2V reference bundle from `Glut MAGI-2 Reference` (images/videos/audio, slot order `ref_1`, `ref_2`, ...).
- Outputs connect directly to ComfyUI **Create Video** and **Save Video**.

### R2V reference node

Connect reference material to `GlutMAGI2Reference` and pass its `references` output to `GlutMAGI2Generate.references`. One node adds one slot (or one image batch = multiple image slots); chain the `references` input for more slots.

- `image` — a reference image or image batch (each image becomes an independent slot).
- `video` — a ComfyUI `VIDEO` input (2–30 s); `frames` + `fps` — an image sequence instead of `VIDEO`.
- `audio` — standalone reference audio, or the audio track paired with the reference video; `include_video_audio` uses the VIDEO input's embedded audio.
- Visual references condition Qwen3.5-27B through `qwen35-vision/` (bundled Qwen3.5 vision tower when transformers 5.17+ is unavailable) and the diffusion sampler through Wan2.2 VAE reference latents; audio references use the EAR VAE encoder.
- Use prompt slot labels like `ref_1`, `ref_2` (aliases `@Image1`, `@Video1`, `@Audio1`, `@Ref1` are also accepted).

Model names are discovered on demand through `GET /extensions/ComfyUI-Glut-MAGI2/models`; `INPUT_TYPES` and validation never scan model directories.

## 📦 Model Download & Installation

Model paths are resolved through ComfyUI's `folder_paths`: `ComfyUI/models/magi2/` (or a directory registered as the `magi2` extra model path), plus ComfyUI's standard `text_encoders` / `clip` and `loras` paths.

```text
ComfyUI/models/magi2/
    MAGI-2-INT4-ConvRot/          # 41 shards + model.safetensors.index.json + audio_latent_stats.safetensors
    Qwen3.5-27B-Q4_K_M.gguf       # or text_encoder/ (BF16 safetensors folder); other GGUF quants also work
    qwen35-tokenizer/             # config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja
    turbo_vae/                    # config.json + model.safetensors (Turbo-VAED)
    ear_vae.pyt                   # EAR VAE 44 kHz decoder (renamed from ear_vae_44k.pyt)
    Wan2.2_VAE.pth                # first-frame encoder (i2v) and reference-image/video encoder
    qwen35-vision/                # Qwen3.5-27B vision weights + processor configs (visual R2V references)
```

Only one transformer checkpoint is required. INT4 ConvRot is the default; NVFP4, W4A8 ConvRot and INT8 ConvRot checkpoints are also supported. The shared text encoder and decoders add about 20.6 GB with the q4_k_m GGUF text encoder (INT4 ConvRot setup ≈ 265.4 GB) or ≈ 56.6 GB with BF16 Qwen3.5-27B.

Pinned preparation commands (`hf download`, run under `ComfyUI/models/magi2`; commit hashes keep re-downloads reproducible):

```bash
cd ComfyUI/models/magi2
# MAGI-2 INT4 ConvRot transformer (244.85 GB, 41 shards + index + audio stats)
hf download mesmertech/MAGI-2-INT4-ConvRot --revision 8896fed3ef8ee20b12bc317a4283e4247e6931da --local-dir MAGI-2-INT4-ConvRot
# Qwen3.5-27B prompt encoder (q4_k_m GGUF, 16.74 GB) — or download Qwen/Qwen3.5-27B into text_encoder/
hf download unsloth/Qwen3.5-27B-GGUF Qwen3.5-27B-Q4_K_M.gguf --revision 3221f178a6b842d04f1fb42f1c413534adcc0a6a --local-dir .
# Qwen3.5-27B tokenizer (required offline; the plugin never downloads tokenizer files at runtime)
hf download Qwen/Qwen3.5-27B config.json tokenizer.json tokenizer_config.json chat_template.jinja --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir qwen35-tokenizer
# Turbo-VAED video decoder (0.43 GB)
hf download sand-ai/MAGI-2-TurboVAED --revision e71461270f40d2d3f0105961213ba959e06d668b --local-dir turbo_vae
# EAR VAE audio decoder (0.59 GB), renamed to ear_vae.pyt
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --revision 5950873f1bca6d105fb873af8b68f43b05380093 --local-dir _ear_vae
mv _ear_vae/pretrained_weight/ear_vae_44k.pyt ear_vae.pyt && rm -rf _ear_vae
# Wan2.2 VAE for first-frame (i2v) encoding only (2.82 GB)
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir .
```

The offline helper `download.py` can also install a full layout, e.g. `python download.py --format int4 --i2v --text-encoder q4_k_m --dry-run` (add `--r2v-only` to an existing installation to fetch the Wan VAE and `qwen35-vision/`). The plugin never downloads models or tokenizer files at runtime: missing files raise a readable error.

### Text encoder formats

`GlutMAGI2Generate` automatically discovers a complete `text_encoder` directory (BF16 safetensors), a single-file Qwen3.5-27B GGUF (`Qwen3.5-27B-Q4_K_M.gguf` etc.) or a directory with a safetensors index. Discovery searches `models/magi2` and ComfyUI's `text_encoders` paths, prefers a complete `text_encoder` folder, then the first complete checkpoint by name. The tokenizer must sit next to the encoder or under `models/magi2/qwen35-tokenizer/` (four files above). MAGI-2 requires layer 61's 5,120 channels; smaller Qwen models are incompatible.

## 🚀 Usage

### Example Workflows

- `examples/t2v.json` — text-to-video UI workflow (starter: 640×352, 12.5 fps, 5 s, 16 steps).
- `examples/i2v.json` — image-to-video UI workflow using the same single node with `image` connected to Load Image.
- `examples/t2v_api.json`, `examples/i2v_api.json` — API-format equivalents for `/prompt`.
- `examples/media/aviator-workflow.json`, `aviator-api.json`, `fox-workflow.json`, `fox-api.json` — high-memory render examples (NVFP4/W4A8, 896×512).

Before running the i2v example, copy `examples/media/aviator.png` to `ComfyUI/input/` or upload it in the Load Image node. The prompt text and `filename_prefix` (`video/MAGI-2/...`) can be changed freely. Model combo values must match folders under `models/magi2/`.

## Memory strategy

MAGI-2 is a 482B MoE model; the INT4 ConvRot checkpoint is ~245 GB across 41 shards. The node streams experts layer by layer and derives its streaming settings from detected GPU VRAM and host RAM:

| GPU VRAM | experts_per_batch | token_chunk | decode tile | VRAM cache |
| --- | ---: | ---: | ---: | ---: |
| ≥ 40 GiB | 128 | 4096 | 0 (full frame) | int(VRAM) − 8 GiB |
| 20–40 GiB | 64 | 2048 | 512 (≥24 GiB) / 256 | int(VRAM) − 8 GiB when ≥ 32 GiB |
| 12–20 GiB | 32 | 1024 | 256 | off |
| 8–12 GiB | 16 | 512 | 128 | off |
| < 8 GiB | 8 | 512 | 128 | off |

`prefetch` is enabled when host RAM is ≥ 16 GiB; `ram_cache_gb` stays 0 so host memory is left to the OS page cache. The chosen values are logged at startup.

**High-resolution / long-sequence reservation:** before sampling, the VRAM cache budget reserves space proportional to the token count (about 135 KiB × tokens + 1 GiB, with an 8 GiB floor for the default 640×352 / 5 s preset). A live guard re-checks free VRAM before every cache insertion and stops growth if the reserve would be crossed. The fused attention temporary is capped at 256 MiB FP32, and the sampling cache is released before video/audio decoding. The decoder retries automatically with smaller tiles on GPU OOM.

A reference preset for a single 84 GB RTX 6000D with 200 GiB host memory is recorded in `preset.json`. Keep the model on fast local NVMe or well-cached shared storage — a full denoising step can read nearly all 245 GB and 16 cold passes can transfer ~3.9 TB.

### Attention backends

| `attention_backend` | Implementation |
| --- | --- |
| `Default` | PyTorch SDPA Flash/efficient attention with per-head learned sink correction. |
| `FlashAttention-2` | `flash_attn` FlashAttention-2 with GQA (64 Q heads / 8 KV heads) and LSE-based learned sink correction. |
| `SageAttention` | `sageattention` INT8 QK / FP8 PV quantized attention (`return_lse=True`, `smooth_k=True`) with sink correction. |
| `Sol Sparse` | Triton sparse attention inspired by NVIDIA Sol-Attn: block=64 summary routing, exact local/routed blocks, block-mean approximation elsewhere. |
| `Spark Sparse` | Triton block-sparse top-k attention: keeps blocks above a Gaussian threshold of pooled Q/K similarity, controlled by `spark_keep_percent` (default 50). |

Optional packages are used when present (`flash_attn`, `sageattention`); missing packages or unsupported shapes fall back to `Default` with a warning. Legacy workflows using `Flash H8` / `Spark` remain compatible and map to `FlashAttention-2` / `Spark Sparse`.

## LoRA

`lora` is an optional LoRA filename (`.safetensors`, `.pt`, `.pth`, `.bin`, `.ckpt`). `None` (default) disables LoRA; legacy workflows using `none` or an empty value are also treated as disabled. On RunningHub the field uses the platform resource popup (`rh_resource_model_picker`); on a standard ComfyUI install it is a dropdown populated from `models/magi2/lora/` and `models/loras/`. At execution time the filename is resolved directly under those roots without enumerating directories.

MAGI-2 DMD2 LoRAs are merged at projection load time. Keys such as `block.layers.<i>.attention.linear_qkv.lora_A/B` (rank and alpha from safetensors metadata; per-modality leading axis for layers 0/1/38/39) are supported for `attention.linear_qkv`, `attention.linear_proj`, `mlp.gate_up_proj`/`mlp.down_proj` and `mlp.shared_gate_up_proj`/`mlp.shared_down_proj`. ConvRot checkpoints rotate the lower-rank `A` factor into the stored weight basis (`B @ (A @ H)`); routed expert banks and mHC projections are not targeted.

## 🛠️ Installation

Install into ComfyUI's `custom_nodes` directory and install the non-torch requirements with ComfyUI's Python environment:

```bash
git clone https://github.com/gluttony-10/ComfyUI-Glut-MAGI2 custom_nodes/ComfyUI-Glut-MAGI2
python -m pip install -r custom_nodes/ComfyUI-Glut-MAGI2/requirements.txt
```

Restart ComfyUI after installation.

The non-torch dependencies are listed in `requirements.txt` and `pyproject.toml`: `safetensors>=0.5`, `pydantic>=2.8`, `einops>=0.8`, `numpy>=1.26`, `Pillow>=10`, `transformers>=4.46`, `Jinja2>=3.1`, `psutil>=5.9`, `huggingface_hub>=0.20`, `gguf>=0.17.0`. Use the CUDA PyTorch environment of ComfyUI (PyTorch 2.8+, BF16-capable NVIDIA GPU, compute capability ≥ 8.0). Transformers 5.17+ is used natively when present; on Transformers 4.x the plugin uses its bundled `backend/qwen3_5.py`. `huggingface_hub` is used only by the offline `download.py` helper; `gguf` is required only for GGUF text encoders.

## 📄 License

- **MAGI-2 model weights, inference code and derivatives** are released under the **MAGI Model Community License Agreement v1.0** (Release Date 2026-12-29, see [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)). It is **non-commercial**: commercial use — including hosted services, commercial deployment/operation, or use by a for-profit organization — requires a separate written license from Sand AI (opensource@sand.ai).
- **Auxiliary models** have their own terms: Qwen3.5-27B (Apache-2.0), Wan2.2 VAE (Apache-2.0), EAR VAE (Apache-2.0), Turbo-VAED and the MAGI-2 quantized checkpoints (MAGI Model Community License).
- The plugin executes locally only; it makes no network calls at runtime.

## 🔗 Links

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)

- Upstream plugin: https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper
- Sand AI MAGI-2: https://github.com/SandAI-org/MAGI-2 (inference code commit https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe ; license https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE)
- MAGI-2 model card: https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c
- MAGI-2-INT4-ConvRot weights: https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da
- Qwen3.5-27B: https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9
- Qwen3.5-27B GGUF (unsloth): https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a
- MAGI-2-TurboVAED: https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b
- EAR VAE: https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093
- Wan2.2-TI2V-5B: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e

## Changes vs upstream

- Single-node redesign: the separate Block Swap / Load Model / Text Encode / Encode First Frame / Sampler / Decode nodes are folded into `GlutMAGI2Generate`, with memory settings derived automatically.
- Hardening: static model selector choices, lazy `VALIDATE_INPUTS`, bounded model discovery, local-only tokenizer resolution, bundled `backend/qwen3_5.py` for Transformers 4.x, and the `/extensions/ComfyUI-Glut-MAGI2/models` route.
- Streaming optimizations: Triton fused kernels for mHC/SwiGLU and attention Q/K norm+RoPE, grouped expert scatter, pread/upload with page-cache hints, pinned staging slots and cross-head prefetch, persistent shard/layer cache, faster Qwen GGUF streaming.
- High-resolution memory adaptation: token-proportional activation reserve, live VRAM guard in `HostCache`, bounded attention temporaries, sampling cache release before decode.

## 🙏 Acknowledgements

Thanks to the open-source projects that made this plugin possible:

- **Sand AI MAGI-2** — [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), MAGI Model Community License Agreement v1.0.
- **ComfyUI-MAGI2Wrapper (mesmerlord)** — [https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper).
- **Kijai's ComfyUI-WanVideoWrapper** — [https://github.com/kijai/ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) (Apache-2.0).
- **Comfy-Org/comfy-kitchen** — [https://github.com/Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Apache-2.0).
- **Qwen3.5-27B** — [https://huggingface.co/Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) (Apache-2.0) and **Hugging Face Transformers** — [https://github.com/huggingface/transformers](https://github.com/huggingface/transformers) (Apache-2.0).
- **MAGI-2-TurboVAED** — [https://huggingface.co/sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED).
- **EAR VAE** — [https://huggingface.co/earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) (Apache-2.0).
- **Wan2.2-TI2V-5B** — [https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (Apache-2.0).
- And the **ComfyUI**, **PyTorch** and **Triton** communities, plus all upstream projects listed in [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

MAGI-2 and its covered materials are for **non-commercial use** under the MAGI Model Community License Agreement v1.0; commercial use requires separate written authorization from Sand AI. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
