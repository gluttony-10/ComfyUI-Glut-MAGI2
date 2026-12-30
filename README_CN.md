# ComfyUI-Glut-MAGI2

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)
[![English](https://img.shields.io/badge/Language-English-2563EB)](./README.md)
[![简体中文](https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-EF4444)](./README_CN.md)
[![License](https://img.shields.io/badge/License-MAGI%20Community-green)](LICENSE)

ComfyUI 插件：在单张 GPU 上运行 Sand AI MAGI-2 音视频模型，使用 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) 的 [INT4 ConvRot 量化权重](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)。单个 **Glut MAGI-2 Generate** 节点即可根据文本提示词或首帧图片同时生成视频与立体声音频。打包的 INT4 专家权重按层从本地磁盘或共享存储流式读取，无需整模载入显存；流式批次、token 分块、显存缓存与解码分块会根据 GPU 与主机内存配置自动选择。

## ✨ 功能特点

- 单节点 `GlutMAGI2Generate` 覆盖提示词编码、采样、解码与可选首帧编码。
- 本地 PyTorch 流式推理，不调用外部 API 或独立服务。
- 针对 8 GiB 至 40+ GiB 显存自动规划内存，包括高分辨率 token 预留与 OOM 自动降 tile 解码。
- 可选注意力后端：`Default`（SDPA）、`FlashAttention-2`、`SageAttention`、`Sol Sparse`、`Spark Sparse`。
- 可选 R2V 参考条件（图片、视频、音频），通过 Glut MAGI-2 Reference 节点接入。
- 可选 DMD2 LoRA 支持。

## 📝 节点参考

插件暴露两个节点：`GlutMAGI2Generate` / **Glut MAGI-2 Generate** 与可选的 `GlutMAGI2Reference` / **Glut MAGI-2 Reference**。

| 节点 | 输入 | 输出 |
| --- | --- | --- |
| `GlutMAGI2Generate` / Glut MAGI-2 Generate | `model`、`lora`、`prompt`、`width`、`height`、`seconds`、`fps`、`steps`、`attention_backend`、`spark_keep_percent`、`video_decoder`、`audio_decoder`；可选 `vae`、`seed`、`image`、`references` | `images`（`IMAGE`）、`audio`（`AUDIO`）、`fps`（`FLOAT`） |
| `GlutMAGI2Reference` / Glut MAGI-2 Reference | 可选 `references`、`image`、`video`、`frames`、`fps`、`audio`、`include_video_audio` | `references`（`MAGI2_REFERENCES`） |

- `model` —— `models/magi2` 下的 transformer 目录（默认 `MAGI-2-INT4-ConvRot`）。
- `lora` —— 可选的 LoRA 文件名，解析于 `models/magi2/lora` 或 `models/loras`；默认 `None` 表示不启用。
- `prompt` —— 动作、镜头与声音的自然语言描述。
- `width` / `height` —— 16 的倍数，范围 64–2048。
- `seconds` / `fps` / `steps` —— 时长（0.1–30 秒）、帧率（12.5 或 25 fps）、Euler 步数（1–100，默认 16）。
- `attention_backend` / `spark_keep_percent` —— 注意力后端选择（见下文）。
- `video_decoder` / `audio_decoder` —— `turbo_vae` 与 `ear_vae.pyt`；可选 `vae`（`Wan2.2_VAE.pth`）配合 `image` 启用首帧编码。
- 可选 `references` —— 来自 `Glut MAGI-2 Reference` 的 R2V 参考包（图片/视频/音频，槽位顺序 `ref_1`、`ref_2`…）。
- 三个输出可直接接入 ComfyUI 内置 **Create Video** / **Save Video**。

### R2V 参考节点

把参考素材接到 `GlutMAGI2Reference`，再把其 `references` 输出接到 `GlutMAGI2Generate.references`。一个节点添加一个槽位（图片 batch 会按张展开为多个槽位）；需要多个槽位时串联 `references` 输入。

- `image` —— 参考图或图片 batch（每张图成为独立槽位）。
- `video` —— ComfyUI `VIDEO` 输入（2–30 秒）；也可用 `frames` + `fps` 代替 `VIDEO`。
- `audio` —— 独立参考音频，或与参考视频配对的音轨；`include_video_audio` 使用 `VIDEO` 输入的内嵌音频。
- 视觉参考通过 `qwen35-vision/` 条件化 Qwen3.5-27B（Transformers 4.x 下使用内置 Qwen3.5 vision 实现），并通过 Wan2.2 VAE 编码为扩散参考 latent；音频参考使用 EAR VAE 编码器。
- 提示词中使用 `ref_1`、`ref_2` 槽位标签（也兼容 `@Image1`、`@Video1`、`@Audio1`、`@Ref1` 别名）。

模型名单经 `GET /extensions/ComfyUI-Glut-MAGI2/models` 按需下发；`INPUT_TYPES` 与校验阶段不扫描模型目录。

## 📦 模型下载与安装

模型路径通过 ComfyUI 的 `folder_paths` 解析：`ComfyUI/models/magi2/`（或在 `extra_model_paths.yaml` 中注册为 `magi2` 的目录），以及 ComfyUI 标准的 `text_encoders` / `clip` 与 `loras` 路径。

```text
ComfyUI/models/magi2/
    MAGI-2-INT4-ConvRot/          # 41 个分片 + model.safetensors.index.json + audio_latent_stats.safetensors
    Qwen3.5-27B-Q4_K_M.gguf       # 或 text_encoder/（BF16 safetensors 目录）；其他 GGUF 量化也可
    qwen35-tokenizer/             # config.json、tokenizer.json、tokenizer_config.json、chat_template.jinja
    turbo_vae/                    # config.json + model.safetensors（Turbo-VAED）
    ear_vae.pyt                   # EAR VAE 44 kHz 解码器（由 ear_vae_44k.pyt 改名）
    Wan2.2_VAE.pth                # 首帧编码（i2v）及参考图/视频编码
    qwen35-vision/                # Qwen3.5-27B 视觉权重 + processor 配置（视觉 R2V 参考）
```

只需一种 transformer checkpoint，默认 INT4 ConvRot；同时支持 NVFP4、W4A8 ConvRot 与 INT8 ConvRot。共享文本编码器与解码器：使用 q4_k_m GGUF 文本编码器时约 20.6 GB（INT4 ConvRot 全套约 265.4 GB）；使用 BF16 Qwen3.5-27B 时约 56.6 GB。

固定 revision 的准备命令（在 `ComfyUI/models/magi2` 下执行 `hf download`；commit hash 保证可复现）：

```bash
cd ComfyUI/models/magi2
# MAGI-2 INT4 ConvRot 主体（244.85 GB，41 分片 + index + audio stats）
hf download mesmertech/MAGI-2-INT4-ConvRot --revision 8896fed3ef8ee20b12bc317a4283e4247e6931da --local-dir MAGI-2-INT4-ConvRot
# Qwen3.5-27B 文本编码器（q4_k_m GGUF，16.74 GB）；若用 BF16 可下载 Qwen/Qwen3.5-27B 到 text_encoder/
hf download unsloth/Qwen3.5-27B-GGUF Qwen3.5-27B-Q4_K_M.gguf --revision 3221f178a6b842d04f1fb42f1c413534adcc0a6a --local-dir .
# Qwen3.5-27B tokenizer（必须离线预置，插件运行时不联网下载）
hf download Qwen/Qwen3.5-27B config.json tokenizer.json tokenizer_config.json chat_template.jinja --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir qwen35-tokenizer
# Turbo-VAED 视频解码器（0.43 GB）
hf download sand-ai/MAGI-2-TurboVAED --revision e71461270f40d2d3f0105961213ba959e06d668b --local-dir turbo_vae
# EAR VAE 音频解码器（0.59 GB），改名为 ear_vae.pyt
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --revision 5950873f1bca6d105fb873af8b68f43b05380093 --local-dir _ear_vae
mv _ear_vae/pretrained_weight/ear_vae_44k.pyt ear_vae.pyt && rm -rf _ear_vae
# Wan2.2 VAE（仅 i2v 首帧编码，2.82 GB）
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir .
```

离线脚本 `download.py` 也可安装整套布局，例如 `python download.py --format int4 --i2v --text-encoder q4_k_m --dry-run`（已有安装可加 `--r2v-only` 补 Wan VAE 与 `qwen35-vision/`）。插件运行时不下载模型或 tokenizer：缺少文件会抛出可读错误。

### 文本编码器格式

`GlutMAGI2Generate` 会自动发现完整的 `text_encoder` 目录（BF16 safetensors）、单文件 Qwen3.5-27B GGUF（`Qwen3.5-27B-Q4_K_M.gguf` 等）或带 safetensors index 的目录。发现逻辑搜索 `models/magi2` 与 ComfyUI 的 `text_encoders` 路径，优先完整 `text_encoder` 目录，其次按名称排序的第一个完整 checkpoint。tokenizer 需放在编码器旁或 `models/magi2/qwen35-tokenizer/`。MAGI-2 需要第 61 层的 5,120 通道特征，更小的 Qwen 模型不兼容。

## 🚀 使用方法

### 示例工作流

- `examples/t2v.json` —— 文生视频 UI 工作流（起步配置：640×352、12.5 fps、5 s、16 步）。
- `examples/i2v.json` —— 图生视频 UI 工作流，同一节点把 `image` 输入接到 Load Image。
- `examples/t2v_api.json`、`examples/i2v_api.json` —— 对应的 API 格式，可直接提交 `/prompt`。
- `examples/media/aviator-workflow.json`、`aviator-api.json`、`fox-workflow.json`、`fox-api.json` —— 高内存渲染示例（NVFP4/W4A8，896×512）。

运行 i2v 示例前，把 `examples/media/aviator.png` 复制到 `ComfyUI/input/` 或在 Load Image 节点中上传。提示词与 `filename_prefix`（`video/MAGI-2/...`）可自由修改；模型下拉值需对应 `models/magi2/` 下的目录。

## 显存策略

MAGI-2 是 482B MoE 模型，INT4 ConvRot 检查点约 245 GB、分 41 个分片。节点按层流式读取专家权重，并根据检测到的 GPU 显存与主机内存推导参数：

| GPU 显存 | experts_per_batch | token_chunk | 解码 tile | 显存缓存 |
| --- | ---: | ---: | ---: | ---: |
| ≥ 40 GiB | 128 | 4096 | 0（整帧） | int(VRAM) − 8 GiB |
| 20–40 GiB | 64 | 2048 | 512（≥24 GiB）/ 256 | ≥ 32 GiB 时 int(VRAM) − 8 GiB |
| 12–20 GiB | 32 | 1024 | 256 | 关闭 |
| 8–12 GiB | 16 | 512 | 128 | 关闭 |
| < 8 GiB | 8 | 512 | 128 | 关闭 |

主机内存 ≥ 16 GiB 时启用 `prefetch`；`ram_cache_gb` 始终为 0，把主机内存留给 OS 页缓存。启动时日志会打印实际选择的参数。

**高分辨率/长序列预留**：采样前按 token 数比例预留显存（约 135 KiB × tokens + 1 GiB，默认 640×352 / 5 s 保持 8 GiB 下限）。`HostCache` 每次写入缓存前实时检查剩余显存，若会突破预留则停止增长；融合 attention 临时量上限 256 MiB FP32；采样缓存会在视频/音频解码前释放；解码器在 GPU OOM 时自动缩小 tile 重试。

单卡 84 GB RTX 6000D、200 GiB 主机内存的参考预设记录在 `preset.json`。模型需放在高速本地 NVMe 或缓存良好的共享存储——一次完整去噪步可能读取近 245 GB，16 步冷读约 3.9 TB。

### 注意力后端

| `attention_backend` | 实现 |
| --- | --- |
| `Default` | PyTorch SDPA Flash/efficient attention + 每头学习 sink 修正。 |
| `FlashAttention-2` | `flash_attn` FlashAttention-2，GQA（64 Q / 8 KV heads），用返回的 LSE 做 sink 修正。 |
| `SageAttention` | `sageattention` INT8 QK / FP8 PV 量化注意力（`return_lse=True`、`smooth_k=True`）+ sink 修正。 |
| `Sol Sparse` | 受 NVIDIA Sol-Attn 启发的 Triton 稀疏注意力：block=64 汇总路由、局部/路由命中块精确计算、其余块用块均值近似。 |
| `Spark Sparse` | Triton 块稀疏 top-k 注意力：按池化 Q/K 相似度的高斯阈值选块，保留比例由 `spark_keep_percent` 控制（默认 50）。 |

环境存在 `flash_attn` / `sageattention` 时使用对应加速库；缺失依赖或形状不支持时记录警告并回退 `Default`。旧工作流中的 `Flash H8` / `Spark` 仍兼容，会分别映射到 `FlashAttention-2` / `Spark Sparse`。

## LoRA

`lora` 是可选的 LoRA 文件名（支持 `.safetensors`、`.pt`、`.pth`、`.bin`、`.ckpt`）。默认 `None` 表示不启用 LoRA；旧工作流里的 `none` 或空值也视为不启用。在 RunningHub 上该字段使用平台资源弹窗（`rh_resource_model_picker`）；普通 ComfyUI 环境则是下拉列表，由 `models/magi2/lora/` 与 `models/loras/` 扫描生成。执行时按文件名直接在这些目录下解析，不枚举目录。

MAGI-2 DMD2 LoRA 会在投影权重加载时合并生效。支持 `attention.linear_qkv`、`attention.linear_proj`、`mlp.gate_up_proj`/`mlp.down_proj`、`mlp.shared_gate_up_proj`/`mlp.shared_down_proj` 的 `.lora_A`/`.lora_B`（rank/alpha 取 safetensors metadata；第 0/1/38/39 层带视频/音频/文本模态维）。ConvRot 权重存储为旋转基，低秩 `A` 因子会先旋转到存储基（`B @ (A @ H)`）再合并；不涉及路由专家库与 mHC 投影。

## 🛠️ 安装指南

将插件放入 ComfyUI 的 `custom_nodes` 目录，并使用 ComfyUI 的 Python 环境安装非 torch 依赖：

```bash
git clone https://github.com/gluttony-10/ComfyUI-Glut-MAGI2 custom_nodes/ComfyUI-Glut-MAGI2
python -m pip install -r custom_nodes/ComfyUI-Glut-MAGI2/requirements.txt
```

安装后重启 ComfyUI。

非 torch 依赖列于 `requirements.txt` 与 `pyproject.toml`：`safetensors>=0.5`、`pydantic>=2.8`、`einops>=0.8`、`numpy>=1.26`、`Pillow>=10`、`transformers>=4.46`、`Jinja2>=3.1`、`psutil>=5.9`、`huggingface_hub>=0.20`、`gguf>=0.17.0`。使用 ComfyUI 的 CUDA PyTorch 环境（PyTorch 2.8+，支持 BF16 的 NVIDIA GPU，compute capability ≥ 8.0）。Transformers 5.17+ 时使用原生 Qwen3.5 类；Transformers 4.x 时使用内置 `backend/qwen3_5.py`。`huggingface_hub` 仅供离线 `download.py` 使用；`gguf` 仅 GGUF 文本编码器路径需要。

## 📄 许可证

- **MAGI-2 模型权重、推理代码及衍生物**适用 **MAGI Model Community License Agreement v1.0**（Release Date 2026-12-29，见 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)），**仅限非商用**：商业使用（包括向第三方提供托管服务、商业部署/运营、营利组织内部使用等）需另行取得 Sand AI 的书面授权（opensource@sand.ai）。
- **辅助模型**各自协议：Qwen3.5-27B（Apache-2.0）、Wan2.2 VAE（Apache-2.0）、EAR VAE（Apache-2.0）；Turbo-VAED 与 MAGI-2 各量化检查点适用 MAGI Model Community License。
- 插件仅本地执行，运行期无任何联网调用。

## 🔗 相关链接

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)

- 上游插件：https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper
- Sand AI MAGI-2：https://github.com/SandAI-org/MAGI-2 （推理代码提交 https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe ；协议 https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE）
- MAGI-2 模型卡：https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c
- MAGI-2-INT4-ConvRot 权重：https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da
- Qwen3.5-27B：https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9
- Qwen3.5-27B GGUF（unsloth）：https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a
- MAGI-2-TurboVAED：https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b
- EAR VAE：https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093
- Wan2.2-TI2V-5B：https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e

## 相对上游的改动

- 单节点改造：原分开的 Block Swap / Load Model / Text Encode / Encode First Frame / Sampler / Decode 节点合并为 `GlutMAGI2Generate`，内存参数自动推导。
- 封装加固：静态模型下拉、懒 `VALIDATE_INPUTS`、有界模型发现、tokenizer 仅本地解析、Transformers 4.x 内置 `backend/qwen3_5.py`、`/extensions/ComfyUI-Glut-MAGI2/models` 路由。
- 流式优化：Triton 融合 mHC/SwiGLU 与 attention Q/K norm+RoPE 内核、grouped 专家 scatter、pread/上传与页缓存提示、pinned 预取槽位与跨 head 预取、进程级 shard/layer 缓存、更快的 Qwen GGUF 流式读取。
- 高分辨率显存自适应：按 token 比例预留激活显存、`HostCache` 实时显存守卫、有界 attention 临时量、解码前释放采样缓存。

## 🙏 致谢

感谢以下开源项目让本插件成为可能：

- **Sand AI MAGI-2** —— [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)，MAGI Model Community License Agreement v1.0。
- **ComfyUI-MAGI2Wrapper（mesmerlord）** —— [https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)。
- **Kijai 的 ComfyUI-WanVideoWrapper** —— [https://github.com/kijai/ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper)（Apache-2.0）。
- **Comfy-Org/comfy-kitchen** —— [https://github.com/Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)（Apache-2.0）。
- **Qwen3.5-27B** —— [https://huggingface.co/Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B)（Apache-2.0）与 **Hugging Face Transformers** —— [https://github.com/huggingface/transformers](https://github.com/huggingface/transformers)（Apache-2.0）。
- **MAGI-2-TurboVAED** —— [https://huggingface.co/sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED)。
- **EAR VAE** —— [https://huggingface.co/earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE)（Apache-2.0）。
- **Wan2.2-TI2V-5B** —— [https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)（Apache-2.0）。
- 以及 **ComfyUI**、**PyTorch**、**Triton** 社区和 [NOTICE](NOTICE)、[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) 中列出的所有上游项目。

MAGI-2 及其覆盖材料适用 **MAGI Model Community License Agreement v1.0**，仅限非商用；商业使用需另行取得 Sand AI 的书面授权。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
