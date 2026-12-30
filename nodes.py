"""ComfyUI bindings. Importing the extension never opens checkpoints or initializes CUDA."""
from __future__ import annotations

import logging
import os
from pathlib import Path

# Note: object_info / VALIDATE_INPUTS 阶段不扫描模型目录。下拉只保留官方默认名
# （text_encoder 另带 auto），完整名单由 /extensions/ComfyUI-Glut-MAGI2/models 按需下发。
_CHOICES = {
    "model": ["MAGI-2-INT4-ConvRot"],
    "text_encoder": ["auto", "text_encoder"],
    "video_decoder": ["turbo_vae"],
    "audio_decoder": ["ear_vae.pyt"],
    "vae": ["Wan2.2_VAE.pth"],
    "lora": [],
}
_SCAN_BUDGET = 2048
_LORA_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin", ".ckpt"}
log = logging.getLogger(__name__)
_ATTENTION_BACKENDS = ["Default", "FlashAttention-2", "SageAttention", "Sol Sparse", "Spark Sparse"]
_ATTENTION_ALIASES = {"Flash H8": "FlashAttention-2", "Spark": "Spark Sparse"}


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _text_roots():
    import folder_paths

    roots = _roots()
    for category in ("text_encoders", "clip"):
        try:
            roots.extend(Path(p) for p in folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    roots.append(Path(folder_paths.models_dir) / "text_encoders")
    return list(dict.fromkeys(roots))


def _personal_lora_root():
    import folder_paths

    getter = getattr(folder_paths, "get_user_directory", None)
    if not callable(getter):
        return None
    try:
        candidate = Path(getter()) / "models" / "loras"
        if candidate.is_dir():
            return candidate
    except OSError:
        pass
    return None


def _lora_roots():
    import folder_paths

    roots = [root / "lora" for root in _roots()]
    try:
        roots.extend(Path(p) for p in folder_paths.get_folder_paths("loras"))
    except KeyError:
        pass
    roots.append(Path(folder_paths.models_dir) / "loras")
    personal = _personal_lora_root()
    if personal is not None:
        roots.append(personal)
    return list(dict.fromkeys(roots))


def _is_runninghub():
    try:
        import folder_paths
    except ImportError:
        return False
    return callable(getattr(folder_paths, "get_personal_base_path", None))


def _lora_input():
    if _is_runninghub():
        return ([], {"default": "None", "rh_resource_model_picker": "LORA",
                     "tooltip": "Click to pick a LoRA from resources; None (default) disables LoRA."})
    try:
        names = sorted(_models("lora"))
    except ImportError:
        names = []
    choices = ["None", *(name for name in names if name != "None")]
    return (choices, {"default": "None",
                      "tooltip": "Optional LoRA file under models/magi2/lora or models/loras; None (default) disables LoRA."})


def _models(kind, budget=_SCAN_BUDGET):
    """Match only children of configured roots, including user-installed symlinks.

    Note: bounded enumeration; only called at execution time or by the refresh
    route, never from INPUT_TYPES / VALIDATE_INPUTS.
    """
    if kind == "text_encoder":
        from .backend.encoders import discover
        return discover(_text_roots(), budget=budget)
    if kind == "lora":
        result = {}
        seen = 0

        def walk(root):
            nonlocal seen
            try:
                iterator = os.scandir(root)
            except OSError:
                return
            with iterator as entries:
                for entry in entries:
                    if seen >= budget:
                        return
                    seen += 1
                    if entry.name.startswith("."):
                        continue
                    try:
                        is_dir = entry.is_dir(follow_symlinks=True)
                    except OSError:
                        continue
                    path = Path(entry.path)
                    if is_dir:
                        yield from walk(path)
                        continue
                    if path.suffix.lower() not in _LORA_SUFFIXES:
                        continue
                    try:
                        if entry.is_file():
                            yield path
                    except OSError:
                        continue

        for lora_root in _lora_roots():
            if not lora_root.is_dir():
                continue
            for path in walk(lora_root):
                try:
                    rel = path.relative_to(lora_root).as_posix()
                except ValueError:
                    continue
                if _safe_rel_name(rel):
                    result.setdefault(rel, path)
        return result
    result = {}
    seen = 0
    for root in _roots():
        if not root.is_dir():
            continue
        for child in root.iterdir():
            seen += 1
            if seen > budget:
                break
            if child.name.startswith("."):
                continue
            if kind == "model":
                ok = (child / "model.safetensors.index.json").is_file() and (
                    (child / "audio_latent_stats.safetensors").is_file() or child.name.lower().startswith("magi")
                )
            elif kind == "video_decoder":
                ok = (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child / "pretrained_weight" / "ear_vae_44k.pyt"
                ).is_file()
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            else:
                raise KeyError(kind)
            if ok:
                result.setdefault(child.name, child)
    return result


def _choices(kind, tooltip=None):
    if tooltip:
        return (list(_CHOICES[kind]), {"tooltip": tooltip})
    return (list(_CHOICES[kind]),)


def _safe_rel_name(name):
    """Allow only plain relative paths of one or two segments (no absolute, '..', backslash)."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    parts = name.split("/")
    if len(parts) > 2:
        return False
    return all(part and part not in (".", "..") and "\\" not in part for part in parts)


def _direct_candidate(roots, name):
    for root in roots:
        candidate = root / name
        try:
            if candidate.exists():
                return candidate
        except OSError:
            continue
    return None


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    if not _safe_rel_name(name):
        raise FileNotFoundError(f"MAGI-2 {kind} {name!r} is not a valid model name.")
    if kind == "text_encoder":
        from .backend.encoders import check_files
        if name == "auto" or name == "text_encoder":
            options = _models("text_encoder")
            if not options:
                raise FileNotFoundError("Install Qwen3.5-27B in models/magi2 or models/text_encoders. "
                                        "For a smaller model run download.py --text-only --text-encoder q4_k_m.")
            for candidate in sorted(options, key=lambda k: (k != "text_encoder", k.casefold())):
                try:
                    check_files(options[candidate])
                except (OSError, ValueError, KeyError):
                    continue
                return options[candidate]
            check_files(next(iter(options.values())))
        candidate = _direct_candidate(_text_roots(), name)
        if candidate is not None:
            check_files(candidate)
            return candidate
    elif kind == "lora":
        candidate = _direct_candidate(_lora_roots(), name)
        if (candidate is not None and candidate.is_file()
                and candidate.suffix.lower() in _LORA_SUFFIXES):
            return candidate
    else:
        candidate = _direct_candidate(_roots(), name)
        if candidate is not None:
            options = _models(kind)
            if name in options:
                return options[name]
    roots = _text_roots() if kind == "text_encoder" else (_lora_roots() if kind == "lora" else _roots())
    raise FileNotFoundError(
        f"MAGI-2 {kind} {name!r} was not found. Check the files under "
        f"{', '.join(map(str, roots))} and refresh the model list."
    )


def _check_dimensions(width, height):
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048. Got {value}."
    return True


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    if getattr(device, "type", None) == "cuda":
        import torch
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("MAGI-2 requires BF16 support. Use an NVIDIA Ampere or newer GPU.")
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _host_memory_gb():
    """Total host RAM in GiB, bounded by the container's cgroup memory limit when present."""
    total = 0
    try:
        import psutil
        total = int(psutil.virtual_memory().total)
    except Exception:
        pass
    for path in (Path("/sys/fs/cgroup/memory.max"),
                 Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not text or text == "max":
            continue
        try:
            limit = int(text)
        except ValueError:
            continue
        if 0 < limit < (1 << 60):
            total = min(total, limit) if total else limit
    return total / 1024**3 if total else 0.0


def _device_memory_gb(device):
    if getattr(device, "type", None) != "cuda":
        return 0.0
    import torch
    return torch.cuda.get_device_properties(device).total_memory / 1024**3


def _adaptive_settings(vram_gb, host_gb, attention_backend="Default", spark_keep_percent=50):
    """Pick streaming and cache budgets from the GPU and host memory configuration.

    The RTX 6000D 84 GB tier lands on the measured fast preset:
    experts_per_batch=128, token_chunk=4096, prefetch=True, fast_grouped_mm=True,
    ram_cache_gb=0, vram_cache_gb~75, decode tile_size=0.  HostCache additionally
    reserves VRAM in proportion to the token count, so high-resolution / long
    clips trade packed-weight cache for activation headroom automatically.
    """
    from .backend.weights import Swap

    if vram_gb >= 40:
        experts, chunk = 128, 4096
    elif vram_gb >= 20:
        experts, chunk = 64, 2048
    elif vram_gb >= 12:
        experts, chunk = 32, 1024
    elif vram_gb >= 8:
        experts, chunk = 16, 512
    else:
        experts, chunk = 8, 512

    if vram_gb >= 40:
        tile_size = 0
    elif vram_gb >= 24:
        tile_size = 512
    elif vram_gb >= 12:
        tile_size = 256
    else:
        tile_size = 128

    # HostCache already keeps 8 GiB of VRAM free. Only enable its packed-weight
    # cache once the remaining budget can also reserve space for small dense
    # matrices (>= 24 GiB, i.e. GPUs of 32 GiB and above).
    vram_cache_gb = max(0, int(vram_gb) - 8) if vram_gb >= 32 else 0
    return Swap(experts, chunk, host_gb >= 16, True, 0, vram_cache_gb,
                attention_backend=attention_backend,
                spark_keep_percent=int(spark_keep_percent)), tile_size


def _dimensions():
    return {
        "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16,
            "tooltip": "Video width in pixels: a multiple of 16 from 64 to 2048. When image is connected it is center-cropped and resized to this size."}),
        "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16,
            "tooltip": "Video height in pixels: a multiple of 16 from 64 to 2048. When image is connected it is center-cropped and resized to this size."}),
    }


class GlutMAGI2Reference:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = (
        "Add R2V reference material in slot order (ref_1, ref_2, ...): a reference image or image batch "
        "(each image becomes a slot), a video (VIDEO or IMAGE frames + fps, optionally paired with audio), "
        "or a standalone audio clip. Chain via the references input for multiple slots; connect the output "
        "to Glut MAGI-2 Generate."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Previous reference chain to append after."}),
            "image": ("IMAGE", {"tooltip": "Reference image or batch; each image becomes an independent slot."}),
            "video": ("VIDEO", {"tooltip": "ComfyUI VIDEO reference (2-30 s), e.g. from Load Video."}),
            "frames": ("IMAGE", {"tooltip": "Reference video frames [T,H,W,3] at fps (2-30 s); use instead of video."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5,
                "tooltip": "Frame rate of 'frames'; ignored when a VIDEO input supplies its own frame rate."}),
            "audio": ("AUDIO", {"tooltip": "Standalone reference audio (2-30 s), or the audio paired with the reference video."}),
            "include_video_audio": ("BOOLEAN", {"default": True,
                "tooltip": "Use the VIDEO input's embedded audio when no separate audio is connected."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, fps=None):
        import math
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float))
                                or not math.isfinite(fps) or fps <= 0):
            return "Reference video fps must be positive and finite."
        return True

    def add(self, references=None, image=None, video=None, frames=None, fps=12.5, audio=None, include_video_audio=True):
        from .backend.references import append_audio_reference, append_image_references, append_video_reference

        has_image = image is not None
        has_video = video is not None or frames is not None
        has_audio = audio is not None
        if has_image and (has_video or has_audio):
            raise ValueError("Connect reference image, video/frames, or audio separately (or chain references).")
        if video is not None and frames is not None:
            raise ValueError("Connect either 'video' or 'frames', not both.")
        if has_image:
            return (append_image_references(image, previous=references),)
        if has_video:
            return (append_video_reference(video=video, frames=frames, fps=float(fps), audio=audio,
                                           include_video_audio=bool(include_video_audio), previous=references),)
        if has_audio:
            return (append_audio_reference(audio, previous=references),)
        raise ValueError("Connect at least one of image, video, frames or audio.")


class GlutMAGI2Generate:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "generate"
    DESCRIPTION = (
        "Single-node MAGI-2 audio-video generation: encodes the prompt with Qwen3.5-27B, "
        "optionally encodes the first frame with Wan2.2 VAE, runs the joint Euler sampler "
        "streaming INT4 ConvRot weights, and decodes pictures/audio with Turbo-VAED and EAR VAE. "
        "Optional R2V references from Glut MAGI-2 Reference condition the prompt, sampling and output. "
        "Streaming batches, token chunks, VRAM cache and decode tiling adapt automatically to the "
        "GPU and host memory configuration. Connect images, audio and fps to ComfyUI Create Video."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": _choices("model", "MAGI-2 transformer folder under models/magi2 (default MAGI-2-INT4-ConvRot with 41 shards + audio_latent_stats.safetensors)."),
            "lora": _lora_input(),
            "prompt": ("STRING", {"multiline": True, "default": "",
                "tooltip": "Describe the action, camera movement and sound in natural language. Text is tokenized and encoded by Qwen3.5-27B; long prompts (e.g. 6000+ characters) are supported."}),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Requested clip length in seconds (0.1-30.0). Rounds up to the nearest supported frame grid (e.g. 5.0 s at 12.5 fps -> 65 frames)."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1,
                "tooltip": "Output frame rate: 12.5 or 25 fps."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100,
                "tooltip": "Number of Euler denoising steps (1-100). 16 matches the official examples; time scales with steps."}),
            "attention_backend": (_ATTENTION_BACKENDS, {"tooltip": "Attention backend: Default (PyTorch SDPA), FlashAttention-2 (flash_attn GQA), SageAttention (INT8 QK/FP8 PV), Sol Sparse (block-level sparse), or Spark Sparse (block top-k sparse)."}),
            "spark_keep_percent": ("INT", {"default": 50, "min": 1, "max": 100, "step": 1,
                "tooltip": "Percentage of key blocks kept by the Spark Sparse backend (1-100). Ignored by other backends."}),
            "video_decoder": _choices("video_decoder", "Turbo-VAED picture decoder folder under models/magi2/turbo_vae (config.json + model.safetensors)."),
            "audio_decoder": _choices("audio_decoder", "EAR VAE audio decoder file under models/magi2 (ear_vae.pyt)."),
        }, "optional": {
            "vae": _choices("vae", "Wan2.2 VAE file (Wan2.2_VAE.pth) under models/magi2, used only when image is connected for image-to-video."),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                "tooltip": "Random seed for the initial video/audio noise (0 to 2^64-1)."}),
            "image": ("IMAGE", {"tooltip": "Optional first-frame image (IMAGE) for image-to-video. Center-cropped to width x height and encoded with Wan2.2 VAE; leave unconnected for text-to-video."}),
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional R2V references from Glut MAGI-2 Reference; conditions Qwen on ref_1, ref_2, ... and the diffusion sampler on the encoded reference latents."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None, seconds=None, steps=None, seed=None,
                        attention_backend=None, spark_keep_percent=None, **kwargs):
        # Note: 带 **kwargs 会跳过 ComfyUI 默认 min/max 校验，这里补回纯数值范围校验。
        if attention_backend is not None:
            attention_backend = _ATTENTION_ALIASES.get(attention_backend, attention_backend)
            if attention_backend not in _ATTENTION_BACKENDS:
                return f"Unsupported attention_backend {attention_backend!r}; choose one of {_ATTENTION_BACKENDS}."
        if spark_keep_percent is not None and (not isinstance(spark_keep_percent, int) or not 1 <= spark_keep_percent <= 100):
            return f"MAGI-2 spark_keep_percent must be between 1 and 100. Got {spark_keep_percent}."
        if fps is not None and fps not in (12.5, 25.0):
            return "Choose 12.5 or 25 fps."
        if seconds is not None and (not isinstance(seconds, (int, float)) or not 0.1 <= seconds <= 30.0):
            return f"MAGI-2 seconds must be between 0.1 and 30.0. Got {seconds}."
        if steps is not None and (not isinstance(steps, int) or not 1 <= steps <= 100):
            return f"MAGI-2 steps must be between 1 and 100. Got {steps}."
        if seed is not None and (not isinstance(seed, int) or not 0 <= seed <= 0xffffffffffffffff):
            return f"MAGI-2 seed must be between 0 and {0xffffffffffffffff}. Got {seed}."
        return _check_dimensions(width, height)

    def generate(self, model, prompt, width, height, seconds, fps, steps,
                 video_decoder, audio_decoder, attention_backend="Default", spark_keep_percent=50,
                 vae="Wan2.2_VAE.pth", seed=42, lora="", image=None, references=None):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        from .backend import media, text as text_backend
        from .backend.references import ReferenceBundle, reference_token_count
        from .backend.sampler import lengths, sample
        from .backend.stream import release_cache
        from .backend.weights import inspect_checkpoint

        attention_backend = _ATTENTION_ALIASES.get(attention_backend, attention_backend)
        if attention_backend not in _ATTENTION_BACKENDS:
            raise ValueError(f"Unsupported attention_backend {attention_backend!r}; choose one of {_ATTENTION_BACKENDS}.")
        if not isinstance(spark_keep_percent, int) or not 1 <= spark_keep_percent <= 100:
            raise ValueError(f"MAGI-2 spark_keep_percent must be between 1 and 100. Got {spark_keep_percent}.")
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if not isinstance(seconds, (int, float)) or not 0.1 <= seconds <= 30.0:
            raise ValueError(f"MAGI-2 seconds must be between 0.1 and 30.0. Got {seconds}.")
        if not isinstance(steps, int) or not 1 <= steps <= 100:
            raise ValueError(f"MAGI-2 steps must be between 1 and 100. Got {steps}.")
        if not isinstance(seed, int) or not 0 <= seed <= 0xffffffffffffffff:
            raise ValueError(f"MAGI-2 seed must be between 0 and {0xffffffffffffffff}. Got {seed}.")
        dims = _check_dimensions(width, height)
        if dims is not True:
            raise ValueError(dims)

        # Validate every model path and shard header before spending time on Qwen or CUDA work.
        root = _path("model", model)
        if not isinstance(lora, str):
            raise ValueError(f"MAGI-2 lora must be a model filename string or empty. Got {lora!r}.")
        if not lora or lora.strip().lower() == "none":
            lora = None
        lora_data = None
        if lora is not None:
            lora_path = _path("lora", lora)
            from .backend.lora import load_lora
            lora_data, lora_meta = load_lora(lora_path)
            log.info("MAGI-2 LoRA loaded: %s (rank=%d alpha=%.1f scale=%.4g, %d adapters)",
                     lora, lora_meta["rank"], lora_meta["alpha"], lora_meta["scale"],
                     lora_meta["adapters"])
        if references is not None:
            if not isinstance(references, ReferenceBundle):
                raise TypeError(f"Expected MAGI2_REFERENCES bundle, got {type(references).__name__}")
            if not references.groups:
                references = None
        stats_path = root / "audio_latent_stats.safetensors"
        if not stats_path.is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        files = inspect_checkpoint(root)
        # The compatible Qwen3.5-27B encoder is discovered automatically (auto).
        text_path = _path("text_encoder", "auto")
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        vae_path = _path("vae", vae) if (image is not None or (references is not None and references.has_visual)) else None

        device = mm.get_torch_device()
        vram_gb, host_gb = _device_memory_gb(device), _host_memory_gb()
        swap, tile_size = _adaptive_settings(vram_gb, host_gb, attention_backend, spark_keep_percent)
        log.info(
            "MAGI-2 adaptive settings: GPU %.1f GiB, host %.1f GiB -> experts_per_batch=%d "
            "token_chunk=%d prefetch=%s fast_grouped_mm=%s ram_cache_gb=%d vram_cache_gb=%d tile_size=%d "
            "attention_backend=%s spark_keep_percent=%d",
            vram_gb, host_gb, swap.experts_per_batch, swap.token_chunk, swap.prefetch,
            swap.fast_grouped_mm, swap.ram_cache_gb, swap.vram_cache_gb, tile_size,
            swap.attention_backend, swap.spark_keep_percent,
        )

        first_frame = None
        if image is not None:
            device, interrupt = _prepare(4)
            first_frame = media.encode_frame(vae_path, image, width, height, device)
            interrupt()

        reserve = 5 if (references is not None and references.has_visual) else 3
        device, interrupt = _prepare(reserve)
        bar = ProgressBar(text_backend.FEATURE_LAYER + 1)
        features = text_backend.encode_text(
            text_path, prompt, device, interrupt=interrupt,
            progress=bar.update_absolute, roots=_text_roots(), references=references,
        )

        ref_latents = None
        if references is not None:
            device, interrupt = _prepare(4)
            ref_latents = media.encode_references(
                references, vae_path, audio_path, device, interrupt=interrupt,
            )
            interrupt()
        t_latents, a_latents = lengths(seconds, fps)
        video_tokens = t_latents * (height // 16) * (width // 16)
        ref_tokens = reference_token_count(ref_latents)
        total_tokens = video_tokens + a_latents + len(features) + ref_tokens
        if ref_tokens:
            log.info(
                "MAGI-2 sequence: %d tokens (%d video, %d audio, %d text, %d reference), %dx%d %.1fs @ %.1f fps",
                total_tokens, video_tokens, a_latents, len(features), ref_tokens, width, height, seconds, fps,
            )
        else:
            log.info(
                "MAGI-2 sequence: %d tokens (%d video, %d audio, %d text), %dx%d %.1fs @ %.1f fps",
                total_tokens, video_tokens, a_latents, len(features), width, height, seconds, fps,
            )

        device, interrupt = _prepare(8 + swap.vram_cache_gb)
        bar = ProgressBar(40 * steps)
        video, audio = sample(
            root, swap, features, width, height, seconds, fps, steps, seed, device,
            first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt, files=files,
            lora=lora_data, references=ref_latents,
        )
        # Sampling returns CPU latents; release the streaming weight cache before decoding.
        release_cache(device)

        device, interrupt = _prepare(4)
        bar = ProgressBar(1)
        frames = media.decode_video(
            video_path, video, fps, device, tile_size=tile_size,
            interrupt=interrupt, progress=bar.update_absolute,
        )
        interrupt()
        sound = media.decode_audio(audio_path, stats_path, audio, device, interrupt=interrupt)
        bar.update(1)
        # The latent audio grid covers a whole number of 1024-sample windows.
        length = round(len(frames) * sound["sample_rate"] / fps)
        sound["waveform"] = sound["waveform"][..., :length].contiguous()
        return frames, sound, fps


_REGISTRY = [
    (GlutMAGI2Generate, "Glut MAGI-2 Generate"),
    (GlutMAGI2Reference, "Glut MAGI-2 Reference"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}

# Note: 完整模型名单按需下发（不进 object_info）。仅注册 /extensions/... 前缀路由。
_ROUTE_BUDGET = 512
_MODEL_LIST_CACHE = {"at": 0.0, "data": None}


def _list_models():
    import time

    now = time.monotonic()
    cached = _MODEL_LIST_CACHE
    if cached["data"] is not None and now - cached["at"] < 60.0:
        return cached["data"]
    data = {kind: sorted(_models(kind, budget=_ROUTE_BUDGET))
            for kind in _CHOICES}
    cached["at"], cached["data"] = now, data
    return data


def _register_refresh_route():
    try:
        from aiohttp import web
        from server import PromptServer

        routes = PromptServer.instance.routes
    except Exception:
        return
    try:
        @routes.get("/extensions/ComfyUI-Glut-MAGI2/models")
        async def magi2_model_list(request):
            import asyncio

            try:
                data = await asyncio.to_thread(_list_models)
            except Exception as error:
                return web.json_response({"error": str(error)}, status=500)
            return web.json_response(data)
    except Exception:
        # Duplicate registration or a host without a route table must not break node registration.
        return


_register_refresh_route()
