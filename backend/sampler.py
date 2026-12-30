"""Sand AI's MAGI-2 Euler schedules adapted for an interruptible ComfyUI sampler."""
import hashlib
import logging
import math
import time
from pathlib import Path

import torch

from . import grouped
from .data_proxy import References, Sequence
from .references import ReferenceLatents, reference_token_count, validate_reference_latents
from .stream import StreamingTransformer, config, release_cache

log = logging.getLogger(__name__)


def lengths(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0 or fps not in (12.5, 25.):
        raise ValueError("Expected positive duration at 12.5 or 25 fps")
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    duration = (1 + 4*(video - 1) + tail) / fps
    return video, max(1, math.ceil(duration * 44100 / 1024))


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63)-1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


def _prepare_refs(references, root, device):
    """Validate reference latents, normalize unnormalized reference audios, and move to `device`."""
    if references is None:
        return References()
    if not isinstance(references, (References, ReferenceLatents)):
        raise TypeError(f"Expected References or ReferenceLatents, got {type(references).__name__}")
    validate_reference_latents(references)
    audios = list(references.audios)
    if isinstance(references, ReferenceLatents) and audios and not references.audio_normalized:
        from .ear_vae import normalize_latents
        stats = Path(root) / "audio_latent_stats.safetensors"
        if not stats.is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        audios = [normalize_latents(a, stats) for a in audios]
    return References(
        audios=[a.to(device=device, dtype=torch.float32) for a in audios],
        images=[i.to(device=device, dtype=torch.float32) for i in references.images],
        videos=[v.to(device=device, dtype=torch.float32) for v in references.videos],
        audio_parents=list(references.audio_parents),
    )


@torch.inference_mode()
def sample(root, swap, text, width, height, seconds, fps, steps, seed, device,
           first_frame=None, progress=lambda done, total: None, interrupt=lambda: None, *, files=None, lora=None,
           references=None):
    """Joint audio and video denoising with optional clean first-frame and R2V reference conditioning."""
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((a, 64), seed, "base_audio", device)
    refs = _prepare_refs(references, root, device)
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                   text=text.to(device), refs=refs, device=device)
    schedule = torch.linspace(1., 0., steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1)*schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1)*schedule)
    layers = cfg.arch_config.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, steps*layers)

    tokens = seq.total if isinstance(getattr(seq, "total", None), int) else seq.valid
    model = None
    try:
        model = StreamingTransformer(root, swap, device, advance, interrupt, cfg.arch_config,
                                     files=files, tokens=tokens, lora=lora)
        ref_tokens = reference_token_count(refs)
        if ref_tokens:
            log.info("MAGI-2 sampling %d tokens (%d video, %d audio, %d text, %d reference)",
                     seq.valid, seq.V, seq.A, len(text), ref_tokens)
        else:
            log.info("MAGI-2 sampling %d tokens, %d video latents and %d audio latents", seq.valid, t, a)
        limits = model.cache.limits_gib() if model.cache else (0, 0)
        log.info("MAGI-2 initial cache limits are %.2f GiB of RAM and %.2f GiB of VRAM", *limits)
        if swap.fast_grouped_mm:
            if grouped.triton is None:
                reason = "Triton is unavailable"
            elif video.device.type != "cuda" or torch.cuda.get_device_capability(video.device)[0] < 8:
                reason = "fast grouped multiplication requires a CUDA device with compute capability 8.0+"
            elif video.device in grouped._failed_devices:
                reason = "the Triton kernel previously failed on this device"
            else:
                reason = None
            if reason:
                log.warning("MAGI-2 using PyTorch expert projections because %s. Sampling may be slower.", reason)
        for i in range(steps):
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            video.sub_(v * (vt[i] - vt[i+1]).to(device))
            audio.sub_(u * (at[i] - at[i+1]).to(device))
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+1}")
            if i == 0:
                used = model.cache.used_gib() if model.cache else (0, 0)
                log.info("MAGI-2 cached %.2f GiB in RAM and %.2f GiB in VRAM after step 1", *used)
            log.info("MAGI-2 step %d/%d in %.1f s", i+1, steps, time.perf_counter()-start)
        result = video.cpu(), audio.cpu()
    finally:
        del model
        release_cache(device)
    return result
