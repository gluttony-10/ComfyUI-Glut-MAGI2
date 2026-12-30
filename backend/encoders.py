"""Discover local Qwen3.5-27B encoders without importing torch or loading weights."""
import json
import re
from pathlib import Path

TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
VISION_FOLDER = "qwen35-vision"
QWEN_REPO = "Qwen/Qwen3.5-27B"
QWEN_REVISION = "81a287ca484a5e71148f5beb7f367bb5286d70f9"
QUANTS = {"fp8", "awq", "gptq"}


def config_for(path):
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = raw.get("text_config", raw)
    if (cfg.get("model_type") not in {"qwen3_5_text", "qwen3_5"}
            or cfg.get("num_hidden_layers") != 64 or cfg.get("hidden_size") != 5120):
        raise ValueError(f"{path.name} is incompatible. MAGI-2 needs Qwen3.5-27B (64 layers, width 5120).")
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if quant and quant.get("quant_method") not in QUANTS:
        raise ValueError(f"Unsupported Qwen format {quant.get('quant_method')}. Use FP8, AWQ, GPTQ, GGUF or BF16.")
    return quant


def is_gguf(path):
    if path.suffix.lower() != ".gguf" or not path.is_file():
        return False
    name = re.sub(r"[^a-z0-9]", "", path.stem.lower())
    return ("qwen3527b" in name and "mmproj" not in name
            and not re.search(r"-\d{5}-of-\d{5}$", path.stem))


def _folder(path):
    # This intentionally partial Qwen download has a full weight index but
    # only the shard containing the vision tower. Never offer it as a 27B LM.
    if path.name == VISION_FOLDER:
        return False
    if not ((path / "model.safetensors.index.json").is_file() or (path / "model.safetensors").is_file()):
        return False
    try:
        config_for(path)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return True


def discover(roots, budget=2048):
    """Scan flat files and one level of encoder folders, including symlinks.

    RH: bounded enumeration (at most ``budget`` entries inspected across all roots);
    only called at execution time or by the refresh route, never from schema/validation.
    """
    result = {}
    seen = set()
    inspected = 0
    for root in roots:
        if not root.is_dir():
            continue
        def add(file):
            if file.resolve() in seen:
                return
            seen.add(file.resolve())
            name = file.relative_to(root).as_posix()
            if name in result:
                name = f"{root.name}/{name}"
            result.setdefault(name, file)
        for child in sorted(root.iterdir()):
            inspected += 1
            if inspected > budget:
                return result
            if child.name.startswith("."):
                continue
            try:
                if is_gguf(child) or _folder(child):
                    add(child)
                    continue
            except OSError:
                continue
            if child.is_dir():
                try:
                    if (child / "model.safetensors.index.json").is_file() or (child / "model.safetensors").is_file():
                        continue
                except OSError:
                    continue
                for nested in sorted(child.iterdir()):
                    inspected += 1
                    if inspected > budget:
                        return result
                    try:
                        if is_gguf(nested) or _folder(nested):
                            add(nested)
                    except OSError:
                        continue
    return result


def check_files(path):
    if path.is_file():
        with path.open("rb") as file:
            if file.read(4) != b"GGUF":
                raise ValueError(f"{path.name} is not a valid GGUF file.")
        return
    config_for(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        if not names:
            raise ValueError(f"Empty Qwen weight index in {path}")
        for name in names:
            if (Path(name).name != name or "\\" in name or not name.endswith(".safetensors")
                    or not (path / name).is_file()):
                raise FileNotFoundError(f"Incomplete Qwen3.5-27B download in {path}, missing {name}")
    elif not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing Qwen3.5-27B weights in {path}")


def tokenizer_directory(path, roots=()):
    """GGUF only carries weights here. Reuse local Qwen tokenizer assets first."""
    parent = path.parent if path.is_file() else path
    for root in [parent, *roots]:
        for candidate in (root, root / "text_encoder", root / "qwen35-tokenizer", root / VISION_FOLDER):
            if all((candidate / file).is_file() for file in TOKENIZER_FILES):
                try:
                    config_for(candidate)
                    return candidate
                except (ValueError, OSError):
                    continue
    # RH: 运行时不再访问 Hugging Face 自动下载 tokenizer；必须由运维预置本地文件。
    raise RuntimeError("Missing Qwen3.5-27B tokenizer. Place config.json, tokenizer.json, "
                       "tokenizer_config.json and chat_template.jinja beside the encoder "
                       "(or under models/magi2/qwen35-tokenizer) before running offline. "
                       "For offline setup run download.py --tokenizer-only on a connected machine.")
