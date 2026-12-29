"""Checkpoint locations and metadata shared by training scripts and the app.

All model checkpoints live in MODELS_DIR. Each `<name>.pth` may have a
`<name>.json` sidecar holding its metadata, so the app can list models
without reading (potentially multi-GB) weight files. Checkpoints written
before this convention have no sidecar; `read_meta` infers what it can.
"""
import json
import math
import os
from datetime import datetime, timezone

import torch

from model import MODEL_PRESETS, GPT3Config, GPT3Model, load_checkpoint

MODELS_DIR = "models"
PRETRAINED_PATH = os.path.join(MODELS_DIR, "pretrained_weights.pth")

ARCH_KEYS = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")

# "instruct": wrap user input in the Alpaca template (fine-tuned models).
# "raw": feed user input as-is for plain text continuation (base models).
PROMPT_MODES = ("instruct", "raw")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def preset_name(arch: dict) -> str | None:
    """Return the MODEL_PRESETS name matching this architecture, if any."""
    for name, preset in MODEL_PRESETS.items():
        if all(arch.get(k) == v for k, v in preset.items()):
            return name
    return None


def count_params(arch: dict) -> int:
    """Exact parameter count for an architecture, without allocating weights."""
    with torch.device("meta"):
        model = GPT3Model(GPT3Config(**{k: arch[k] for k in ARCH_KEYS}))
    return sum(p.numel() for p in model.parameters())


def sidecar_path(checkpoint_path: str) -> str:
    return os.path.splitext(checkpoint_path)[0] + ".json"


def write_sidecar(checkpoint_path: str, meta: dict) -> None:
    # Write-then-rename so a reader never sees a half-written file.
    path = sidecar_path(checkpoint_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, path)


def build_meta(arch: dict, prompt_mode: str, **extra) -> dict:
    """Metadata stored in a checkpoint's "meta" key and its JSON sidecar."""
    arch = {k: arch[k] for k in ARCH_KEYS}
    meta = {
        "created_at": now_iso(),
        "preset": preset_name(arch),
        "param_count": count_params(arch),
        "config": arch,
        "prompt_mode": prompt_mode,
        **extra,
    }
    # e.g. best_val_loss is inf before pretrain.py's first eval; JSON (and the
    # app's API responses) can't represent non-finite floats.
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in meta.items()}


def read_meta(checkpoint_path: str) -> dict:
    """Metadata for a checkpoint: from its sidecar if present, else inferred.

    Inference memory-maps the checkpoint where possible, so the weights
    themselves are not read from disk.
    """
    side = sidecar_path(checkpoint_path)
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            return json.load(f)

    ckpt = load_checkpoint(checkpoint_path, weights_only=True)
    if isinstance(ckpt, dict) and "meta" in ckpt:
        return ckpt["meta"]

    if isinstance(ckpt, dict) and "config" in ckpt:
        arch = {k: ckpt["config"][k] for k in ARCH_KEYS}
    else:  # bare state_dict from the original tiny CPU model
        arch = dict(vocab_size=50257, **MODEL_PRESETS["tiny"])
    # pretrain.py checkpoints carry optimizer state; they are base models.
    is_base = isinstance(ckpt, dict) and "optimizer" in ckpt
    mtime = datetime.fromtimestamp(os.path.getmtime(checkpoint_path), timezone.utc)
    extra = {"steps": ckpt.get("step"), "best_val_loss": ckpt.get("best_val_loss")} if is_base else {}
    meta = build_meta(arch, "raw" if is_base else "instruct", legacy=True, **extra)
    meta["created_at"] = mtime.isoformat(timespec="seconds")
    return meta
