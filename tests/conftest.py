"""Fixtures: a real uvicorn server on a free port, serving app.py with a
ModelManager pointed at a temp models/ dir of tiny random-weight checkpoints.

A stub byte-level tokenizer replaces GPT-2's so the tests need no network
access (the GPT-2 tokenizer is downloaded from Hugging Face on first use).
"""
import os
import socket
import sys
import threading
import time

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from checkpoints import build_meta, write_sidecar  # noqa: E402
from model import MODEL_PRESETS, GPT3Config, GPT3Model  # noqa: E402


class StubTokenizer:
    """ids 0-255 are bytes, 256 is end-of-text, anything higher decodes to ''."""
    eos_token_id = 256

    def encode(self, text, return_tensors=None):
        ids = list(text.encode("utf-8"))
        return torch.tensor([ids]) if return_tensors == "pt" else ids

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


SMALL = dict(vocab_size=300, block_size=64, n_layer=2, n_head=2, n_embd=32)


def make_models(models_dir):
    torch.manual_seed(0)
    # Fine-tuned checkpoint in the current format (what train.py writes).
    path = os.path.join(models_dir, "instruct-a.pth")
    meta = build_meta(SMALL, "instruct", steps=10, final_loss=3.2)
    meta["created_at"] = "2026-01-01T00:00:00+00:00"
    torch.save({"model": GPT3Model(GPT3Config(**SMALL)).state_dict(), "config": SMALL, "meta": meta}, path)
    write_sidecar(path, meta)
    # Legacy pretrain.py checkpoint: optimizer state, no metadata. Newest file.
    cfg = GPT3Config(**SMALL, dropout=0.0)
    base = GPT3Model(cfg)
    torch.save({"model": base.state_dict(), "optimizer": torch.optim.AdamW(base.parameters()).state_dict(),
                "config": vars(cfg), "step": 500, "best_val_loss": float("inf")},
               os.path.join(models_dir, "pretrained_weights.pth"))
    # Legacy bare state_dict of the tiny model (real 50257 vocab).
    torch.save(GPT3Model(GPT3Config(vocab_size=50257, **MODEL_PRESETS["tiny"])).state_dict(),
               os.path.join(models_dir, "legacy-tiny.pth"))
    os.utime(os.path.join(models_dir, "legacy-tiny.pth"), (0, 0))  # oldest
    # Corrupt file.
    with open(os.path.join(models_dir, "broken.pth"), "wb") as f:
        f.write(b"not a checkpoint")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    import uvicorn

    import app as app_module
    from model_manager import ModelManager

    models_dir = tmp_path_factory.mktemp("models")
    make_models(str(models_dir))
    app_module.manager = ModelManager(str(models_dir), device="cpu", tokenizer_factory=StubTokenizer)

    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not srv.started:
        if time.time() > deadline:
            raise RuntimeError("test server did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=10)
