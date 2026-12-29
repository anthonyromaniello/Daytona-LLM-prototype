"""ModelManager unit tests: tokenizer selection (no server needed)."""
import asyncio
import os

import pytest
import torch

from checkpoints import build_meta, write_sidecar
from dev_tokenizer import DevTokenizer
from model import GPT3Config, GPT3Model
from model_manager import ModelManager, TokenizerUnavailable

ARCH = dict(vocab_size=300, block_size=32, n_layer=1, n_head=2, n_embd=16)


def save(models_dir, name, **meta_extra):
    path = os.path.join(models_dir, f"{name}.pth")
    meta = build_meta(ARCH, "instruct", **meta_extra)
    torch.save({"model": GPT3Model(GPT3Config(**ARCH)).state_dict(), "config": ARCH, "meta": meta}, path)
    write_sidecar(path, meta)


def no_network():
    raise OSError("We couldn't connect to 'https://huggingface.co' to load the files")


@pytest.fixture
def manager(tmp_path):
    save(str(tmp_path), "dummy", dummy=True)
    save(str(tmp_path), "trained")
    return ModelManager(str(tmp_path), device="cpu", tokenizer_factory=no_network)


def load(manager, model_id):
    async def run():
        async with manager.lock:
            return await manager.ensure_loaded(model_id)
    return asyncio.run(run())


def test_dummy_checkpoint_loads_without_hugging_face(manager):
    load(manager, "dummy")
    assert manager.loaded_id == "dummy"
    assert isinstance(manager.tokenizer, DevTokenizer)


def test_trained_checkpoint_explains_missing_tokenizer_and_keeps_current_model(manager):
    load(manager, "dummy")
    with pytest.raises(TokenizerUnavailable, match="GPT-2 tokenizer.*Dummy checkpoints don't need it"):
        load(manager, "trained")
    # The failure happened before unloading, so the dummy is still usable.
    assert manager.loaded_id == "dummy" and manager.model is not None
    assert isinstance(manager.tokenizer, DevTokenizer)


def test_trained_checkpoint_uses_real_tokenizer(tmp_path):
    save(str(tmp_path), "trained")
    sentinel = object()
    manager = ModelManager(str(tmp_path), device="cpu", tokenizer_factory=lambda: sentinel)
    load(manager, "trained")
    assert manager.tokenizer is sentinel


def test_dev_tokenizer_counts_like_gpt2():
    tok = DevTokenizer()
    # GPT-2 splits this into 8 tokens: Hello | , | world | ! | How | 's | it | going
    ids = tok.encode("Hello, world! How's it going", return_tensors="pt")
    assert ids.shape[0] == 1 and 7 <= ids.shape[1] <= 10
    assert int(ids.max()) < 50000
    assert tok.encode("same text") == tok.encode("same text")  # deterministic
    text = tok.decode([1, 2, 3, tok.eos_token_id])
    assert text and len(text.split()) == 3  # eos decodes to nothing


def test_failed_gpt2_tokenizer_fails_fast_on_retry(tmp_path):
    save(str(tmp_path), "trained")
    calls = []

    def slow_failure():
        calls.append(1)
        raise OSError("no network")

    manager = ModelManager(str(tmp_path), device="cpu", tokenizer_factory=slow_failure)
    for _ in range(3):
        with pytest.raises(TokenizerUnavailable):
            manager.tokenizer_for("trained")
    assert len(calls) == 1  # retried only after TOKENIZER_RETRY_SECONDS
