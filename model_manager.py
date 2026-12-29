"""Registry of checkpoints in models/ and the single model held in memory.

Only one model is resident at a time: switching unloads the current model
before loading the next, so VRAM never holds two. `lock` serializes loading,
unloading and generation -- a model can't be swapped out mid-generation, and
concurrent requests queue behind each other.
"""
import asyncio
import gc
import glob
import logging
import os
import threading
import time
from dataclasses import dataclass

import anyio
import torch

from checkpoints import MODELS_DIR, read_meta, sidecar_path
from dev_tokenizer import DevTokenizer
from model import load_trained_model

log = logging.getLogger("model_manager")

# Development aid: artificial delay before every model load, so the UI's
# loading state can be seen with small CPU models that load in ~0.2s.
DEV_LOAD_DELAY_SECONDS = float(os.environ.get("DEV_LOAD_DELAY_SECONDS", "0") or 0)


async def run_in_thread(fn, *args):
    """Run a blocking call in a worker thread, *finishing it even if the
    awaiting task is cancelled* (e.g. the client disconnected).

    A plain `await asyncio.to_thread(...)` returns control immediately on
    cancellation while the thread keeps running. Callers holding
    ModelManager.lock would then release it while a load or generation step
    is still using the model/GPU, letting the next request run concurrently.

    Starlette cancels disconnected streams through an anyio cancel scope,
    which re-raises at every await inside it -- so the wait itself must be
    shielded. Cancellation is delivered at the next await after this returns.
    """
    with anyio.CancelScope(shield=True):
        return await anyio.to_thread.run_sync(fn, *args)


def _load_gpt2_tokenizer():
    from transformers import AutoTokenizer  # deferred: slow import
    return AutoTokenizer.from_pretrained("gpt2")


# After the GPT-2 tokenizer fails to load (e.g. no network; the Hugging Face
# client retries for ~45 s before giving up), fail fast for this long instead
# of retrying on every request.
TOKENIZER_RETRY_SECONDS = 60


class TokenizerUnavailable(RuntimeError):
    """The GPT-2 tokenizer couldn't be loaded (typically: no Hugging Face
    access and nothing cached yet)."""


@dataclass
class ModelEntry:
    id: str
    path: str
    meta: dict | None
    error: str | None
    stamp: tuple  # (checkpoint mtime, size, sidecar mtime) for cache invalidation


class ModelManager:
    def __init__(self, models_dir: str = MODELS_DIR, device: str | None = None,
                 tokenizer_factory=_load_gpt2_tokenizer, dev_tokenizer_factory=DevTokenizer):
        self.models_dir = models_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Trained checkpoints use the real GPT-2 tokenizer ("gpt2"); dummy
        # checkpoints use an offline stand-in ("dev", see dev_tokenizer.py),
        # so they work without Hugging Face access. Each is created on first
        # use and then kept.
        self._tokenizer_factories = {"gpt2": tokenizer_factory, "dev": dev_tokenizer_factory}
        self._tokenizers: dict = {}
        self._tokenizer_failures: dict = {}  # kind -> (time.monotonic(), TokenizerUnavailable)
        self._tokenizer_lock = threading.Lock()  # loads and prompt previews run in threads
        self.tokenizer = None  # the loaded model's tokenizer
        self.lock = asyncio.Lock()
        self.entries: dict[str, ModelEntry] = {}
        self.model = None
        self.loaded_id: str | None = None
        self.loading_id: str | None = None
        self.last_load: dict | None = None
        self.rescan()

    # -- registry ------------------------------------------------------------

    def rescan(self) -> None:
        """Refresh the registry from models/*.pth, re-reading only changed files."""
        entries = {}
        for path in sorted(glob.glob(os.path.join(self.models_dir, "*.pth"))):
            model_id = os.path.splitext(os.path.basename(path))[0]
            try:
                st = os.stat(path)
                side = sidecar_path(path)
                stamp = (st.st_mtime, st.st_size,
                         os.path.getmtime(side) if os.path.exists(side) else None)
            except OSError:
                continue  # deleted mid-scan
            cached = self.entries.get(model_id)
            if cached and cached.stamp == stamp and cached.error is None:
                entries[model_id] = cached
                continue
            try:
                entries[model_id] = ModelEntry(model_id, path, read_meta(path), None, stamp)
            except Exception as e:  # e.g. a checkpoint still being written
                log.warning("Could not read %s: %s", path, e)
                entries[model_id] = ModelEntry(model_id, path, None, f"{type(e).__name__}: {e}", stamp)
        self.entries = entries

    def default_model_id(self) -> str | None:
        """The loaded model, else the newest readable one -- preferring
        instruction-tuned models over base models."""
        if self.loaded_id in self.entries:
            return self.loaded_id
        usable = [e for e in self.entries.values() if e.error is None]
        if not usable:
            return None
        return max(usable, key=lambda e: (e.meta.get("prompt_mode") == "instruct",
                                          e.meta.get("created_at") or "", e.id)).id

    def describe(self) -> dict:
        return {
            "device": self.device,
            "loaded": self.loaded_id,
            "loading": self.loading_id,
            "last_load": self.last_load,
            "busy": self.lock.locked(),
            "default": self.default_model_id(),
            "models": [
                {"id": e.id, "meta": e.meta, "error": e.error,
                 "loaded": e.id == self.loaded_id}
                for e in self.entries.values()
            ],
        }

    # -- loading (callers must hold self.lock) --------------------------------

    async def ensure_loaded(self, model_id: str) -> dict | None:
        """Make `model_id` the resident model. Returns load info, or None if it
        was already loaded. Raises KeyError for unknown ids."""
        if model_id == self.loaded_id and self.model is not None:
            return None
        entry = self.entries[model_id]
        self.loading_id = model_id
        try:
            return await run_in_thread(self._load_sync, entry)
        finally:
            self.loading_id = None

    async def unload(self) -> None:
        await run_in_thread(self._unload_sync)

    def tokenizer_for(self, model_id: str):
        """The tokenizer a model uses (blocking: may download GPT-2's on first
        use -- call from a worker thread). Doesn't load the model."""
        return self._tokenizer_for(self.entries[model_id])

    def _tokenizer_for(self, entry: ModelEntry):
        kind = "dev" if (entry.meta or {}).get("dummy") is True else "gpt2"
        with self._tokenizer_lock:
            if kind in self._tokenizers:
                return self._tokenizers[kind]
            failed = self._tokenizer_failures.get(kind)
            if failed and time.monotonic() - failed[0] < TOKENIZER_RETRY_SECONDS:
                raise failed[1]
            try:
                self._tokenizers[kind] = self._tokenizer_factories[kind]()
                self._tokenizer_failures.pop(kind, None)
                return self._tokenizers[kind]
            except Exception as e:
                if kind != "gpt2":
                    raise
                error = TokenizerUnavailable(
                    "Couldn't load the GPT-2 tokenizer, which trained checkpoints need. It is "
                    "downloaded from Hugging Face on first use and cached after that, but this "
                    "machine couldn't reach Hugging Face and has no cached copy. Connect once to "
                    "download it, or copy the Hugging Face cache folder (~/.cache/huggingface) "
                    "from a machine that has it. Dummy checkpoints don't need it. "
                    f"({type(e).__name__}: {e})"
                )
                self._tokenizer_failures[kind] = (time.monotonic(), error)
                raise error from e

    def _load_sync(self, entry: ModelEntry) -> dict:
        # Get the tokenizer first: if that fails, the current model stays loaded.
        tokenizer = self._tokenizer_for(entry)
        self._unload_sync()  # free VRAM before allocating the next model
        start = time.perf_counter()
        if DEV_LOAD_DELAY_SECONDS > 0:
            time.sleep(DEV_LOAD_DELAY_SECONDS)
        self.model = load_trained_model(entry.path, device=self.device)
        self.tokenizer = tokenizer
        self.loaded_id = entry.id
        self.last_load = {
            "model": entry.id,
            "load_seconds": round(time.perf_counter() - start, 3),
            "vram_mb": (round(torch.cuda.memory_allocated() / 2**20)
                        if self.device == "cuda" else None),
            "device": self.device,
        }
        log.info("Loaded %s in %.2fs", entry.id, self.last_load["load_seconds"])
        return self.last_load

    def _unload_sync(self) -> None:
        if self.model is None:
            return
        log.info("Unloading %s", self.loaded_id)
        self.model = None
        self.tokenizer = None
        self.loaded_id = None
        self.last_load = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
