import asyncio
import json
import logging
import time
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from model_manager import ModelManager, TokenizerUnavailable, run_in_thread
from prompt_utils import format_prompt

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s")
log = logging.getLogger("app")

app = FastAPI(title="GPT Engine Interface")

# Registry of models/*.pth. No model is loaded at startup; the first chat (or
# POST /api/models/load) loads one, and only one is ever resident.
manager = ModelManager()


# -----------------------------------------------------------------------------
# Request bodies
# -----------------------------------------------------------------------------
# Generation settings: defaults and limits, shared with the UI via
# GET /api/models so its settings panel matches what the API accepts.
GENERATION = {
    "defaults": {"max_new_tokens": 100, "temperature": 0.7, "top_k": 40},
    "limits": {"max_new_tokens": 4096, "temperature": 5.0, "top_k": 50257, "seed": 2**31 - 1},
}
_D, _L = GENERATION["defaults"], GENERATION["limits"]


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1)
    # Omitted -> the loaded model, else the newest checkpoint in models/.
    model: str | None = None
    # Omitted -> the model's own prompt_mode ("instruct" for fine-tuned models,
    # "raw" for pretrain.py base models).
    mode: Literal["instruct", "raw"] | None = None
    max_new_tokens: int = Field(_D["max_new_tokens"], ge=1, le=_L["max_new_tokens"])
    temperature: float = Field(_D["temperature"], gt=0, le=_L["temperature"])
    top_k: int | None = Field(_D["top_k"], ge=1, le=_L["top_k"])  # None: sample from the full vocabulary
    # Fixes sampling randomness, making a response reproducible. The UI always
    # sends one (random unless the user fixes it) so any reply can be re-run.
    seed: int | None = Field(None, ge=0, le=_L["seed"])


class PreviewRequest(BaseModel):
    prompt: str
    model: str | None = None
    mode: Literal["instruct", "raw"] | None = None


class LoadRequest(BaseModel):
    model: str


# -----------------------------------------------------------------------------
# Model management
# -----------------------------------------------------------------------------
def _resolve_model(model_id: str | None) -> str:
    model_id = model_id or manager.default_model_id()
    if model_id is None:
        raise HTTPException(404, f"No models found in {manager.models_dir}/ -- run train.py "
                                 "or POST /api/models/rescan after adding checkpoints.")
    entry = manager.entries.get(model_id)
    if entry is None:
        raise HTTPException(404, f"Unknown model '{model_id}'.")
    if entry.error:
        raise HTTPException(422, f"Model '{model_id}' is unreadable: {entry.error}")
    return model_id


def _describe() -> dict:
    return {**manager.describe(), "generation": GENERATION}


def _prompt_mode(model_id: str, requested: str | None) -> str:
    return requested or (manager.entries[model_id].meta or {}).get("prompt_mode", "instruct")


def _format(prompt: str, mode: str) -> str:
    return format_prompt(prompt) if mode == "instruct" else prompt


@app.get("/api/models")
async def list_models():
    return _describe()


@app.post("/api/models/rescan")
async def rescan_models():
    await asyncio.to_thread(manager.rescan)
    return _describe()


@app.post("/api/prompt/preview")
async def preview_prompt(req: PreviewRequest):
    """Exactly what the model would receive for this prompt: the formatted
    text and its token count vs the context window. Uses only the tokenizer,
    so nothing is loaded and nothing waits for a running generation."""
    model_id = _resolve_model(req.model)
    mode = _prompt_mode(model_id, req.mode)
    text = _format(req.prompt, mode)
    try:
        tokenizer = await asyncio.to_thread(manager.tokenizer_for, model_id)
    except TokenizerUnavailable as e:
        raise HTTPException(503, str(e))
    tokens = len(tokenizer.encode(text))
    block_size = (manager.entries[model_id].meta or {}).get("config", {}).get("block_size")
    return {
        "model": model_id,
        "mode": mode,
        "text": text,
        "tokens": tokens,
        "block_size": block_size,
        # generate() only ever looks at the last block_size tokens.
        "dropped_tokens": max(0, tokens - block_size) if block_size else 0,
    }


@app.post("/api/models/load")
async def load_model(req: LoadRequest):
    """Preload a model (e.g. when picked in the UI). Waits for any running
    generation to finish first."""
    model_id = _resolve_model(req.model)
    async with manager.lock:
        try:
            info = await manager.ensure_loaded(model_id)
        except Exception as e:
            log.exception("Failed to load %s", model_id)
            raise HTTPException(500, f"Failed to load '{model_id}': {e}")
    return {"already_loaded": info is None, **(manager.last_load or {})}


@app.post("/api/models/unload")
async def unload_model():
    async with manager.lock:
        await manager.unload()
    return _describe()


# -----------------------------------------------------------------------------
# Chat (Server-Sent Events)
# -----------------------------------------------------------------------------
def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/chat")
async def chat_stream(req: ChatRequest, request: Request):
    """Stream a response. Event sequence:
      status {state: "queued"}                 -- only if another request is running
      status {state: "loading", model}         -- only if the model must be loaded
      status {state: "loaded", model, load_seconds, vram_mb, device}
      status {state: "generating", model, mode, prompt_tokens, block_size, truncated,
              prompt_text, seed}               -- prompt_text: exactly what the model receives
      token  {text}                            -- repeated
      done   {finish_reason: "eos"|"length"|"aborted", tokens, tokens_per_sec, ttft_ms, seconds}
      error  {message}                         -- instead of done, on failure
    """
    model_id = _resolve_model(req.model)

    async def events():
        if manager.lock.locked():
            yield sse("status", {"state": "queued", "model": model_id})
        async with manager.lock:
            if manager.loaded_id != model_id:
                yield sse("status", {"state": "loading", "model": model_id})
                try:
                    info = await manager.ensure_loaded(model_id)
                except Exception as e:
                    log.exception("Failed to load %s", model_id)
                    yield sse("error", {"message": f"Failed to load '{model_id}': {e}"})
                    return
                yield sse("status", {"state": "loaded", **(info or manager.last_load or {})})

            model, tokenizer = manager.model, manager.tokenizer
            mode = _prompt_mode(model_id, req.mode)
            text = _format(req.prompt, mode)
            input_ids = tokenizer.encode(text, return_tensors="pt").to(manager.device)
            block_size = model.config.block_size
            yield sse("status", {
                "state": "generating", "model": model_id, "mode": mode,
                "prompt_tokens": input_ids.size(1), "block_size": block_size,
                "prompt_text": text, "seed": req.seed,
                # generate() keeps only the last block_size tokens as context.
                "truncated": input_ids.size(1) > block_size,
            })

            if req.seed is not None:
                torch.manual_seed(req.seed)  # safe: generation is serialized by the lock
            gen = model.generate(input_ids, max_new_tokens=req.max_new_tokens,
                                 temperature=req.temperature, top_k=req.top_k)
            out_ids: list[int] = []
            emitted = ""
            finish = "length"
            ttft_ms = None
            start = time.perf_counter()
            try:
                while True:
                    if await request.is_disconnected():
                        finish = "aborted"
                        break
                    # One generation step in a worker thread, so the event loop
                    # stays responsive; completes even if the client disconnects
                    # mid-step, so the lock is never released while it runs.
                    token = await run_in_thread(next, gen, None)
                    if token is None:
                        break
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - start) * 1000, 1)
                    token_id = token.item()
                    if token_id == tokenizer.eos_token_id:
                        finish = "eos"
                        break
                    out_ids.append(token_id)
                    # Decode the whole output and send only the new suffix, so
                    # multi-byte characters split across tokens arrive intact
                    # (hold back while the tail is an incomplete character).
                    decoded = tokenizer.decode(out_ids)
                    if decoded.endswith("�"):
                        continue
                    if len(decoded) > len(emitted):
                        yield sse("token", {"text": decoded[len(emitted):]})
                        emitted = decoded
                decoded = tokenizer.decode(out_ids)
                if len(decoded) > len(emitted):
                    yield sse("token", {"text": decoded[len(emitted):]})
            except asyncio.CancelledError:  # client disconnected mid-send
                finish = "aborted"
                raise
            except Exception as e:
                log.exception("Generation failed")
                if manager.device == "cuda":
                    torch.cuda.empty_cache()
                yield sse("error", {"message": f"Generation failed: {type(e).__name__}: {e}"})
                return
            finally:
                elapsed = time.perf_counter() - start
                log.info("%s: %d tokens in %.2fs (%s)", model_id, len(out_ids), elapsed, finish)

            yield sse("done", {
                "finish_reason": finish,
                "tokens": len(out_ids),
                "tokens_per_sec": round(len(out_ids) / elapsed, 2) if elapsed > 0 else None,
                "ttft_ms": ttft_ms,
                "seconds": round(elapsed, 3),
            })

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# -----------------------------------------------------------------------------
# The UI is the React app in frontend/ (served by `npm run dev`); this page
# just points there if someone opens the API server in a browser.
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Daytona LLM API</title></head>
<body style="font-family:system-ui,sans-serif;background:#09090b;color:#e4e4e7;display:grid;place-items:center;height:100vh;margin:0">
<div style="max-width:32rem;line-height:1.6">
<h1 style="font-size:1.25rem">Daytona LLM API is running</h1>
<p>The chat interface is the React app in <code>frontend/</code>. Start it with:</p>
<pre style="background:#18181b;padding:.75rem 1rem;border-radius:.5rem">cd frontend
npm install   # first time only
npm run dev</pre>
<p>then open <a style="color:#a78bfa" href="http://localhost:5173">http://localhost:5173</a>.
API endpoints live under <a style="color:#a78bfa" href="/docs">/docs</a>.</p>
</div></body></html>"""
