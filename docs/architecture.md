# Architecture: where the features live

A map of the functions that drive the chat interface and its API, so new features can be traced and
extended. Functions are named rather than given line numbers, which go stale; search for the name in the
file.

**Current as of:** Phase 4 (see [frontend-plan.md](./frontend-plan.md)). Update this file when a phase
changes the request path or adds a feature.

## The spine: one chat request end to end

Nearly every feature (chat, Stop, Reproduce, Compare) runs through the same path:

```
Browser                                                    Server
───────                                                    ──────
settings/settings.ts  buildRequest()     settings + seed → request
        │
api/chat.ts           streamChat()       POST /api/chat ──▶ app.py  chat_stream()
        │                                                     │  waits for ModelManager.lock
        │                                                     │  model_manager.py  ensure_loaded() → _load_sync()
        │                                                     │  _format(): Alpaca template or raw
        │                                                     │  run_in_thread(next, gen): one token per step
api/sse.ts            SSEParser.push()   ◀── event stream ────┘  (status … token … done | error)
        │
chat/reply.ts         applyEvent()       event → Reply state
        │
components/ChatView.tsx · CompareView.tsx   render the Reply
```

Frontend paths are relative to [`frontend/src/`](../frontend/src).

| Function | File | Role |
|---|---|---|
| `chat_stream()` | [app.py](../app.py) | The only generation endpoint: queueing, auto-load, prompt template, token loop, stop on disconnect, stats. |
| `ModelManager._load_sync()` | [model_manager.py](../model_manager.py) | The only place a model is loaded: gets the tokenizer, unloads the current model, loads the new one. |
| `run_in_thread()` | [model_manager.py](../model_manager.py) | Runs blocking work (loads, generation steps) off the event loop, and makes it *finish* before the lock is released, even if the client disconnects. |
| `ModelManager._tokenizer_for()` | [model_manager.py](../model_manager.py) | Dummy checkpoints → offline `DevTokenizer`; trained ones → GPT-2's (Hugging Face). A failed GPT-2 fetch fails fast for 60 s. |
| `streamChat()` | `api/chat.ts` | The only client for `/api/chat`: typed events; cancelling the HTTP stream is what makes Stop reach the server. |
| `SSEParser` | `api/sse.ts` | Buffers network chunks into complete server-sent events. |
| `applyEvent()` | `chat/reply.ts` | The only place stream events become reply state (status, text, stats, exact prompt). Chat and Compare both use it. |
| `buildRequest()` | `settings/settings.ts` | Settings → request body; always includes a seed, which is what makes Reproduce possible. |
| `onChatEvent()` | `App.tsx` | Mirrors stream events into the activity banner, for Chat and Compare. |

## Feature map

| Feature | Key functions (in call order) |
|---|---|
| Model list and metadata | `read_meta()` ([checkpoints.py](../checkpoints.py); JSON sidecar, or inferred for older checkpoints) → `ModelManager.rescan()` → `ModelManager.describe()` → `_describe()` (app.py) → `useModels().refresh()` (`hooks/useModels.ts`, checks every 4 s) |
| Picking a model / preload | `selectModel()` → `preload()` (`App.tsx`) → `load_model()` (app.py) → `ModelManager.ensure_loaded()` |
| Loading banner | `onChatEvent()` / `preload()` (`App.tsx`) → `ActivityBanner` (`components/ActivityBanner.tsx`) |
| Chat, Stop, Regenerate, Reproduce | `hooks/useChat.ts`: `run()` streams one turn; `send()` adds a turn (Reproduce re-sends the stored `reply.request`); `regenerate()` replaces a reply; `stop()` aborts |
| Settings panel | `sanitize()` / `loadSettings()` / `saveSettings()` (`settings/settings.ts`) via `useSettings()` (`hooks/useSettings.ts`); limits come from `GENERATION` in app.py; UI in `components/SettingsPanel.tsx` |
| Reply details / exact prompt | `ReplyDetails` (`components/ReplyDetails.tsx`) shows `reply.request`, `reply.stats`, `reply.promptText`; the prompt text and seed arrive in `chat_stream()`'s `generating` event |
| Prompt inspector | `PromptInspector` (`components/PromptInspector.tsx`, updates as you type) → `previewPrompt()` (`api/prompt.ts`) → `preview_prompt()` (app.py; tokenizer only, no model load) |
| Compare | `useCompare().start()` (`hooks/useCompare.ts`) is the engine: loops over `buildPlan()` (`compare/plan.ts`; each model runs all prompts before the next loads), calling `streamChat()` + `applyEvent()` per cell with one shared seed |
| Prompt suites | `upsertSuite()`, `loadSuites()` / `saveSuites()`, `loadDraft()` / `saveDraft()` (`compare/suites.ts`; browser localStorage) |
| Dummy models | `create()` / `clean()` ([scripts/make_dummy_models.py](../scripts/make_dummy_models.py)) and `DevTokenizer` ([dev_tokenizer.py](../dev_tokenizer.py)) |
| Checkpoint metadata (training side) | `build_meta()` / `write_sidecar()` ([checkpoints.py](../checkpoints.py)), called at the end of `train.py` and on each save in `pretrain.py` |

## Server-side rules

- **One model in memory, one user of it at a time.** Everything that touches the model (load, unload,
  generate) holds `manager.lock`. Requests that arrive while it's held wait, and the chat stream reports
  `queued`.
- **Blocking work goes through `run_in_thread()`,** never plain `asyncio.to_thread()`. Otherwise a
  disconnect can release the lock while a load or generation step is still running
  (see `test_abort_during_load_holds_lock_until_load_finishes`).
- **Endpoints that only need a tokenizer** (e.g. `preview_prompt()`) call `ModelManager.tokenizer_for()` and
  don't take the lock, so they never wait for a running generation.

## Adding things

| To add… | Touch |
|---|---|
| A generation setting | `ChatRequest` (+ `GENERATION` limits) in app.py → `ChatRequest` type (`api/types.ts`) → `GenerationSettings`, `sanitize()`, `buildRequest()` (`settings/settings.ts`) → a field in `SettingsPanel.tsx` |
| Information about a reply | an event in `chat_stream()` → `ChatEvent` (`api/types.ts`) → `Reply` + `applyEvent()` (`chat/reply.ts`) → display in `ReplyDetails.tsx`. Chat and Compare both get it. |
| An API endpoint | app.py (validate with a Pydantic model; use `_resolve_model()` for model ids) → a function in `api/*.ts` using `requestJson()` → a test in `tests/test_api.py` |
| Anything touching the model | go through `ModelManager`, under `manager.lock`, with `run_in_thread()` |

`App.tsx` only wires things together. Feature logic lives in `hooks/` and in the plain, unit-tested modules
(`chat/`, `settings/`, `compare/`, `api/`).

## Tests

| Suite | Covers |
|---|---|
| `tests/test_api.py` (pytest) | The API contract against a real uvicorn server: loading, switching, streaming, queueing, aborts, preview, errors |
| `tests/test_model_manager.py` (pytest) | Tokenizer selection and the offline/fail-fast behavior |
| `frontend/src/**/*.test.ts` (Vitest) | SSE parsing, the chat client, `applyEvent()`, settings, compare plan and suites, formatting |
