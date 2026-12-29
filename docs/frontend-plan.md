# React Chat Interface — Implementation Plan

Developer-focused chat interface for inspecting, switching between, and comparing
trained models. **Functionality first**; packaging and polish are deferred.

Replaces the inline HTML returned by `serve_ui()` in `app.py`.

## Status

| Phase | State |
|---|---|
| 0 – 4 | ✅ *Now* parts done. *Later* parts wait for trained models and the GPU machine (checklist at the end). |
| 5 – 6 | ⏸ **On hold.** They are mostly backend work and depend on decisions that shouldn't be made with dummy models: proper (server-side) storage and the real Hugging Face GPT-2 tokenizer. See each phase. |

How the code is organised, and which functions drive each feature: [architecture.md](./architecture.md).

## Decisions

| Topic | Decision |
|---|---|
| Audience | Developers only; not shipped yet. Run via `uvicorn --reload` + `npm run dev` (Vite proxies `/api` → `127.0.0.1:8000`). |
| Checkpoint location | **All models live in `models/`.** Nothing is discovered from the project root. |
| Switching | **Auto-load.** A chat request for a model that isn't loaded triggers a load instead of an error; the stream reports loading status so the UI can display it. No 409s. |
| Residency | **One model in memory at a time.** Switching unloads the current model (free + `torch.cuda.empty_cache()`) before loading the next. |
| Frontend stack | Vite + React + TypeScript + Tailwind, in `frontend/`. |

## Working constraints (as of 2026-12-28)

The GPU machine is busy training, so there are no trained models to test against yet. Work is split into:

- **Now:** anything that can be built and verified on a CPU-only dev machine using *dummy checkpoints*
  (random weights, real architecture, offline stand-in tokenizer — see Phase 0.5). Output is gibberish, but every
  code path — listing, loading, switching, streaming, stopping, stats — behaves as it will with real models.
- **Later:** anything whose correctness depends on real trained weights (output quality, sensible defaults)
  or on the GPU (VRAM, load times of large presets, CUDA-specific behavior).

Each phase below lists its **Now** and **Later** parts. All *Now* work across phases can proceed
before any *Later* item; the *Later* items are collected in a single checklist at the end.

> ⚠️ **Don't update the code on the training machine mid-run.** The running process keeps the old code
> in memory and is unaffected, but the new `train.py`/`pretrain.py` look in `models/`. If the new
> `train.py` runs before `pretrained_weights.pth` is moved into `models/`, it will **silently train the
> tiny model from scratch** instead of fine-tuning. Let the current run finish, move its output into
> `models/`, then update the code.

## Known issues in the current code this plan addresses

- `train.py` always writes `gpt3_trained_weights.pth`, so each run overwrites the previous one.
- Checkpoints only contain `{"model", "config"}`: no metadata to show in a model picker.
- `pretrained_weights.pth` is a base model (not instruction-tuned) and also contains optimizer state.
- `app.py` loads the model at import time and crashes if the file is missing.
- Generation runs synchronously on the event loop, blocking the server for every token.
- Client disconnects are ignored, so a "Stop" button can't stop GPU work.
- The inline client's SSE parsing breaks when an event is split across network chunks.
- User text is inserted via `innerHTML` (self-XSS).
- Unused `AdamW` optimizer in `app.py`.

---

## Phase 0 — Model registry & backend API  ✅ Done (2026-12-28)

Implemented in `checkpoints.py`, `model_manager.py`, `app.py`, plus path/metadata changes in
`train.py`, `pretrain.py`, `textGenTest.py`, `model.py`. Notes from implementation:
- `model` is optional in `/api/chat`: defaults to the loaded model, else the newest checkpoint, preferring
  `instruct` models over base models. Unknown ids → 404, unreadable checkpoints → 422 (listed with an `error`).
- Checkpoints are memory-mapped on load (falling back for pre-zipfile files), so the optimizer state in
  `pretrained_weights.pth` is never read.
- A `done` event with `finish_reason: "aborted"` can't reach a client that has disconnected; aborts are
  logged server-side.
- Tokens are decoded incrementally (whole output re-decoded, new suffix sent), so multi-byte characters
  split across tokens arrive intact.
- Non-finite floats (e.g. `best_val_loss = inf` before the first eval) are stored as `null`.
- The inline page in `serve_ui()` was updated to the new event format as a stopgap until Phase 2.
- Verified on CPU with small random-weight checkpoints and a stand-in byte tokenizer (Hugging Face was
  unreachable): auto-load/switch events, no reload for the resident model, raw/instruct mode selection,
  seed reproducibility, 404/422/validation errors, preload/unload, queueing of concurrent requests,
  event-loop responsiveness during generation, and abort-on-disconnect. **Not yet verified on a GPU or with
  real trained weights** (`vram_mb` reporting and CUDA unload are untested).

### Checkpoint layout (`models/`)
- `pretrain.py`: `CHECKPOINT_PATH = "models/pretrained_weights.pth"`.
- `train.py`: reads the pretrained checkpoint from `models/pretrained_weights.pth`; saves each run to
  `models/<RUN_NAME>.pth` (default `RUN_NAME` = timestamp, e.g. `alpaca-2026-12-28-1430`).
- `textGenTest.py`: takes an optional model path argument (default: most recently modified checkpoint in `models/`).
- Existing root-level `.pth` files are **not** moved automatically; README documents moving them once.
- `models/` ignored by git (`*.pth` is already ignored; add the folder for sidecar files).

### Checkpoint metadata
- New checkpoints include a `meta` dict: `created_at`, `base_checkpoint`, `preset`, `param_count`,
  `data_fraction`, `steps`, `final_loss`, `prompt_mode` (`"instruct"` | `"raw"`).
- A `<name>.json` sidecar with the same `meta` is written alongside, so listing models never has to
  read weight files.
- Legacy checkpoints (no `meta` / bare state dict) get best-effort metadata: architecture inferred from
  `config` or the `tiny` fallback, `prompt_mode` = `raw` for `pretrained_weights`, `instruct` otherwise.

### `ModelManager` (new module, e.g. `model_manager.py`)
- Scans `models/*.pth` → registry of `{id, path, meta}`.
- Holds at most one loaded model. `ensure_loaded(id)` unloads the current model, loads the requested one,
  and records load time + VRAM used.
- One `asyncio.Lock` guards both loading and generation: a model can't be swapped mid-generation, and
  concurrent requests queue.
- Loading/generation run in a worker thread so the event loop stays responsive.
- Server starts with no model loaded (no crash if `models/` is empty).

### Endpoints
| Endpoint | Purpose |
|---|---|
| `GET /api/models` | List models with metadata + which one is loaded (and whether a load is in progress). |
| `POST /api/models/load {id}` | Optional preload (e.g. when the user picks a model in the dropdown). Same auto-load path as chat. |
| `POST /api/models/unload` | Free the current model. |
| `POST /api/models/rescan` | Pick up new checkpoints without restarting. |
| `POST /api/chat` | `{model, prompt, mode?, max_new_tokens?, temperature?, top_k?, seed?}` validated with Pydantic. |

### `/api/chat` SSE event stream
Events, in order:
1. `status` `{state: "queued"}` — only if another request holds the lock.
2. `status` `{state: "loading", model}` — only if the model must be (re)loaded.
3. `status` `{state: "loaded", model, load_seconds, vram_mb}` — after an auto-load.
4. `status` `{state: "generating", prompt_tokens}`
5. `token` `{text}` — repeated.
6. `done` `{finish_reason: "eos" | "length" | "aborted", tokens, tokens_per_sec, ttft_ms}`
   or `error` `{message}` (e.g. unknown model id, load failure, OOM).

Generation checks `request.is_disconnected()` each token and stops when the client goes away.

**Done when:** with `curl -N` you can list models, chat with model A, chat with model B (seeing
`loading` → `loaded` status events), and abort mid-stream and see generation stop.

---

## Phase 0.5 — Dev fixtures (Now)  ✅ Done (2026-12-28)
Enables all other *Now* work without trained models. Implemented as planned: `scripts/make_dummy_models.py`
(`dummy-tiny-instruct`, `dummy-tiny-base`, `dummy-small-instruct`; `--force`, `--clean`),
`DEV_LOAD_DELAY_SECONDS`, and `tests/` (14 pytest tests, run a real uvicorn server on a free port;
`requirements-dev.txt`).
- `scripts/make_dummy_models.py`: writes 2–3 random-weight checkpoints to `models/` through the real
  `build_meta`/`write_sidecar` path — e.g. a `tiny` instruct model and a small `raw` base model — with
  `"dummy": true` in their metadata so the UI can badge them and they're easy to delete.
  Uses the real GPT-2 vocabulary (50257), so the real tokenizer works; `tiny` generates quickly on CPU.
- Optional `DEV_LOAD_DELAY_SECONDS` env var in `ModelManager`: sleeps before loading, so the loading
  banner and queueing can be exercised (CPU loads of tiny models take ~0.2 s — too fast to see).
- Port the Phase 0 API test script into the repo (`tests/test_api.py`, pytest + httpx, stub tokenizer)
  so the backend contract stays checked while the frontend is built.

**Done when:** on the dev machine, `uvicorn app:app --reload` + the existing inline page can chat with
and switch between the dummy models.

## Phase 1 — React scaffold  ✅ Done (2026-12-28)
Notes from implementation:
- The current Vite template ships **oxlint** rather than ESLint; kept it (`npm run lint`).
- Besides the scaffold, the shell is a usable **model browser**: sidebar model list (status dot for
  loaded/loading/unreadable, mode/size/dummy/legacy badges, default-model marker, rescan), a details view
  (architecture, training metadata, raw JSON), a backend status pill, and states for API offline /
  connection lost / empty `models/`. The list polls `GET /api/models` every 4 s (only while the tab is visible).
- The composer is present but disabled until Phase 2.
- `streamChat()` cancels the HTTP stream if the consumer stops iterating early, so breaking out of the loop
  stops generation server-side. Verified: SSE streams through the Vite proxy without buffering.
- 28 Vitest tests (SSE parser incl. splits at every position and CRLF, chat client incl. split multi-byte
  characters, HTTP errors, early cancel; formatting helpers).

**Now — all of it:**
- `npm create vite@latest frontend -- --template react-ts`; Tailwind v4 via Vite plugin; ESLint.
- Vite dev proxy for `/api`.
- Typed API client: `api/models.ts`, `api/chat.ts` (fetch + buffered SSE parser + `AbortSignal`).
- Vitest unit tests for the SSE parser, including events split across chunks.
- `frontend/node_modules` and `frontend/dist` added to `.gitignore`.

**Later:** nothing.

## Phase 2 — Core chat with model switching  ✅ Done (2026-12-28) — *Now* part
Notes from implementation:
- Conversation = list of independent turns (prompt + reply), since the models are single-turn; the composer says so.
- One request at a time: while a reply streams, Send becomes **Stop**. Stop aborts the request; the server stops
  generating (verified: logged as `aborted` after ~15–30 tokens). Stopped replies keep their partial text.
- **Regenerate** (last reply) re-runs the prompt with the *currently selected* model; also added **Copy**,
  **New chat**, and a details drawer (click the model name in the top bar).
- Banner: queued → loading (with elapsed timer) → "Loaded X in N s · VRAM" (fades after 4 s); load errors stay
  until dismissed. Both chat auto-loads and sidebar preloads drive it; only the latest preload updates it.
- Replies show finish notes: stopped, hit the max token limit, prompt truncated to the context window, plus
  token count and tok/s (full stats are Phase 3).
- Backend: `GET /` now just points to the React app. **Bug fixed:** a request cancelled *while its model was
  loading* released the lock while the load kept running, so the next request could start a second load
  concurrently. `run_in_thread` (model_manager.py) now completes load/unload/generation steps inside an anyio
  shielded scope; covered by `test_abort_during_load_holds_lock_until_load_finishes` (fails without the fix).
- Tests: 16 pytest, 36 Vitest (reply reducer added), plus a Playwright run against dummy models covering auto-load,
  preload, streaming, stop, regenerate, copy, Shift+Enter, details drawer, unreadable model, unload, new chat.

**Now:**
- Header model selector: name, preset, param count, date, dummy badge; shows loaded state; unload button.
  Selecting a model triggers a preload.
- Loading status banner driven by `status` events ("Loading `alpaca-…`…", then load time/VRAM).
  Also shown when a chat request triggers an auto-load, and "Queued…" when waiting on the lock.
  (Use `DEV_LOAD_DELAY_SECONDS` to see it.)
- Message list, composer (Enter to send, Shift+Enter newline), plain-text rendering.
- Stop (AbortController) and Regenerate.
- Each message tagged with the model that produced it; a divider marks mid-chat model switches.
- Error display for load failures, unreadable checkpoints (422), and empty `models/`.
- **Remove `serve_ui()` and its inline HTML from `app.py`.**

**Later:**
- Check real load times of `gpt2-small`/`rtx3070` checkpoints on the GPU, and that the loading
  banner's messaging fits them (several seconds, not sub-second).
- Check `vram_mb` display and that switching actually frees VRAM (no creep over repeated switches).

### Fix after Phase 2: dummy checkpoints needed Hugging Face
Every load fetched the real GPT-2 tokenizer, so on a machine without Hugging Face access even dummy
checkpoints failed ("We couldn't connect to 'https://huggingface.co'…"). Earlier testing missed this because it
always injected a stand-in tokenizer. Now checkpoints marked `dummy` use `dev_tokenizer.DevTokenizer` (offline);
trained checkpoints still use GPT-2's and fail with an explanation of how to get it. The tokenizer is fetched
*before* unloading the current model, so a failed load leaves it loaded. Verified with the unmodified app and real
`transformers` without Hugging Face access. Known: an offline GPT-2 attempt takes ~47 s to fail (the Hugging Face
client retries) and holds the model lock meanwhile.

## Phase 3 — Developer tooling  ✅ Done (2026-12-28) — *Now* part
Notes from implementation:
- Settings panel (toggle in the top bar, persisted in localStorage, clamped to limits the API publishes in
  `GET /api/models` → `generation`). Seed is "random each time" or "fixed".
- **Every request carries a seed** (the browser picks one in random mode) and each reply stores its exact
  request, so **Reproduce** re-sends it as a new turn with identical output (verified). **Regenerate** uses the
  current model/settings and a new seed. **Copy request as JSON** gives a ready-to-send `/api/chat` body.
- Per-reply **Details**: settings, prompt tokens vs context, tokens, tok/s, time to first token, total time,
  finish reason, model load time; **Exact prompt** tab shows the `prompt_text` now included in the
  `generating` event.
- **Prompt inspector** (composer) uses the new `POST /api/prompt/preview` (tokenizer only, no model load), with a
  context-usage bar and a warning when leading tokens would be dropped.
- Backend: a failed GPT-2 tokenizer load now fails fast for 60 s instead of retrying (~47 s) per request.
- The offline dummy tokenizer now splits text roughly like GPT-2 (~4 chars/token) instead of one token per byte,
  so token counts and truncation warnings for dummies are realistic.

**Now:**
- Settings panel: temperature, top-k, max tokens, seed, instruct/raw mode (default from model `meta`).
- Per-message stats: model, settings, token count, tokens/sec, time to first token, finish reason.
- Prompt inspector: exact formatted prompt and its token count vs the model's `block_size`. Needs a small
  backend addition, e.g. `POST /api/prompt/preview {model, prompt, mode}` → `{text, tokens, block_size}`
  (tokenizer only — no model load required).
- Reproduce: re-run a message with identical seed/settings; copy settings as JSON.

**Later:**
- Tune default temperature/top-k/max tokens against real models (current 0.7 / 40 / 100 are placeholders).
- Confirm instruct-vs-raw defaults make sense for the real base and fine-tuned checkpoints.
- Check tokens/sec and time-to-first-token figures on the GPU are plausible (CPU numbers aren't representative).

## Phase 4 — Compare mode  ✅ Done (2026-12-28) — *Now* part
Notes from implementation:
- **Compare** tab: select models (chips) and prompts (editable list); runs are issued by the frontend as
  sequential `/api/chat` calls (no new backend endpoint). **Model-major order** was chosen now rather than
  later: each model loads once and answers every prompt before the next (verified: loads ≤ number of models).
- One seed shared by every cell (fixed seed, or one random seed per run) and identical settings, so differences
  come from the models. Results grid: prompts × models, per-cell stats and details; columns wrap and scroll
  horizontally beyond the available width.
- A failing cell (e.g. unloadable model) doesn't end the run; **Stop** aborts the current request and marks
  the rest *Skipped*. Chat is disabled while a comparison runs (and vice versa), since both share the model lock.
- Prompt **suites** saved in localStorage (save/load/replace by name/delete); the compare form itself is
  restored after reload.
- With dummy models, one model's outputs for different prompts look alike under a shared seed — random weights
  barely condition on input. Real comparisons need trained checkpoints (Later).
- Tests: 28 pytest, 47 Vitest, and a Playwright run of 17 checks across Phases 3–4 against the real app with
  dummy models (no stand-in tokenizers).

**Now:**
- Send one prompt to N selected models, run sequentially (one model resident), auto-loading each;
  per-model progress (loading → generating → done). Backend: either the frontend issues N `/api/chat`
  calls in sequence (no backend change), or a `/api/compare` stream — start with the former.
- Side-by-side results with Phase 3 stats.
- Saved prompt suites (stored client-side) with one-click run against selected models.

**Later:**
- Measure swap cost with real large checkpoints; if comparing N models × M prompts is dominated by
  reloads, reorder runs model-major (load each model once, run all prompts) — decide with real timings.
- Build the actual prompt suite from what the trained models are asked in practice.

## Phase 5 — Persistence  ⏸ On hold: waits for proper storage
Originally planned as browser-only (`localStorage`). Deferred because it's mostly a backend decision, and a
browser-only version would be thrown away once proper storage exists:
- Saved chats and compare runs are most useful tied to the checkpoints that produced them (ids, metadata, and
  whether the file still exists), which the backend owns.
- The storage design (e.g. SQLite behind new API endpoints: schema for conversations, compare runs and suites;
  export/import) should be settled once, not migrated from `localStorage` later.
- Browser storage already in use stays as-is until then: generation settings, prompt suites and the compare
  form (`settings/settings.ts`, `compare/suites.ts`). Suites should move to the new storage.

**Prerequisites:** choose the storage backend and schema; add storage endpoints + tests to `app.py`.

**Then:** sidebar of saved chats and compare runs (open, rename, delete), export/import JSON with model ids and
settings, migrate suites out of `localStorage`.

## Phase 6 — Multi-turn context (experimental)  ⏸ On hold: waits for the real Hugging Face tokenizer
Deferred because nearly all of it is backend work whose correctness depends on exact GPT-2 token counts:
- Packing prior turns into the prompt and trimming the oldest to fit `block_size - max_new_tokens` must be
  measured in real GPT-2 tokens. The offline dummy tokenizer only approximates them (~4 characters per token).
- It changes the prompt format the models see, which only makes sense to judge with trained checkpoints.

**Prerequisites:** the GPT-2 tokenizer available on the dev machine (downloaded once, or the Hugging Face cache
copied from the training machine), and trained checkpoints in `models/`.

**Then:**
- Backend: pack prior turns, trimming oldest first; unit-test packing/truncation with the real tokenizer.
- UI: context-usage meter and a memory on/off toggle.
- Evaluate whether real models produce anything useful with packed history (likely not without
  multi-turn fine-tuning data — a `train.py` change).

## Deferred
Markdown rendering, visual polish, accessibility, auth, production build serving, Docker/packaging.
(Server-side storage is no longer just deferred: it's the prerequisite for Phase 5.)

---

## Later checklist (needs the GPU machine and trained models)

Do these once the current training run has finished and its checkpoints are in `models/`:

1. **Migrate checkpoints:** move `pretrained_weights.pth` (and any `gpt3_trained_weights.pth`) into `models/`,
   *then* update the code on the GPU machine (see the warning at the top).
2. **Phase 0 validation on GPU:** `GET /api/models` lists the real checkpoints with sensible inferred metadata;
   load each; `vram_mb` is reported; switching between large presets frees VRAM (watch `nvidia-smi`
   across repeated switches); memory-mapped loading of `pretrained_weights.pth` doesn't read its optimizer state
   (host RAM stays well below checkpoint size).
3. **Real tokenizer:** streamed text, including non-ASCII/emoji, matches `textGenTest.py` output for the same seed.
4. **Phase 2:** loading-banner behavior with multi-second loads.
5. **Phase 3:** tune default generation settings; confirm instruct/raw defaults; sanity-check GPU stats.
6. **Phase 4:** measure swap cost; decide run ordering; write the prompt suite.
7. **Unblock Phase 6:** make the GPT-2 tokenizer available on the dev machine (download once, or copy
   `~/.cache/huggingface` from the training machine); then build and evaluate multi-turn context.
8. **Unblock Phase 5:** choose the storage backend and schema (e.g. SQLite behind API endpoints); then build
   persistence and move prompt suites out of `localStorage`.
9. **Cleanup:** delete the dummy checkpoints from `models/` (`python scripts/make_dummy_models.py --clean`).
