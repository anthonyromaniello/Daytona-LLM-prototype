"""Backend API contract tests (Phase 0). Run with: python -m pytest tests"""
import asyncio
import json
import time

import httpx
import pytest

INSTRUCT = "instruct-a"
BASE = "pretrained_weights"
LEGACY = "legacy-tiny"


def parse_sse(text):
    events = []
    for block in text.split("\n\n"):
        name, data = None, ""
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data += line[6:]
        if name:
            events.append((name, json.loads(data)))
    return events


def states(events):
    return [d["state"] for name, d in events if name == "status"]


def tokens_text(events):
    return "".join(d["text"] for name, d in events if name == "token")


def chat(base_url, **body):
    r = httpx.post(f"{base_url}/api/chat", json={"prompt": "Hello", **body}, timeout=60)
    return r.status_code, (parse_sse(r.text) if r.status_code == 200 else r.json())


@pytest.fixture
def unloaded(server):
    httpx.post(f"{server}/api/models/unload", timeout=30).raise_for_status()
    return server


def test_list_models(server):
    data = httpx.get(f"{server}/api/models").json()
    models = {m["id"]: m for m in data["models"]}
    assert set(models) == {INSTRUCT, BASE, LEGACY, "broken"}
    assert models["broken"]["error"] and models["broken"]["meta"] is None
    assert models[BASE]["meta"]["prompt_mode"] == "raw"
    assert models[BASE]["meta"]["best_val_loss"] is None  # inf sanitized
    assert models[LEGACY]["meta"]["preset"] == "tiny"
    assert models[INSTRUCT]["meta"]["steps"] == 10


def test_default_prefers_instruct_over_newer_base(unloaded):
    data = httpx.get(f"{unloaded}/api/models").json()
    # pretrained_weights is the newest file, but base models aren't defaulted to.
    assert data["default"] == INSTRUCT


def test_chat_auto_loads_then_reuses(unloaded):
    code, events = chat(unloaded, model=INSTRUCT, max_new_tokens=10)
    assert code == 200
    assert states(events) == ["loading", "loaded", "generating"]
    loaded = next(d for n, d in events if n == "status" and d["state"] == "loaded")
    assert loaded["model"] == INSTRUCT and "load_seconds" in loaded
    done = [d for n, d in events if n == "done"]
    assert done and done[0]["finish_reason"] in ("eos", "length")

    code, events = chat(unloaded, model=INSTRUCT, max_new_tokens=3)
    assert states(events) == ["generating"]


def test_switch_uses_model_prompt_mode(unloaded):
    chat(unloaded, model=INSTRUCT, max_new_tokens=1)
    code, events = chat(unloaded, model=BASE, prompt="abc", max_new_tokens=3)
    assert states(events) == ["loading", "loaded", "generating"]
    gen = next(d for n, d in events if n == "status" and d["state"] == "generating")
    assert gen["mode"] == "raw" and gen["prompt_tokens"] == 3
    data = httpx.get(f"{unloaded}/api/models").json()
    assert data["loaded"] == BASE
    assert sum(m["loaded"] for m in data["models"]) == 1


def test_mode_override_and_truncation_flag(server):
    code, events = chat(server, model=INSTRUCT, mode="instruct", max_new_tokens=1)
    gen = next(d for n, d in events if n == "status" and d["state"] == "generating")
    # The Alpaca template alone exceeds this model's 64-token context.
    assert gen["mode"] == "instruct" and gen["truncated"] is True


def test_seed_is_reproducible(server):
    body = dict(model=BASE, max_new_tokens=30, seed=42, temperature=1.0)
    _, a = chat(server, **body)
    _, b = chat(server, **body)
    assert tokens_text(a) == tokens_text(b)


@pytest.mark.parametrize("body,status", [
    ({"model": "nope"}, 404),
    ({"model": "broken"}, 422),
    ({"temperature": 0}, 422),
    ({"prompt": ""}, 422),
])
def test_request_errors(server, body, status):
    code, _ = chat(server, **body)
    assert code == status


def test_preload_and_unload(unloaded):
    r = httpx.post(f"{unloaded}/api/models/load", json={"model": INSTRUCT}, timeout=30).json()
    assert r["model"] == INSTRUCT and r["already_loaded"] is False
    r = httpx.post(f"{unloaded}/api/models/load", json={"model": INSTRUCT}, timeout=30).json()
    assert r["already_loaded"] is True
    r = httpx.post(f"{unloaded}/api/models/unload", timeout=30).json()
    assert r["loaded"] is None


def test_rescan(server):
    r = httpx.post(f"{server}/api/models/rescan", timeout=30)
    assert r.status_code == 200 and len(r.json()["models"]) == 4


def test_legacy_bare_state_dict_generates(server):
    code, events = chat(server, model=LEGACY, max_new_tokens=5)
    assert any(n == "done" for n, _ in events)


def test_concurrency_queueing_and_abort(server):
    async def run():
        async with httpx.AsyncClient(timeout=120) as client:
            body = {"prompt": "x", "model": BASE, "max_new_tokens": 400}

            async def one():
                r = await client.post(f"{server}/api/chat", json=body)
                return parse_sse(r.text)

            first = asyncio.create_task(one())
            await asyncio.sleep(0.2)
            second = asyncio.create_task(one())
            start = time.perf_counter()
            await client.get(f"{server}/api/models")
            latency = time.perf_counter() - start
            a, b = await asyncio.gather(first, second)
            assert latency < 0.5, "event loop blocked during generation"
            assert states(b)[0] == "queued"
            assert all(any(n == "done" for n, _ in x) for x in (a, b))

            # Disconnect after a few tokens; the lock must be released promptly.
            async with client.stream("POST", f"{server}/api/chat",
                                     json={**body, "max_new_tokens": 4096}) as r:
                seen = 0
                async for line in r.aiter_lines():
                    if line.startswith("event: token"):
                        seen += 1
                        if seen >= 3:
                            break
            start = time.perf_counter()
            r = await client.post(f"{server}/api/chat", json={**body, "max_new_tokens": 2})
            assert time.perf_counter() - start < 2
            assert any(n == "done" for n, _ in parse_sse(r.text))

    asyncio.run(run())


def test_root_points_to_frontend(server):
    r = httpx.get(f"{server}/")
    assert r.status_code == 200 and "npm run dev" in r.text


def test_abort_during_load_holds_lock_until_load_finishes(unloaded, monkeypatch):
    """Disconnecting while a model loads must not release the lock early:
    otherwise the next request starts a second, concurrent load."""
    import model_manager
    monkeypatch.setattr(model_manager, "DEV_LOAD_DELAY_SECONDS", 1.0)

    async def run():
        async with httpx.AsyncClient(timeout=60) as client:
            body = {"prompt": "x", "model": INSTRUCT, "max_new_tokens": 1}
            async with client.stream("POST", f"{unloaded}/api/chat", json=body) as r:
                async for line in r.aiter_lines():
                    if '"loading"' in line:
                        break  # disconnect mid-load
            await asyncio.sleep(0.2)  # let the server notice the disconnect
            r = await client.post(f"{unloaded}/api/chat", json=body)
            return parse_sse(r.text)

    events = asyncio.run(run())
    # The abandoned load completed under the lock, so this request finds the
    # model already resident instead of loading it again.
    assert "loading" not in states(events)
    assert any(n == "done" for n, _ in events)


def test_models_response_includes_generation_limits(server):
    gen = httpx.get(f"{server}/api/models").json()["generation"]
    assert gen["defaults"] == {"max_new_tokens": 100, "temperature": 0.7, "top_k": 40}
    assert gen["limits"]["max_new_tokens"] == 4096


def test_generating_event_reports_exact_prompt_and_seed(server):
    _, events = chat(server, model=BASE, prompt="abc", max_new_tokens=1, seed=7)
    gen = next(d for n, d in events if n == "status" and d["state"] == "generating")
    assert gen["prompt_text"] == "abc" and gen["seed"] == 7


@pytest.mark.parametrize("mode,expect_template", [(None, True), ("raw", False)])
def test_prompt_preview(server, mode, expect_template):
    body = {"prompt": "Name three colors", "model": INSTRUCT, **({"mode": mode} if mode else {})}
    r = httpx.post(f"{server}/api/prompt/preview", json=body).json()
    assert r["mode"] == (mode or "instruct")
    assert ("### Instruction:" in r["text"]) is expect_template
    assert r["tokens"] == len(r["text"].encode())  # stub tokenizer: one token per byte
    assert r["block_size"] == 64
    assert r["dropped_tokens"] == max(0, r["tokens"] - 64)


@pytest.mark.parametrize("model,status", [("nope", 404), ("broken", 422)])
def test_prompt_preview_errors(server, model, status):
    assert httpx.post(f"{server}/api/prompt/preview", json={"prompt": "x", "model": model}).status_code == status


def test_seed_out_of_range_rejected(server):
    code, _ = chat(server, seed=-1)
    assert code == 422
