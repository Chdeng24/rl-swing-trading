"""common.llm.chat falls back to the next model after CAP_STRIKES consecutive 429s and benches the capped one."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError, RateLimitError

from common import llm


def _429():
    req = httpx.Request("POST", "https://x/v1/chat/completions")
    return RateLimitError("429", response=httpx.Response(429, request=req), body=None)


@pytest.fixture(autouse=True)
def restore_settings():
    # settings is a frozen dataclass shared by every test; put back what these tests override.
    saved = (llm.settings.nvidia_model, llm.settings.llm_fallback_models, llm.settings.llm_pool)
    yield
    object.__setattr__(llm.settings, "nvidia_model", saved[0])
    object.__setattr__(llm.settings, "llm_fallback_models", saved[1])
    object.__setattr__(llm.settings, "llm_pool", saved[2])


def test_fallback_after_strikes(monkeypatch):
    object.__setattr__(llm.settings, "llm_pool", [])
    object.__setattr__(llm.settings, "nvidia_model", "a")
    object.__setattr__(llm.settings, "llm_fallback_models", ["b", "c"])
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    seen = []

    async def fake_create(**kw):
        seen.append(kw["model"])
        if kw["model"] == "a":
            raise _429()
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    out = asyncio.run(llm.chat([{"role": "user", "content": "hi"}], use_cache=False))
    assert out["content"] == "ok" and out["model"] == "b"
    assert seen == ["a"] * llm.CAP_STRIKES + ["b"]
    assert "a" in llm._benched
    # The benched model is skipped on the next call.
    seen.clear()
    asyncio.run(llm.chat([{"role": "user", "content": "again"}], use_cache=False))
    assert seen == ["b"]


def test_explicit_model_is_not_rotated(monkeypatch):
    object.__setattr__(llm.settings, "llm_pool", ["b"])
    object.__setattr__(llm.settings, "llm_fallback_models", ["b"])
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    seen = []

    async def fake_create(**kw):
        seen.append(kw["model"])
        raise _429()

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    try:
        asyncio.run(llm.chat([{"role": "user", "content": "x"}], model="a", use_cache=False))
    except RateLimitError:
        pass
    assert set(seen) == {"a"} and len(seen) == llm.CAP_ROUNDS


def test_pool_spreads_load_and_skips_benched(monkeypatch):
    object.__setattr__(llm.settings, "llm_pool", ["p1", "p2", "p3"])
    object.__setattr__(llm.settings, "llm_fallback_models", ["f"])
    monkeypatch.setattr(llm, "_benched", {})
    monkeypatch.setattr(llm, "_inflight", {"p1": 2, "p2": 0, "p3": 1})
    assert llm._pick("p1") == "p2"
    llm._benched["p2"] = llm.time.monotonic() + 60
    assert llm._pick("p1") == "p3"
    llm._benched.update({"p1": 1e18, "p3": 1e18})
    assert llm._pick("p1") == "f"  # whole pool benched -> fallback chain


def test_429_backs_off_and_success_speeds_up(monkeypatch):
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    monkeypatch.setattr(llm, "_interval", {})
    g0 = llm._gap("m")
    b1, b2 = llm._on_429("m"), llm._on_429("m")
    assert b2 == 2 * b1 and llm._gap("m") == g0 * 1.5 * 1.5
    assert llm._benched["m"] > llm.time.monotonic()
    llm._on_ok("m")
    assert llm._strikes["m"] == 0 and llm._gap("m") < g0 * 2.25
    for _ in range(500):
        llm._on_ok("m")
    assert llm._gap("m") == llm.MIN_GAP_S  # never faster than 2x LLM_RPM


def test_timeout_and_503_rotate_but_404_benches_long(monkeypatch):
    object.__setattr__(llm.settings, "llm_pool", ["slow", "fast"])
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    monkeypatch.setattr(llm, "_latency", {"slow": 1.0, "fast": 2.0})  # 'slow' looks faster at first
    req = httpx.Request("POST", "https://x/v1/chat/completions")
    errors = iter([llm.APITimeoutError(request=req),
                   llm.APIStatusError("503", response=httpx.Response(503, request=req), body=None)])
    seen = []

    async def fake_create(**kw):
        seen.append(kw["model"])
        if kw["model"] == "slow":
            raise next(errors)
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    out = asyncio.run(llm.chat([{"role": "user", "content": "t"}], use_cache=False))
    assert seen == ["slow", "fast"] and out["model"] == "fast"
    assert llm._latency["slow"] > 1.0  # the timeout raised its latency estimate
    assert "slow" in llm._benched


def test_tool_shape_400_rotates(monkeypatch):
    # llama-3.2 rejects a history whose assistant message holds several tool_calls: switch models, don't fail.
    object.__setattr__(llm.settings, "llm_pool", ["a", "b"])
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    seen = []

    async def fake_create(**kw):
        seen.append(kw["model"])
        if kw["model"] == "a":
            req = httpx.Request("POST", "https://x/v1/chat/completions")
            raise BadRequestError(
                "This model only supports single tool-calls at once",
                response=httpx.Response(400, request=req), body=None,
            )
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    out = asyncio.run(llm.chat([{"role": "user", "content": "x"}], use_cache=False))
    assert out["model"] == "b" and llm._benched["a"] > llm.time.monotonic() + 3000


def test_empty_choices_rotates(monkeypatch):
    # OpenRouter can return 200 with choices=None: treat it like a 5xx and switch models.
    object.__setattr__(llm.settings, "llm_pool", ["a", "b"])
    monkeypatch.setattr(llm, "_strikes", {})
    monkeypatch.setattr(llm, "_benched", {})
    seen = []

    async def fake_create(**kw):
        seen.append(kw["model"])
        if kw["model"] == "a":
            return SimpleNamespace(choices=None)
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    out = asyncio.run(llm.chat([{"role": "user", "content": "x"}], use_cache=False))
    assert out["model"] == "b" and seen[0] == "a"


def test_cache_hit_from_dropped_model_is_ignored(monkeypatch):
    object.__setattr__(llm.settings, "llm_pool", ["b"])
    object.__setattr__(llm.settings, "llm_fallback_models", [])
    object.__setattr__(llm.settings, "nvidia_model", "b")
    monkeypatch.setattr(llm, "_cache_get", lambda k: {"content": "stale", "tool_calls": [], "model": "gone"})
    monkeypatch.setattr(llm, "_cache_put", lambda k, v: None)

    async def fake_create(**kw):
        msg = SimpleNamespace(content="fresh", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(llm, "_create_chat", fake_create)
    assert asyncio.run(llm.chat([{"role": "user", "content": "x"}]))["content"] == "fresh"
    # a pinned call still trusts its cache
    assert asyncio.run(llm.chat([{"role": "user", "content": "x"}], model="gone"))["content"] == "stale"
