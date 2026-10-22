"""Model rotation in the context agent: a capped model (429) or a missing one (404) is retired and the
setup continues on the next model in the pool."""
from __future__ import annotations

import asyncio

import httpx
import pytest
from openai import NotFoundError, RateLimitError

from agents import context as ctx


def _err(cls, code):
    req = httpx.Request("POST", "https://x/v1/chat/completions")
    return cls("capped", response=httpx.Response(code, request=req), body=None)


def test_pool_rotates_on_429_and_404(monkeypatch):
    calls = []

    async def fake_chat(messages, tools=None, model=None, **_):
        calls.append(model)
        if model == "a":
            raise _err(RateLimitError, 429)
        if model == "b":
            raise _err(NotFoundError, 404)
        return {"role": "assistant", "content": "ok", "tool_calls": []}

    monkeypatch.setattr(ctx, "chat", fake_chat)
    pool = ctx.ModelPool(["a", "b", "c"])
    r, model = asyncio.run(pool.chat([], None))
    assert model == "c" and calls == ["a", "b", "c"]
    asyncio.run(pool.chat([], None))
    assert calls[-1] == "c"  # retired models are not retried


def test_pool_exhausted(monkeypatch):
    async def fake_chat(messages, tools=None, model=None, **_):
        raise _err(RateLimitError, 429)

    monkeypatch.setattr(ctx, "chat", fake_chat)
    with pytest.raises(RuntimeError, match="all models in the pool"):
        asyncio.run(ctx.ModelPool(["a", "b"]).chat([], None))
