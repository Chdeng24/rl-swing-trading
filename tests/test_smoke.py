"""Smoke test: every package imports, fixtures validate, one cached LLM call and one embedding work."""
from __future__ import annotations

import importlib
import json

import pytest

from common import llm
from common.config import settings

PACKAGES = ["common", "common.config", "common.schemas", "common.io", "common.llm",
            "ingest", "market", "sim", "rl", "agents", "eval", "fixtures.make_fixtures"]


@pytest.mark.parametrize("mod", PACKAGES)
def test_imports(mod):
    importlib.import_module(mod)


def test_fixtures_cover_spec(setups, rules, contexts, sim_trades, raw_posts):
    tickers = {s.ticker for s in setups}
    assert {"INTC", "DRAM", "AMZN", "SPCX"} <= tickers
    assert any(s.bias == "short" for s in setups)
    ids = {s.setup_id for s in setups}
    for rows in (rules, contexts, sim_trades):
        assert {r.setup_id for r in rows} == ids
    assert {t.exit_reason for t in sim_trades} == {"target", "not_filled", "max_hold", "stop"}
    assert any(t.gap_fill for t in sim_trades)
    assert len(raw_posts) == 1 and all(s.raw_block in raw_posts[0].text for s in setups)


def test_skip_existing(tmp_path, setups):
    from common.io import append_jsonl, skip_existing
    out = tmp_path / "out.jsonl"
    append_jsonl(out, setups[:2])
    assert [s.setup_id for s in skip_existing(setups, out, "setup_id")] == [s.setup_id for s in setups[2:]]


TOOLS = [{"type": "function", "function": {
    "name": "get_prior_levels",
    "description": "Prior-day close/high/low and ATR for a ticker as of a timestamp.",
    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
                   "required": ["ticker", "as_of"]}}}]


@pytest.mark.live
def test_llm_tool_call_is_cached(needs_nvidia, monkeypatch):
    msgs = [{"role": "system", "content": "Use tools when you need price data."},
            {"role": "user", "content": "Get the prior levels for INTC as of 2026-10-19T12:03:00Z."}]
    first = llm.chat_sync(msgs, tools=TOOLS)
    tc = first["tool_calls"][0]["function"]
    assert tc["name"] == "get_prior_levels" and json.loads(tc["arguments"])["ticker"] == "INTC"

    async def boom(**_):
        raise AssertionError("second call should come from the disk cache")
    monkeypatch.setattr(llm, "_create_chat", boom)
    assert llm.chat_sync(msgs, tools=TOOLS) == first


@pytest.mark.live
def test_embed(needs_nvidia):
    vecs = llm.embed_sync(["$INTC — 91–92 LONG AREA"], input_type="passage")
    assert len(vecs) == 1 and len(vecs[0]) == settings.nvidia_embed_dim
