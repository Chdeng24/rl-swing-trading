"""Context agent (SPEC section 9): point-in-time vetting of each setup -> data/context.jsonl.

A real tool-calling loop: the model sees the setup, chooses which tools to call (and in what order), and
decides when it has enough to answer. Hard budget: MAX_TOOL_CALLS tool executions per setup; after that
the tools are withdrawn and the model must answer.

Tools (the model never supplies `as_of`; it is bound to the setup's posted_at, so nothing at or after
the post can leak in):
    get_earnings(ticker)                     -> agents.tools.get_earnings (next date, within hold, EPS surprise)
    get_news(ticker, lookback_hours=48)      -> market.pit.get_news
    get_analyst_trend(ticker)                -> agents.tools.get_analyst_trend
    get_daily_context(ticker)                -> agents.tools.get_daily_context (gap, 5d, ATR, rel vol, SPY)
    find_similar_setups()                    -> agents.embed.find_similar (resolved_at < as_of)

Two flags are also enforced from tool output, because the spec defines them mechanically:
insufficient_history (find_similar_setups count < 5) and earnings_within_hold (next earnings inside the
5-session hold). The model can add any flag; code never removes one.

    python -m agents.context [--posts N] [--limit N] [--out data/context.jsonl]
    python -m agents.context --stats            # summary of an existing output file

Model choice and fallback belong to common.llm (LLM_FALLBACK_MODELS). --models / CONTEXT_MODELS overrides
that with a local pool: a 429 that survives common.llm's retries retires the model and the run continues
on the next. The model(s) behind each assessment are logged to context_models.jsonl next to the output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from openai import APIStatusError, RateLimitError

from agents import tools as pit_tools
from common.config import BARS_DIR, DATA_DIR
from common.io import append_jsonl, existing_ids, read_jsonl, read_models
from common.llm import chat
from common.schemas import ContextAssessment, Flag, Setup
from market import pit
from market.finnhub import FinnhubClient

log = logging.getLogger(__name__)

MAX_TOOL_CALLS = 6
MAX_TURNS = 10  # model turns; a turn may request several tools at once
CONCURRENCY = 4
ATTEMPTS = 3  # per setup per run
# Optional pool for --models / CONTEXT_MODELS (common.llm has its own fallback and is the default). All of
# these answered a tool-calling probe on 2026-10-21; glm-5.3-flash and deepseek-v4.1-flash were capped.
DEFAULT_MODELS = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "z-ai/glm-5.3",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "stepfun-ai/step-5-preview",
]
NEWS_MAX_ITEMS = 10
# Alpaca news covers 2021-2026; Finnhub's free tier only ~the last year, so "finnhub"/"auto" would make
# "no news" mean different things in different years.
NEWS_SOURCE = "alpaca"
NEWS_SUMMARY_CHARS = 160
RATIONALE_MAX_WORDS = 40
# Bump when SYSTEM or the tool set changes; logged per row so a mixed-version output file is detectable.
# v1: one tool per turn in practice (rows kept in data/context_v1_one_tool_per_turn.jsonl).
# v2: the model is told to batch tool requests it already knows it needs.
PROMPT_VERSION = "v2"
ALL_FLAGS: tuple[str, ...] = Flag.__args__  # type: ignore[attr-defined]

TOOLS = [
    {"type": "function", "function": {
        "name": "get_earnings",
        "description": "Next earnings date (from the published calendar, or estimated from the last report + 91 "
                       "days), whether it falls inside the trade's 5-session hold window, and the last EPS "
                       "surprise %.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Defaults to the setup's ticker."}}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Headlines published in the lookback window before the post, newest first. Use it to "
                       "check whether the cited catalyst is real and fresh.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Defaults to the setup's ticker."},
            "lookback_hours": {"type": "integer", "description": "1-168, default 48."}}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_analyst_trend",
        "description": "Latest completed month's analyst buy/hold/sell counts and the change vs the month before.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Defaults to the setup's ticker."}}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_daily_context",
        "description": "Price context as of the post: gap % vs prior close (if the open or a premarket print "
                       "is known), 5-day return, ATR %, prior-day volume vs its 20-day average, SPY 1-day and "
                       "5-day returns.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Defaults to the setup's ticker."}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "find_similar_setups",
        "description": "The 10 most similar past setups from this same feed whose outcomes were known before "
                       "the post: count with an outcome, mean R-multiple, win rate, examples.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]

SYSTEM = f"""You vet a swing-trade setup posted before the US market open. Decide how much conviction the
setup deserves using ONLY what was knowable when it was posted. Do not use your own memory of what happened
after the post date; judge from the tool results.

Trade mechanics (fixed, not your choice): a limit entry at the zone edge, take-profit +1%, stop -5%.
Because the stop is 5x the target, a trade needs a win rate above ~83% to break even, so only setups whose
entry is likely to hold and bounce at least 1% deserve high conviction.

You have tools and a budget of {MAX_TOOL_CALLS} tool calls. Call the ones that matter for this setup; you
do not have to call all of them. When you already know you need several tools, request them together in
one turn rather than one per turn. Stop calling tools once you can judge.

Flags (include each that applies):
- earnings_within_hold: the next earnings report falls inside the 5-session hold window.
- gap_extended: the stock has already gapped hard (roughly >3%, or >1 ATR) or is far from the entry zone,
  so the entry is unlikely to fill or the move is stretched.
- stale_catalyst: the catalyst the post cites is not in the recent news, or is several days old and priced in.
- low_liquidity: thin trading (very low relative volume, tiny share price).
- insufficient_history: fewer than 5 comparable past setups with known outcomes.

Conviction is 0..1: 0.5 = no edge either way, above 0.6 = clear supporting evidence, below 0.4 = clear
problems (e.g. earnings risk, stale or contradicted catalyst, analysts turning negative, a weak market
for a long, poor history of similar setups).

When done, reply with ONLY this JSON object and nothing else:
{{"conviction": <float 0..1>, "flags": [<flag>, ...], "rationale": "<at most {RATIONALE_MAX_WORDS} words>"}}"""


class ModelPool:
    """Ordered chat models shared by all tasks. A model that returns 429 (after common.llm's retries) or
    404 is retired for the rest of the run and every task moves to the next one."""

    def __init__(self, models: list[str]):
        if not models:
            raise ValueError("empty model pool")
        self.models = list(models)
        self.i = 0

    @property
    def current(self) -> str:
        if self.i >= len(self.models):
            raise RuntimeError("all models in the pool are rate limited")
        return self.models[self.i]

    def retire(self, model: str, why: str) -> None:
        if self.i < len(self.models) and self.models[self.i] == model:
            log.warning("retiring model %s (%s); %s", model, why,
                        f"switching to {self.models[self.i + 1]}" if self.i + 1 < len(self.models) else "pool empty")
            self.i += 1

    async def chat(self, msgs: list[dict], tools: list[dict] | None) -> tuple[dict, str]:
        while True:
            model = self.current
            try:
                return await chat(msgs, tools=tools, model=model), model
            except RateLimitError:
                self.retire(model, "429")
            except APIStatusError as e:
                if e.status_code != 404:
                    raise
                self.retire(model, "404")


_POOL: ModelPool | None = None


def default_pool() -> ModelPool | None:
    """None by default: common.llm then picks the model and does its own fallback. A pool is used only
    when CONTEXT_MODELS or --models asks for one."""
    global _POOL
    if _POOL is None:
        env = [m.strip() for m in os.getenv("CONTEXT_MODELS", "").split(",") if m.strip()]
        if env:
            _POOL = ModelPool(env)
    return _POOL


class _Answer(BaseModel):
    conviction: float = Field(ge=0.0, le=1.0)
    flags: list[Flag] = Field(default_factory=list)
    rationale: str


def setup_prompt(s: Setup, unencoded: list[str] | None = None) -> str:
    zone = f"{s.zone_low:g}" if s.zone_low == s.zone_high else f"{s.zone_low:g}–{s.zone_high:g}"
    lines = [
        f"Posted at: {s.posted_at.isoformat()} (applies to the {s.trade_date.isoformat()} session)",
        f"Ticker: {s.ticker}   Bias: {s.bias}   Entry zone: {zone}",
        f"Trigger: {s.trigger_text}",
        f"Risk: {s.risk_text or '(none stated; older post format)'}",
        f"Catalysts cited: {', '.join(s.catalysts) or 'none'}",
    ]
    if unencoded:
        lines.append(f"Conditions the limit order cannot encode: {'; '.join(unencoded)}")
    lines += ["", "Original post block:", s.raw_block]
    return "\n".join(lines)


# --------------------------------------------------------------------------- tools


class ContextTools:
    """Tool implementations bound to one setup and its as_of (= posted_at)."""

    def __init__(self, setup: Setup, finnhub: FinnhubClient, db_conn=None, db_lock: asyncio.Lock | None = None,
                 bars_root: Path = BARS_DIR, similar_table: str | None = None, news_source: str = NEWS_SOURCE):
        self.setup = setup
        self.as_of = setup.posted_at
        self.finnhub = finnhub
        self.db_conn = db_conn
        self.db_lock = db_lock or asyncio.Lock()
        self.bars_root = bars_root
        self.similar_table = similar_table
        self.news_source = news_source
        self.results: dict[str, list[dict]] = {}  # tool name -> outputs (for the hard flag rules)

    def _ticker(self, args: dict) -> str:
        t = str(args.get("ticker") or self.setup.ticker).upper().lstrip("$").strip()
        return t or self.setup.ticker

    async def get_earnings(self, args: dict) -> dict:
        return await asyncio.to_thread(pit_tools.get_earnings, self._ticker(args), self.as_of,
                                       self.setup.trade_date, self.finnhub, self.bars_root)

    async def get_analyst_trend(self, args: dict) -> dict:
        return await asyncio.to_thread(pit_tools.get_analyst_trend, self._ticker(args), self.as_of, self.finnhub)

    async def get_news(self, args: dict) -> dict:
        try:
            hours = int(args.get("lookback_hours") or 48)
        except (TypeError, ValueError):
            hours = 48
        hours = min(max(hours, 1), 168)
        rows = await asyncio.to_thread(pit.get_news, self._ticker(args), self.as_of, hours, self.finnhub,
                                       NEWS_MAX_ITEMS, self.news_source)
        items = [{k: v for k, v in r.items() if k != "provider"} | {"summary": r.get("summary", "")[:NEWS_SUMMARY_CHARS]}
                 for r in rows]
        providers = sorted({r.get("provider", "?") for r in rows}) or [self.news_source]
        return {"ticker": self._ticker(args), "as_of": self.as_of.isoformat(), "lookback_hours": hours,
                "provider": ",".join(providers), "count": len(items), "items": items}

    async def get_daily_context(self, args: dict) -> dict:
        return await asyncio.to_thread(pit_tools.get_daily_context, self._ticker(args), self.as_of, self.bars_root)

    async def find_similar_setups(self, args: dict) -> dict:
        from agents import embed

        if self.db_conn is None:
            return {"error": "similarity store unavailable", "count": 0, "insufficient_history": True}
        table = self.similar_table or embed.TABLE
        async with self.db_lock:  # one psycopg connection shared across tasks
            return await asyncio.to_thread(embed.find_similar, self.setup.setup_id, self.as_of, self.db_conn, table)

    async def call(self, name: str, args: dict) -> dict:
        fn = {"get_earnings": self.get_earnings, "get_news": self.get_news,
              "get_analyst_trend": self.get_analyst_trend,
              "get_daily_context": self.get_daily_context,
              "find_similar_setups": self.find_similar_setups}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            out = await fn(args)
        except Exception as e:  # a failing data source should not kill the setup; tell the model instead
            log.warning("%s %s failed: %r", self.setup.setup_id, name, e)
            out = {"error": f"{type(e).__name__}: {e}"[:200]}
        self.results.setdefault(name, []).append(out)
        return out


# --------------------------------------------------------------------------- hard flag rules


def earnings_within_hold(out: dict) -> bool:
    return bool(out.get("within_hold"))


def enforce_flags(flags: list[str], tools: ContextTools) -> list[str]:
    out = [f for f in dict.fromkeys(flags) if f in ALL_FLAGS]
    s = tools.setup
    sims = [r for r in tools.results.get("find_similar_setups", []) if "count" in r]
    if sims and sims[-1]["count"] < 5 and "insufficient_history" not in out:
        out.append("insufficient_history")
    earn = [r for r in tools.results.get("get_earnings", []) if r.get("ticker") == s.ticker]
    if any(earnings_within_hold(r) for r in earn) and "earnings_within_hold" not in out:
        out.append("earnings_within_hold")
    return out


def _clip_words(text: str, n: int = RATIONALE_MAX_WORDS) -> str:
    words = text.split()
    return " ".join(words[:n])


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json_object(content: str | None) -> dict:
    """The first {...} object in a model reply (code fences and surrounding prose are ignored)."""
    txt = (content or "").strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
    m = _JSON_RE.search(txt)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def parse_answer(content: str | None) -> _Answer:
    data = parse_json_object(content)
    data["flags"] = [f for f in data.get("flags", []) if f in ALL_FLAGS]  # drop invented flag names
    if isinstance(data.get("conviction"), (int, float)):
        data["conviction"] = min(max(float(data["conviction"]), 0.0), 1.0)
    return _Answer.model_validate(data)


# --------------------------------------------------------------------------- agent loop


async def assess(setup: Setup, tools: ContextTools, unencoded: list[str] | None = None,
                 max_calls: int = MAX_TOOL_CALLS, pool: ModelPool | None = None,
                 models_used: list[str] | None = None, stats: dict | None = None,
                 use_cache: bool = True) -> ContextAssessment:
    pool = pool or default_pool()
    models_used = models_used if models_used is not None else []
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": setup_prompt(setup, unencoded)}]
    called: list[str] = []
    answer: _Answer | None = None
    repaired = False

    for _ in range(MAX_TURNS):
        budget_left = max_calls - len(called)
        if budget_left <= 0 and msgs[-1]["role"] == "tool":
            msgs.append({"role": "user", "content": "Tool budget used up. Reply with the final JSON now."})
        if pool is not None:
            r, model = await pool.chat(msgs, TOOLS if budget_left > 0 else None)
        else:
            r = await chat(msgs, tools=TOOLS if budget_left > 0 else None, use_cache=use_cache)
            model = r.get("model") or "common.llm default"
        if model not in models_used:
            models_used.append(model)
        if stats is not None:
            stats["llm_calls"] = stats.get("llm_calls", 0) + 1

        if r["tool_calls"] and budget_left > 0:
            # Some endpoints (gemma, llama-3.2) reject an empty assistant message, so never send "".
            msgs.append({"role": "assistant", "content": r["content"] or "Calling tools.", "tool_calls": r["tool_calls"]})
            for tc in r["tool_calls"]:
                name = tc["function"]["name"]
                if len(called) >= max_calls:
                    out: dict = {"error": "tool budget exhausted; not executed"}
                else:
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}") or {}
                    except json.JSONDecodeError:
                        args = {}
                    called.append(name)
                    out = await tools.call(name, args if isinstance(args, dict) else {})
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(out, default=str)})
            continue

        try:
            answer = parse_answer(r["content"])
            break
        except (ValueError, ValidationError) as e:
            if repaired:
                break
            repaired = True
            msgs.append({"role": "assistant", "content": r["content"] or ""})
            msgs.append({"role": "user", "content": f"That was not valid ({str(e)[:200]}). Reply with ONLY the "
                                                    "JSON object: conviction, flags, rationale."})

    if answer is None:  # unparseable after one repair: neutral score, still apply the mechanical flags
        log.warning("%s: no valid answer, writing neutral assessment", setup.setup_id)
        answer = _Answer(conviction=0.5, flags=[], rationale="UNPARSED: model did not return valid JSON.")

    return ContextAssessment(
        setup_id=setup.setup_id,
        conviction=round(answer.conviction, 3),
        flags=enforce_flags(answer.flags, tools),
        rationale=_clip_words(answer.rationale),
        tools_called=called,
    )


# --------------------------------------------------------------------------- runner


def select_setups(setups: list[Setup], posts: int | None) -> list[Setup]:
    """Most recent N posts (by posted_at) when --posts is given."""
    if not posts:
        return setups
    latest = sorted({(s.posted_at, s.post_id) for s in setups}, reverse=True)[:posts]
    keep = {pid for _, pid in latest}
    return [s for s in setups if s.post_id in keep]


def load_unencoded(path: Path) -> dict[str, list[str]]:
    return {r["setup_id"]: r.get("unencoded_conditions") or [] for r in read_jsonl(path)}


async def run(setups: list[Setup], out: Path, unencoded: dict[str, list[str]], max_minutes: float | None,
              concurrency: int = CONCURRENCY, use_cache: bool = True) -> int:
    from agents import embed

    todo = [s for s in setups if s.setup_id not in existing_ids(out, "setup_id")]
    todo.sort(key=lambda s: s.posted_at, reverse=True)  # newest first: the test window finishes first
    log.info("context agent: %d setups to assess (%d already done)", len(todo), len(setups) - len(todo))
    if not todo:
        return 0

    finnhub = FinnhubClient()
    try:
        conn = embed.connect()
    except Exception as e:
        log.warning("Postgres unavailable (%s); find_similar_setups will report no history", e)
        conn = None
    db_lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)
    done = 0
    t0 = time.monotonic()
    stop = asyncio.Event()

    async def one(s: Setup) -> None:
        nonlocal done
        if stop.is_set():
            return
        async with sem:
            if stop.is_set():
                return
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    tools = ContextTools(s, finnhub, conn, db_lock)
                    used: list[str] = []
                    stats: dict = {}
                    res = await assess(s, tools, unencoded.get(s.setup_id), models_used=used, stats=stats,
                                       use_cache=use_cache)
                    break
                except Exception as e:  # e.g. a pool model returning 404: the next attempt may land elsewhere
                    if attempt < ATTEMPTS and "all models in the pool" not in str(e):
                        log.warning("%s attempt %d failed: %r; retrying", s.setup_id, attempt, e)
                        continue
                    log.error("%s failed: %r", s.setup_id, e)  # left out of the file; a rerun retries it
                    if "all models in the pool" in str(e):
                        stop.set()
                    return
            append_jsonl(out, [res])
            append_jsonl(out.with_name(out.stem + "_models.jsonl"),
                         [{"setup_id": s.setup_id, "models": used, "prompt_version": PROMPT_VERSION,
                           "llm_calls": stats.get("llm_calls")}])
            done += 1
            el = time.monotonic() - t0
            if done % 10 == 0 or done == len(todo):
                eta = el / done * (len(todo) - done)
                log.info("%d/%d done, %.1fs/setup, elapsed %.1f min, ETA %.1f min",
                         done, len(todo), el / done, el / 60, eta / 60)
            if max_minutes and el / 60 > max_minutes:
                log.warning("time budget of %.0f min reached; stopping (rerun to resume)", max_minutes)
                stop.set()

    await asyncio.gather(*(one(s) for s in todo))
    return done


def summarize(path: Path, setup_ids: set[str] | None = None) -> str:
    rows = [ContextAssessment.model_validate(r) for r in read_jsonl(path)]
    if setup_ids is not None:
        rows = [r for r in rows if r.setup_id in setup_ids]
    if not rows:
        return "no assessments"
    n = len(rows)
    tool_counts = Counter(t for r in rows for t in r.tools_called)
    used_by = Counter(t for r in rows for t in set(r.tools_called))
    flags = Counter(f for r in rows for f in r.flags)
    conv = np.array([r.conviction for r in rows])
    lines = [f"assessments: {n}",
             f"avg tools called per setup: {np.mean([len(r.tools_called) for r in rows]):.2f} "
             f"(min {min(len(r.tools_called) for r in rows)}, max {max(len(r.tools_called) for r in rows)})",
             "tool usage (calls / % of setups using it):"]
    for t in ["get_earnings", "get_news", "get_analyst_trend", "get_daily_context", "find_similar_setups"]:
        lines.append(f"  {t:22} {tool_counts[t]:5d}  {used_by[t] / n:6.1%}")
    lines.append("flags (count / % of setups):")
    for f in ALL_FLAGS:
        lines.append(f"  {f:22} {flags[f]:5d}  {flags[f] / n:6.1%}")
    lines.append(f"  {'(no flags)':22} {sum(1 for r in rows if not r.flags):5d}")
    q = np.quantile(conv, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    lines.append(f"conviction: mean {conv.mean():.3f}, std {conv.std():.3f}; "
                 f"min/p10/p25/median/p75/p90/max = {' / '.join(f'{x:.2f}' for x in q)}")
    bins = [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0001]
    hist, _ = np.histogram(conv, bins=bins)
    for lo, hi, c in zip(bins[:-1], bins[1:], hist):
        lines.append(f"  [{lo:.1f}, {min(hi, 1):.1f}{']' if hi > 1 else ')'} {c:5d} {'#' * int(round(40 * c / n))}")
    lines.append(f"  < 0.4 (arm B drops these): {(conv < 0.4).sum()} ({(conv < 0.4).mean():.1%})")
    by_id = {r["setup_id"]: r["models"] for r in read_jsonl(path.with_name(path.stem + "_models.jsonl"))}
    models = Counter(m for r in rows for m in by_id.get(r.setup_id, []))
    if models:
        lines.append("models used (setups touching each; a setup can span two after a switch):")
        lines += [f"  {m:40} {c:5d}" for m, c in models.most_common()]
    unparsed = sum(r.rationale.startswith("UNPARSED") for r in rows)
    if unparsed:
        lines.append(f"unparsed answers (neutral 0.5 written): {unparsed}")
    return "\n".join(lines)


def archive_rows(out: Path, ids: set[str], archive: Path) -> int:
    """Move rows for `ids` out of the output (and its _models log) into `archive`, so a run redoes them."""
    models = out.with_name(out.stem + "_models.jsonl")
    moved = 0
    for path, dest in ((out, archive), (models, archive.with_name(archive.stem + "_models.jsonl"))):
        rows = list(read_jsonl(path))
        keep = [r for r in rows if r["setup_id"] not in ids]
        append_jsonl(dest, [r for r in rows if r["setup_id"] in ids])
        path.write_text("".join(json.dumps(r) + "\n" for r in keep))
        moved = max(moved, len(rows) - len(keep))
    return moved


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", type=Path, default=DATA_DIR / "setups.jsonl")
    ap.add_argument("--rules", type=Path, default=DATA_DIR / "rules.jsonl",
                    help="compiler output; its unencoded_conditions are passed to the agent if present")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "context.jsonl")
    ap.add_argument("--posts", type=int, default=None, help="only the most recent N posts")
    ap.add_argument("--limit", type=int, default=None, help="only the first N setups (debugging)")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this long")
    ap.add_argument("--models", default=None,
                    help="comma-separated chat model pool in fallback order (default: DEFAULT_MODELS)")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY, help="setups assessed at once")
    ap.add_argument("--redo-ids", type=Path, default=None,
                    help="file of setup_ids to archive (to <out>_redo_archive.jsonl) and reassess with the LLM cache off")
    ap.add_argument("--stats", action="store_true", help="print the summary of --out and exit")
    a = ap.parse_args()

    if a.models:
        global _POOL
        _POOL = ModelPool([m.strip() for m in a.models.split(",") if m.strip()])
    setups = select_setups(read_models(a.setups, Setup), a.posts)
    if a.stats:
        print(summarize(a.out, {s.setup_id for s in setups}))
        return
    if a.limit:
        setups = sorted(setups, key=lambda s: s.posted_at, reverse=True)[: a.limit]
    use_cache = True
    if a.redo_ids:
        redo = {l.strip() for l in a.redo_ids.read_text().splitlines() if l.strip()}
        n = archive_rows(a.out, redo, a.out.with_name(a.out.stem + "_redo_archive.jsonl"))
        log.info("archived %d rows for redo; reassessing them with the LLM cache off", n)
        setups, use_cache = [s for s in setups if s.setup_id in redo], False
    asyncio.run(run(setups, a.out, load_unencoded(a.rules), a.max_minutes, a.concurrency, use_cache))
    print(summarize(a.out, {s.setup_id for s in setups}))


if __name__ == "__main__":
    main()
