"""Split each sticky-note post into structured setups (SPEC section 6).

    python -m ingest.parse [--limit N] [--redo-empty] --model nvidia/nemotron-3.5-super-vl-120b-a12b

Pin --model: the shared LLM_POOL includes models that drop setups (see ingest/NOTES.md).

One cached LLM call per post (plus at most one retry on validation failure). Cashtags are
regexed first and passed as a hint. Output is filtered to Alpaca-tradable tickers, then:
    data/ingest/setups_all.jsonl   every validated setup
    data/setups.jsonl              tradable setups (the pipeline handoff)
    data/ingest/parsed_posts.jsonl one status row per post (resume + failure log)
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import re
import time
from typing import Literal

from openai import RateLimitError
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from common.config import DATA_DIR
from common.io import append_jsonl, read_jsonl, read_models, write_jsonl
from common.llm import chat
from common.schemas import RawPost, Setup
from ingest import tradable
from ingest.calendar import ET, trade_date_for

log = logging.getLogger(__name__)

RAW_PATH = DATA_DIR / "raw_posts.jsonl"
OUT_PATH = DATA_DIR / "setups.jsonl"
ALL_PATH = DATA_DIR / "ingest" / "setups_all.jsonl"
STATUS_PATH = DATA_DIR / "ingest" / "parsed_posts.jsonl"
DROPPED_PATH = DATA_DIR / "ingest" / "dropped_tickers.json"

CASHTAG_RE = re.compile(r"\$([A-Z]{1,5}(?:\.[A-Z])?)\b")
TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")
MAX_ZONE_WIDTH = 0.25  # zone_high / zone_low - 1; wider means the model mixed up two levels
# The NVIDIA free tier is rate-limited per key, and other pipeline stages share the key. A 429
# frees llm.py's semaphore slot instantly, so without pacing its retries burn out in seconds.
MIN_INTERVAL_S = float(os.getenv("PARSE_MIN_INTERVAL_S", "2.0"))
WORKERS = int(os.getenv("PARSE_WORKERS", "2"))  # posts in flight; bounds llm.py's inner retries
RATE_LIMIT_BACKOFF_S = [60, 120, 240, 480, 600]
GIVE_UP_AFTER_S = 3600

SYSTEM = """You extract trade setups from a trader's premarket "sticky note" post.
Return ONLY a JSON object, no prose, no code fences:
{"setups": [{"ticker": "INTC", "bias": "long", "zone_low": 91.0, "zone_high": 92.0,
  "trigger_text": "...", "risk_text": "...", "catalysts": ["..."], "raw_block": "..."}]}

Rules:
- One setup per (ticker, direction) that has a concrete price level. The level is the number
  next to the ticker (e.g. "$INTC — 91–92 LONG AREA" -> 91..92; "$AAPL 203 SHORT" -> 203..203).
  A single level means zone_low == zone_high. A range "a–b" or "a-b" means zone_low=a, zone_high=b.
- bias: "long" or "short". LONG, L, dip buy, buy -> long. SHORT, SS (short sell), fade, sell -> short.
- If one ticker has both a long level and a short level ("331 LONG / 337 SHORT"), emit two setups.
- Skip tickers that are only mentioned as context, have no price level, or have no direction
  ("watching this for tomorrow"). Skip index levels (e.g. "Nasdaq 20,200") as zones.
- ticker: uppercase symbol without "$" (BRK.B style for class shares).
- trigger_text: the entry condition. Use the "Trigger:" line if present, otherwise the
  sentence describing how to enter. risk_text: the "Risk:" line or stated invalidation level;
  use "" if none is given.
- catalysts: short phrases for news/events cited (upgrade, earnings, CPI, ...); [] if none.
- raw_block: the exact text of that ticker's block copied from the post.
- Return {"setups": []} if the post contains no tradable setups."""


class LLMSetup(BaseModel):
    ticker: str
    bias: Literal["long", "short"]
    zone_low: float = Field(gt=0)
    zone_high: float = Field(gt=0)
    trigger_text: str = ""
    risk_text: str = ""
    catalysts: list[str] = Field(default_factory=list)
    raw_block: str = Field(min_length=1)

    @field_validator("ticker", mode="before")
    @classmethod
    def _norm_ticker(cls, v: str) -> str:
        v = str(v).strip().lstrip("$").upper().replace("/", ".")
        if not TICKER_RE.match(v):
            raise ValueError(f"bad ticker {v!r}")
        return v

    @field_validator("bias", mode="before")
    @classmethod
    def _norm_bias(cls, v: str) -> str:
        return str(v).strip().lower()

    @field_validator("trigger_text", "risk_text", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return v or ""

    @model_validator(mode="after")
    def _zone_order(self):
        if self.zone_low > self.zone_high:
            raise ValueError(f"zone_low {self.zone_low} > zone_high {self.zone_high}")
        if self.zone_high / self.zone_low - 1 > MAX_ZONE_WIDTH:
            raise ValueError(f"zone {self.zone_low}-{self.zone_high} is too wide; use one level per setup")
        return self


class LLMOutput(BaseModel):
    setups: list[LLMSetup]


_last_call = 0.0
_pace_lock: asyncio.Lock | None = None


async def _paced_chat(messages: list[dict], **kwargs) -> dict:
    """llm.chat with at least MIN_INTERVAL_S between calls (cache hits are paced too; it's cheap)."""
    global _last_call, _pace_lock
    _pace_lock = _pace_lock or asyncio.Lock()
    async with _pace_lock:
        wait = _last_call + MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _last_call = time.monotonic()
    return await chat(messages, **kwargs)


def cashtags(text: str) -> list[str]:
    return list(dict.fromkeys(CASHTAG_RE.findall(text)))


def _user_msg(post: RawPost) -> str:
    hints = ", ".join(cashtags(post.text)) or "(none found)"
    return f"Cashtags found by regex (hint, may include context-only mentions): {hints}\n\nPOST:\n{post.text}"


def _extract_json(content: str | None) -> dict:
    s = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in response")
    return json.loads(s[start : end + 1])


def validate(content: str | None, post: RawPost) -> tuple[list[LLMSetup], list[str]]:
    """Returns (valid setups, error messages). Setups are validated one by one so a single bad
    one doesn't throw away the rest."""
    try:
        data = _extract_json(content)
    except (ValueError, json.JSONDecodeError) as e:
        return [], [f"invalid JSON: {e}"]
    rows = data.get("setups") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return [], ['top-level object must be {"setups": [...]}']
    upper = post.text.upper()
    ok, errors = [], []
    for i, row in enumerate(rows):
        try:
            s = LLMSetup.model_validate(row)
        except ValidationError as e:
            errors.append(f"setups[{i}]: {e.errors()[0]['msg']} ({e.errors()[0]['loc']})")
            continue
        if s.ticker not in upper:
            errors.append(f"setups[{i}]: ticker {s.ticker} does not appear in the post")
            continue
        ok.append(s)
    return ok, errors


async def parse_post(post: RawPost, model: str | None = None) -> tuple[list[LLMSetup], list[str], int]:
    """Returns (setups, errors of the attempt kept, attempts used). `model` pins one model (and so
    gets its own cache entry); by default llm.chat spreads calls over the pool."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _user_msg(post)}]
    resp = await _paced_chat(messages, model=model, max_tokens=4096)
    setups, errors = validate(resp["content"], post)
    if not errors:
        return setups, [], 1
    retry = messages + [
        {"role": "assistant", "content": resp["content"] or ""},
        {"role": "user", "content": "Your output failed validation:\n- " + "\n- ".join(errors)
         + "\nReturn the corrected full JSON object only."},
    ]
    resp2 = await _paced_chat(retry, model=model, max_tokens=4096)
    setups2, errors2 = validate(resp2["content"], post)
    # Keep whichever attempt produced more valid setups (ties go to the retry).
    if len(setups2) >= len(setups):
        return setups2, errors2, 2
    return setups, errors, 2


def to_setups(post: RawPost, parsed: list[LLMSetup]) -> list[Setup]:
    trade_date = trade_date_for(post.posted_at)
    seen: set[tuple[str, str]] = set()
    uniq = []
    for s in parsed:
        if (s.ticker, s.bias) not in seen:  # same ticker+bias twice: keep the first
            seen.add((s.ticker, s.bias))
            uniq.append(s)
    biases = collections.Counter(s.ticker for s in uniq)
    out = []
    for s in uniq:
        sid = f"{post.post_id}:{s.ticker}" if biases[s.ticker] == 1 else f"{post.post_id}:{s.ticker}:{s.bias}"
        out.append(Setup(
            setup_id=sid, post_id=post.post_id, posted_at=post.posted_at, trade_date=trade_date,
            ticker=s.ticker, bias=s.bias, zone_low=s.zone_low, zone_high=s.zone_high,
            trigger_text=s.trigger_text.strip(), risk_text=s.risk_text.strip(),
            catalysts=[c.strip() for c in s.catalysts if c and c.strip()], raw_block=s.raw_block.strip(),
            setups_in_post=len(uniq),
        ))
    return out


async def parse_all(posts: list[RawPost], model: str | None = None, redo_empty: bool = False) -> None:
    latest = {r["post_id"]: r for r in read_jsonl(STATUS_PATH)}  # later rows supersede earlier ones
    done = {pid for pid, r in latest.items() if not (redo_empty and r["n_setups"] == 0)}
    todo = [p for p in posts if p.post_id not in done]
    log.info("%d posts, %d already parsed, %d to go", len(posts), len(done & {p.post_id for p in posts}), len(todo))

    queue: asyncio.Queue[RawPost] = asyncio.Queue()
    for p in todo:
        queue.put_nowait(p)
    # Shared cooldown: one 429 that survives llm.py's retries pauses every worker, so we stop
    # hammering a key that is already over its limit.
    cooldown = {"until": 0.0, "level": 0, "last_ok": time.monotonic()}
    n = 0

    async def worker():
        nonlocal n
        while not queue.empty():
            if time.monotonic() - cooldown["last_ok"] > GIVE_UP_AFTER_S:
                return
            if (wait := cooldown["until"] - time.monotonic()) > 0:
                await asyncio.sleep(wait)
                continue
            p = queue.get_nowait()
            try:
                parsed, errors, attempts = await parse_post(p, model)
            except RateLimitError:
                backoff = RATE_LIMIT_BACKOFF_S[min(cooldown["level"], len(RATE_LIMIT_BACKOFF_S) - 1)]
                cooldown["level"] += 1
                cooldown["until"] = max(cooldown["until"], time.monotonic() + backoff)
                log.warning("rate-limited; all workers pause %ds (%d posts left)", backoff, queue.qsize() + 1)
                queue.put_nowait(p)
                continue
            except Exception as e:  # other API failure after tenacity retries: leave for next run
                log.error("post %s failed: %r", p.post_id, e)
                continue
            cooldown["level"], cooldown["last_ok"] = 0, time.monotonic()
            setups = to_setups(p, parsed)
            append_jsonl(ALL_PATH, setups)
            append_jsonl(STATUS_PATH, [{
                "post_id": p.post_id, "n_setups": len(setups), "attempts": attempts,
                "errors": errors, "cashtags": cashtags(p.text),
                "chars_in": len(SYSTEM) + len(_user_msg(p)),
            }])
            n += 1
            if n % 25 == 0:
                log.info("parsed %d/%d", n, len(todo))

    await asyncio.gather(*(worker() for _ in range(WORKERS)))
    if not queue.empty():
        log.error("no successful LLM call for %ds; stopping with %d posts unparsed (rerun to resume)",
                  GIVE_UP_AFTER_S, queue.qsize())


def filter_tradable(posts: list[RawPost]) -> tuple[list[Setup], dict[str, dict]]:
    post_ids = {p.post_id for p in posts}
    by_id = {s.setup_id: s for s in read_models(ALL_PATH, Setup) if s.post_id in post_ids}
    # Rows written before setups_in_post existed carry 0; recount from the parsed (pre-filter) set.
    per_post = collections.Counter(s.post_id for s in by_id.values())
    by_id = {k: s.model_copy(update={"setups_in_post": per_post[s.post_id]}) for k, s in by_id.items()}
    setups = sorted(by_id.values(), key=lambda s: (s.posted_at, s.setup_id))
    info = tradable.check({s.ticker for s in setups})
    keep = [s for s in setups if info[s.ticker]["tradable"]]
    dropped = {t: i for t, i in info.items() if not i["tradable"]}
    write_jsonl(OUT_PATH, keep)
    DROPPED_PATH.write_text(json.dumps(dropped, indent=1, sort_keys=True))
    return keep, dropped


def summary(posts: list[RawPost], setups: list[Setup], dropped: dict[str, dict]) -> None:
    status = {r["post_id"]: r for r in read_jsonl(STATUS_PATH) if r["post_id"] in {p.post_id for p in posts}}
    after_open = [p for p in posts if trade_date_for(p.posted_at) != p.posted_at.astimezone(ET).date()]
    failures = [r for r in status.values() if r["errors"]]
    zero = [r for r in status.values() if r["n_setups"] == 0]
    retried = sum(1 for r in status.values() if r["attempts"] > 1)
    bias = collections.Counter(s.bias for s in setups)
    tickers = collections.Counter(s.ticker for s in setups)
    dropped_setups = sum(1 for r in read_models(ALL_PATH, Setup) if r.ticker in dropped and r.post_id in status)

    state_path = DATA_DIR / "ingest" / "state.json"
    billed = json.loads(state_path.read_text())["tweets_billed"] if state_path.exists() else 0
    tw_cost = billed / 1000 * 0.15
    # Rough token count: ~4 chars/token in, ~1/3 of the input echoed back as JSON out.
    tok_in = sum(r["chars_in"] * r["attempts"] for r in status.values()) / 4
    tok_out = tok_in / 3

    print("\n=== INGEST SUMMARY ===")
    print(f"posts:              {len(posts)} ({len(status)} parsed)")
    print(f"date range:         {posts[0].posted_at.date()} .. {posts[-1].posted_at.date()} (UTC)")
    print(f"trade_date range:   {min(s.trade_date for s in setups)} .. {max(s.trade_date for s in setups)}")
    print(f"posted after open:  {len(after_open)} (their setups apply to the next session)")
    print(f"setups (tradable):  {len(setups)}  [{dropped_setups} dropped as non-tradable: {sorted(dropped)}]")
    print(f"long vs short:      {bias['long']} long / {bias['short']} short")
    print("top 15 tickers:     " + ", ".join(f"{t} {c}" for t, c in tickers.most_common(15)))
    print(f"parse failures:     {len(failures)} posts still had validation errors after retry "
          f"({retried} needed a retry; {len(zero)} posts yielded 0 setups)")
    for r in failures[:10]:
        print(f"    {r['post_id']}: {r['errors'][:2]}")
    print(f"estimated cost:     twitterapi.io ${tw_cost:.3f} ({billed} tweets billed); "
          f"LLM ~{tok_in / 1e3:.0f}k in / ~{tok_out / 1e3:.0f}k out tokens on the NVIDIA free tier ($0.00)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="parse only the newest N posts")
    ap.add_argument("--redo-empty", action="store_true", help="re-parse posts that yielded 0 setups")
    ap.add_argument("--model", default=None, help="pin one model (use with --redo-empty to get a fresh answer)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    posts = sorted(read_models(RAW_PATH, RawPost), key=lambda p: p.posted_at)
    if args.limit:
        posts = posts[-args.limit:]
    asyncio.run(parse_all(posts, args.model, args.redo_empty))
    setups, dropped = filter_tradable(posts)
    summary(posts, setups, dropped)


if __name__ == "__main__":
    main()
