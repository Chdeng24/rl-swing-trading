"""News sentiment per setup -> data/news_sentiment.jsonl. One LLM call per setup (not an agent).

Reads the same point-in-time headlines the context agent sees (Alpaca news, 48h before posted_at, nothing at
or after it) and asks a model for three things a feature table can't compute from numbers:
    news_sentiment         -1..1, for the stock itself (not the trade)
    catalyst_confirmed     the catalyst the post cites appears in the headlines
    news_contradicts_trade the headlines point against the trade's direction
`news_sentiment_signed` = news_sentiment x (+1 long / -1 short), so positive always favours the trade.
Setups with no headlines get sentiment 0 and no LLM call.

    python -m agents.news_sentiment [--model openrouter:...] [--concurrency 16] [--posts N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from agents.context import parse_json_object, select_setups
from common.config import DATA_DIR
from common.io import append_jsonl, existing_ids, read_models
from common.llm import chat
from common.schemas import Setup
from market import pit
from market.finnhub import FinnhubClient

log = logging.getLogger(__name__)

DEFAULT_MODEL = "openrouter:google/gemini-2.5-flash-lite"
# Used on the last attempt: some prompts get an empty response from the default model's provider.
FALLBACK_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"  # the OpenRouter Nemotrons also failed on the one prompt that needed it
LOOKBACK_HOURS = 48
MAX_HEADLINES = 15
SUMMARY_CHARS = 200

SYSTEM = """You rate financial news for one stock. You get the headlines (with short summaries) published in the
48 hours before a trade idea was posted, plus the idea itself. Judge only from these headlines; do not use your
own knowledge of later events.

Reply with ONLY this JSON object:
{"news_sentiment": <float -1..1: how positive the news is for the STOCK, 0 if neutral or mixed>,
 "catalyst_confirmed": <true if the headlines report the catalyst the post cites, else false>,
 "news_contradicts_trade": <true if the news clearly points against the trade's direction, else false>}"""


class SentimentAnswer(BaseModel):
    news_sentiment: float = Field(ge=-1.0, le=1.0)
    catalyst_confirmed: bool
    news_contradicts_trade: bool


def prompt(s: Setup, rows: list[dict]) -> str:
    lines = [f"Ticker: {s.ticker}   Trade: {s.bias}",
             f"Catalysts the post cites: {', '.join(s.catalysts) or 'none stated'}", "", "Headlines (newest first):"]
    for r in rows:
        lines.append(f"- [{r['datetime'][:16]}] {r.get('headline', '')}: {(r.get('summary') or '')[:SUMMARY_CHARS]}")
    return "\n".join(lines)


async def rate(s: Setup, finnhub: FinnhubClient, model: str) -> dict:
    rows = await asyncio.to_thread(pit.get_news, s.ticker, s.posted_at, LOOKBACK_HOURS, finnhub, MAX_HEADLINES,
                                   "alpaca")
    base = {"setup_id": s.setup_id, "news_count": len(rows), "provider": "alpaca"}
    if not rows:
        return {**base, "news_sentiment": 0.0, "news_sentiment_signed": 0.0, "catalyst_confirmed": False,
                "news_contradicts_trade": False, "model": None, "llm_calls": 0}
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(s, rows)}]
    calls = 0
    for attempt in range(2):  # one repair retry, same as the parser
        r = await chat(msgs, model=model, max_tokens=200)
        calls += 1
        try:
            a = SentimentAnswer.model_validate(parse_json_object(r["content"]))
            sign = 1.0 if s.bias == "long" else -1.0
            return {**base, **a.model_dump(), "news_sentiment_signed": round(a.news_sentiment * sign, 3),
                    "model": r.get("model") or model, "llm_calls": calls}
        except (ValueError, ValidationError) as e:
            msgs += [{"role": "assistant", "content": r["content"] or ""},
                     {"role": "user", "content": f"Invalid ({str(e)[:150]}). Reply with ONLY the JSON object."}]
    raise ValueError("no valid sentiment JSON after one repair")


async def run(setups: list[Setup], out: Path, model: str, concurrency: int) -> int:
    done_ids = existing_ids(out, "setup_id")
    todo = sorted((s for s in setups if s.setup_id not in done_ids), key=lambda s: s.posted_at, reverse=True)
    log.info("news sentiment: %d to rate (%d done), model %s", len(todo), len(setups) - len(todo), model)
    finnhub, sem, t0, n = FinnhubClient(), asyncio.Semaphore(concurrency), time.monotonic(), 0

    async def one(s: Setup) -> None:
        nonlocal n
        async with sem:
            for attempt in range(3):
                try:
                    res = await rate(s, finnhub, model if attempt < 2 else FALLBACK_MODEL)
                    break
                except Exception as e:
                    if attempt == 2:
                        log.error("%s failed: %r", s.setup_id, e)  # left out; a rerun retries it
                        return
            append_jsonl(out, [res])
            n += 1
            if n % 100 == 0:
                el = time.monotonic() - t0
                log.info("%d/%d done, %.1f/min", n, len(todo), n / el * 60)

    await asyncio.gather(*(one(s) for s in todo))
    return n


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", type=Path, default=DATA_DIR / "setups.jsonl")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "news_sentiment.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--posts", type=int, default=None)
    a = ap.parse_args()
    setups = select_setups(read_models(a.setups, Setup), a.posts)
    asyncio.run(run(setups, a.out, a.model, a.concurrency))
    rows = [json.loads(l) for l in open(a.out)]
    with_news = [r for r in rows if r["news_count"]]
    print(f"rated {len(rows)} setups; {len(with_news)} had headlines; "
          f"mean signed sentiment {sum(r['news_sentiment_signed'] for r in with_news) / max(len(with_news), 1):.3f}; "
          f"catalyst_confirmed {sum(r['catalyst_confirmed'] for r in with_news)}; "
          f"contradicts {sum(r['news_contradicts_trade'] for r in with_news)}")


if __name__ == "__main__":
    main()
