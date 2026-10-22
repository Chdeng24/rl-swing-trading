"""Download everything the simulator and agents read, for every setup. Resumable; safe to re-run.

    1. NYSE calendar from Alpaca            -> data/calendar.json
    2. Alpaca tradability check            -> data/assets.json (non-tradable tickers are dropped)
    3. minute bars: prior session, trade_date and the next 5 sessions -> data/bars/{T}/{date}.parquet
    4. daily bars (>= 20 sessions before the first trade_date) for every ticker + SPY, split-adjusted
       and unadjusted (the ratio gives each date's price basis, see bars.split_factor)
    5. Finnhub: earnings calendar, recommendation trends, EPS surprises, profile; with --news, Finnhub and
       Alpaca news per setup (data/finnhub/company-news, data/alpaca_news)

Usage: python -m market.download [--setups data/setups.jsonl] [--news] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

from common.config import BARS_DIR, DATA_DIR
from common.io import read_models
from common.schemas import Setup
from market import calendar as cal
from market import pit
from market.bars import AlpacaBars, tradable
from market.finnhub import FinnhubClient
from sim.simulate import MAX_HOLD_SESSIONS

log = logging.getLogger(__name__)
UNTRADABLE = DATA_DIR / "untradable.json"
FINNHUB_NEWS_FROM = date(2025, 11, 1)  # free tier returns no company-news before ~2025-11


def needed_dates(setups: list[Setup]) -> dict[str, set[date]]:
    need: dict[str, set[date]] = defaultdict(set)
    for s in setups:
        need[s.ticker].add(cal.prev_session(s.trade_date).date)
        need[s.ticker].add(s.trade_date)
        need[s.ticker].update(x.date for x in cal.next_sessions(s.trade_date, MAX_HOLD_SESSIONS))
    return need


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", default=DATA_DIR / "setups.jsonl", type=Path)
    ap.add_argument("--bars", default=BARS_DIR, type=Path)
    ap.add_argument("--workers", default=4, type=int)
    ap.add_argument("--news", action="store_true", help="also warm the Finnhub news cache per setup")
    ap.add_argument("--skip-finnhub", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    setups = read_models(a.setups, Setup)
    first, last = min(s.trade_date for s in setups), max(s.trade_date for s in setups)
    n = cal.refresh_from_alpaca(first - timedelta(days=90), last + timedelta(days=30))
    log.info("%d setups, %s..%s; calendar: %d sessions", len(setups), first, last, n)

    tickers = sorted({s.ticker for s in setups})
    ok = tradable(tickers)
    dropped = sorted(t for t, v in ok.items() if not v)
    UNTRADABLE.write_text(json.dumps(dropped))
    tickers = [t for t in tickers if ok[t]]
    log.info("%d tickers tradable, %d dropped: %s", len(tickers), len(dropped), dropped[:30])

    dl = AlpacaBars(a.bars)
    need = needed_dates([s for s in setups if ok[s.ticker]])
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(dl.download_minute, t, need[t]): t for t in tickers}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:
                log.error("minute bars failed for %s: %s", futs[f], e)
            if done % 25 == 0:
                log.info("minute bars: %d/%d tickers (%d requests)", done, len(tickers), dl.requests)
    log.info("minute bars done (%d requests, feed=%s)", dl.requests, dl.feed)

    syms = sorted(set(tickers) | {"SPY"})
    n = dl.download_daily(syms, first - timedelta(days=60), last + timedelta(days=12))
    n_raw = dl.download_daily(syms, first - timedelta(days=60), last + timedelta(days=12), raw=True)
    log.info("daily bars updated for %d symbols (%d unadjusted)", n, n_raw)

    if a.skip_finnhub:
        return
    fh = FinnhubClient()
    if fh.offline:
        log.warning("FINNHUB_API_KEY not set: skipping Finnhub")
        return
    for i, t in enumerate(tickers):
        try:
            fh.earnings_calendar(t)
            fh.recommendation_trends(t)
            fh.earnings_surprises(t)
            fh.company_profile(t)
        except Exception as e:
            log.error("finnhub failed for %s: %s", t, e)
        if (i + 1) % 50 == 0:
            log.info("finnhub: %d/%d tickers (%d calls)", i + 1, len(tickers), fh.calls)
    if a.news:
        # Alpaca (full history) for every setup; Finnhub only where its free tier has data.
        for i, s in enumerate(x for x in setups if ok[x.ticker]):
            srcs = ("alpaca", "finnhub") if s.posted_at.date() >= FINNHUB_NEWS_FROM else ("alpaca",)
            for src in srcs:
                try:
                    pit.get_news(s.ticker, s.posted_at, client=fh, source=src)
                except Exception as e:
                    log.error("%s news failed for %s: %s", src, s.setup_id, e)
            if (i + 1) % 200 == 0:
                log.info("news: %d/%d setups (%d finnhub calls)", i + 1, len(setups), fh.calls)
    log.info("finnhub done (%d calls)", fh.calls)


if __name__ == "__main__":
    main()
