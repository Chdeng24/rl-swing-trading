"""Point-in-time fundamentals per setup -> data/fundamentals.jsonl. Plain Python, no LLM.

Source: Finnhub /stock/financials-reported (free; SEC 10-Q/10-K as filed, with EDGAR acceptance time; 10-Qs from
freq=quarterly and 10-Ks from freq=annual, merged). For each
setup the latest filing ACCEPTED BEFORE posted_at is used, and the comparison filing (same fiscal quarter, one
year earlier) must also predate it. Income-statement values in these filings are fiscal year-to-date, so growth
compares YTD with the prior year's YTD and margins are YTD ratios: like-for-like, never mixing periods.

Fields (null when unavailable, e.g. ETFs or no filing yet):
    rev_yoy, eps_yoy (EPS growth; null if the prior EPS is <= 0), gross_margin, net_margin,
    days_since_filing, filing_form, filing_accepted
    rev_qoq, eps_qoq    latest single quarter vs the one before. Single quarters are derived from YTD values:
                        Q1 = YTD(Q1), Qn = YTD(n) - YTD(n-1), Q4 = FY(10-K) - YTD(Q3); null if a needed filing is
                        missing or the base is <= 0. EPS by subtraction is approximate (share counts move).
    op_margin           operating income / revenue (YTD)
    gross_margin_chg_yoy  gross margin minus the same period's a year earlier (fraction, 0.02 = 2pp)
    log_market_cap      ln(weighted-average diluted shares from the filing x last daily close completed
                        before posted_at). Weighted-average, not period-end, shares: the free feed has no balance
                        sheet or cover page, which is also why debt/equity and cash/assets are not provided.

    python -m agents.fundamentals [--setups data/setups.jsonl] [--out data/fundamentals.jsonl]
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import math

from common.config import DATA_DIR
from common.io import append_jsonl, existing_ids, read_models
from common.schemas import Setup
from market import calendar as cal
from market.finnhub import FinnhubClient

log = logging.getLogger(__name__)

REVENUE = ("us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap_Revenues",
           "us-gaap_SalesRevenueNet", "us-gaap_RevenueFromContractWithCustomerIncludingAssessedTax")
GROSS = ("us-gaap_GrossProfit",)
NET = ("us-gaap_NetIncomeLoss", "us-gaap_ProfitLoss")
OPER = ("us-gaap_OperatingIncomeLoss",)
SHARES = ("us-gaap_WeightedAverageNumberOfDilutedSharesOutstanding", "us-gaap_WeightedAverageNumberOfSharesOutstandingBasic")
EPS = ("us-gaap_EarningsPerShareDiluted", "us-gaap_EarningsPerShareBasicAndDiluted", "us-gaap_EarningsPerShareBasic")


def _accepted(f: dict) -> datetime | None:
    """EDGAR acceptance time is US Eastern."""
    try:
        return datetime.fromisoformat(f["acceptedDate"]).replace(tzinfo=cal.ET)
    except (KeyError, TypeError, ValueError):
        return None


def _value(f: dict, concepts: tuple[str, ...]) -> float | None:
    items = {x.get("concept"): x.get("value") for x in (f.get("report") or {}).get("ic") or []}
    for c in concepts:
        v = items.get(c)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _ratio(a: float | None, b: float | None) -> float | None:
    return None if a is None or not b else round(a / b, 4)


def _growth(now: float | None, before: float | None) -> float | None:
    return None if now is None or before is None or before <= 0 else round(now / before - 1, 4)


def filings(ticker: str, client: FinnhubClient) -> list[dict]:
    """10-Qs come from the quarterly feed, 10-Ks only from the annual one (quarter 0), so merge both. A 10-K's
    year-earlier comparison is the previous 10-K (same year/quarter matching works for quarter 0)."""
    out = []
    for freq in ("quarterly", "annual"):
        r = client.get("stock/financials-reported", symbol=ticker, freq=freq) or {}
        out += [f for f in r.get("data") or [] if f.get("form") in ("10-Q", "10-K") and _accepted(f)]
    uniq = {f.get("accessNumber") or (f["form"], f.get("year"), f.get("quarter")): f for f in out}
    return sorted(uniq.values(), key=_accepted)


def _single_quarter(by_key: dict, year: int, q: int, concepts: tuple[str, ...]) -> float | None:
    """One fiscal quarter's value from YTD filings keyed by (year, quarter); quarter 0 is the 10-K (full year)."""
    def ytd(y, n):
        f = by_key.get((y, n))
        return _value(f, concepts) if f else None
    if q == 1:
        return ytd(year, 1)
    if q in (2, 3):
        a, b = ytd(year, q), ytd(year, q - 1)
    elif q == 4:
        a, b = ytd(year, 0), ytd(year, 3)
    else:
        return None
    return None if a is None or b is None else a - b


def _qoq(by_key: dict, f: dict, concepts: tuple[str, ...]) -> float | None:
    y, q = f.get("year"), f.get("quarter")
    q = 4 if q == 0 else q
    prev = (y, q - 1) if q > 1 else (y - 1, 4)
    return _growth(_single_quarter(by_key, y, q, concepts), _single_quarter(by_key, *prev, concepts))


def _last_close(ticker: str, as_of: datetime) -> float | None:
    from market import pit
    d = pit.completed_daily(ticker, as_of)
    return float(d["close"].iloc[-1]) if len(d) else None


def fundamentals_at(ticker: str, as_of: datetime, client: FinnhubClient) -> dict:
    known = [f for f in filings(ticker, client) if _accepted(f) < as_of]
    out = {"rev_yoy": None, "eps_yoy": None, "gross_margin": None, "net_margin": None,
           "days_since_filing": None, "filing_form": None, "filing_accepted": None,
           "rev_qoq": None, "eps_qoq": None, "op_margin": None, "gross_margin_chg_yoy": None, "log_market_cap": None}
    if not known:
        return out
    f = known[-1]
    prior = [p for p in known if p.get("year") == f.get("year", 0) - 1 and p.get("quarter") == f.get("quarter")]
    p = prior[-1] if prior else None
    rev = _value(f, REVENUE)
    out.update(
        filing_form=f["form"], filing_accepted=_accepted(f).isoformat(),
        days_since_filing=(as_of - _accepted(f)).days,
        gross_margin=_ratio(_value(f, GROSS), rev), net_margin=_ratio(_value(f, NET), rev),
        rev_yoy=_growth(rev, _value(p, REVENUE)) if p else None,
        eps_yoy=_growth(_value(f, EPS), _value(p, EPS)) if p else None,
    )
    by_key = {(k.get("year"), k.get("quarter")): k for k in known}  # later filings win (amendments)
    gm, gm_prior = out["gross_margin"], _ratio(_value(p, GROSS), _value(p, REVENUE)) if p else None
    shares, close = _value(f, SHARES), _last_close(ticker, as_of)
    out.update(
        rev_qoq=_qoq(by_key, f, REVENUE), eps_qoq=_qoq(by_key, f, EPS),
        op_margin=_ratio(_value(f, OPER), rev),
        gross_margin_chg_yoy=round(gm - gm_prior, 4) if gm is not None and gm_prior is not None else None,
        log_market_cap=round(math.log(shares * close), 4) if shares and close and shares > 0 and close > 0 else None,
    )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", type=Path, default=DATA_DIR / "setups.jsonl")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "fundamentals.jsonl")
    a = ap.parse_args()
    done = existing_ids(a.out, "setup_id")
    todo = [s for s in read_models(a.setups, Setup) if s.setup_id not in done]
    client = FinnhubClient()
    rows = []
    for i, s in enumerate(sorted(todo, key=lambda s: s.ticker), 1):
        rows.append({"setup_id": s.setup_id, **fundamentals_at(s.ticker, s.posted_at, client)})
        if len(rows) >= 200 or i == len(todo):
            append_jsonl(a.out, rows)
            rows = []
            log.info("%d/%d done (finnhub calls %d)", i, len(todo), client.calls)
    n = sum(1 for _ in open(a.out))
    have = sum(1 for l in open(a.out) if '"filing_form": null' not in l)
    print(f"fundamentals: {n} setups, {have} with a filing before the post")


if __name__ == "__main__":
    main()
