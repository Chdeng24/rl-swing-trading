"""Extra point-in-time market features per filled setup -> data/market_extras.jsonl (joined by rl.env).

All values are knowable at the fill (entry_time), when the sizing decision is made:
- premarket_rel_volume: volume of the trade date's premarket bars (04:00-09:30 ET) / median daily volume of
  the 20 sessions completed before the trade date.
- dist_sma20 / dist_sma50: fill price / simple moving average of the last 20 / 50 completed daily closes - 1.
  Split-adjusted closes; the sim's fill prices are already on that basis (checked on NVDA's 2024 10:1 split
  and AMC/TLRY reverse splits).
- days_to_earnings_est: ESTIMATED sessions-free calendar days to the next report = last 10-Q/10-K accepted
  before the post (data/fundamentals.jsonl) + 91 days - trade date, clipped to [0, 91]. An estimate: filings
  land a few days to weeks after the release, and the free Finnhub calendar has no historical schedule.
- vix_prev_close, vix_chg_5d: CBOE VIX close of the last session before the trade date, and its 5-session
  % change (data/vix_daily.csv, from cdn.cboe.com).
- sector_ret_5d / sector_ret_20d: return of the stock's sector ETF over the last 5 / 20 completed sessions
  (Finnhub industry -> SPDR / industry ETF; SPY for ETFs, crypto and unmapped names), and
  stock_vs_sector_20d = the stock's own 20-session return minus the sector's.

    python -m analysis.market_extras
"""
from __future__ import annotations

import json
import logging
from datetime import date

import numpy as np
import pandas as pd

from common.config import DATA_DIR
from market.bars import load_daily, load_minute

log = logging.getLogger(__name__)
OUT = DATA_DIR / "market_extras.jsonl"
VIX = DATA_DIR / "vix_daily.csv"
COLS = ("premarket_rel_volume", "dist_sma20", "dist_sma50", "days_to_earnings_est", "vix_prev_close",
        "vix_chg_5d", "sector_ret_5d", "sector_ret_20d", "stock_vs_sector_20d")

SECTOR_ETF = {
    "Technology": "XLK", "Semiconductors": "SMH", "Media": "XLC", "Communications": "XLC",
    "Telecommunication": "XLC", "Financial Services": "XLF", "Banking": "KRE", "Insurance": "XLF",
    "Retail": "XRT", "Automobiles": "XLY", "Hotels, Restaurants & Leisure": "XLY",
    "Diversified Consumer Services": "XLY", "Textiles, Apparel & Luxury Goods": "XLY",
    "Consumer products": "XLP", "Food Products": "XLP", "Beverages": "XLP", "Pharmaceuticals": "XLV",
    "Health Care": "XLV", "Biotechnology": "XBI", "Life Sciences Tools & Services": "XLV",
    "Aerospace & Defense": "XLI", "Electrical Equipment": "XLI", "Airlines": "XLI", "Road & Rail": "XLI",
    "Commercial Services & Supplies": "XLI", "Machinery": "XLI", "Logistics & Transportation": "XLI",
    "Energy": "XLE", "Utilities": "XLU", "Real Estate": "XLRE", "Chemicals": "XLB", "Metals & Mining": "XLB",
}


def _closes_before(daily: pd.DataFrame, d: date) -> pd.DataFrame:
    """Daily bars of sessions strictly before trade date d (all closed before the open of d)."""
    return daily[daily["date"] < d]


def _ret(closes: pd.Series, n: int) -> float:
    return float(closes.iloc[-1] / closes.iloc[-n - 1] - 1) if len(closes) > n else np.nan


def _row(s, daily, sector_daily, vix, filing) -> dict:
    d = s.trade_date
    hist = _closes_before(daily, d)
    c = hist["close"].astype(float)
    r = {"setup_id": s.setup_id}

    pre = load_minute(s.ticker, d, part="pre")
    med_vol = hist["volume"].astype(float).tail(20).median() if len(hist) >= 10 else np.nan
    r["premarket_rel_volume"] = float(pre["volume"].sum() / med_vol) if len(pre) and med_vol > 0 else np.nan

    px = float(s.entry_px)  # sim fills are already on the split-adjusted basis of the daily bars
    for n in (20, 50):
        r[f"dist_sma{n}"] = float(px / c.tail(n).mean() - 1) if len(c) >= n else np.nan

    if filing is not None:
        nxt = pd.Timestamp(filing).tz_convert("America/New_York").date() + pd.Timedelta(days=91)
        r["days_to_earnings_est"] = float(np.clip((nxt - d).days, 0, 91))
    else:
        r["days_to_earnings_est"] = np.nan

    v = vix[vix.index < pd.Timestamp(d)]
    r["vix_prev_close"] = float(v.iloc[-1]) if len(v) else np.nan
    r["vix_chg_5d"] = _ret(v, 5)

    sc = _closes_before(sector_daily, d)["close"].astype(float)
    r["sector_ret_5d"], r["sector_ret_20d"] = _ret(sc, 5), _ret(sc, 20)
    r["stock_vs_sector_20d"] = _ret(c, 20) - r["sector_ret_20d"]
    return r


def build() -> pd.DataFrame:
    from eval.features import sector_lookup

    setups = pd.read_json(DATA_DIR / "setups.jsonl", lines=True)[["setup_id", "ticker"]]
    sims = pd.read_parquet(DATA_DIR / "sim_trades.parquet")
    sims = sims[sims["filled"].astype(bool)][["setup_id", "trade_date", "entry_px"]]
    df = sims.merge(setups, on="setup_id")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    fund = pd.read_json(DATA_DIR / "fundamentals.jsonl", lines=True)
    filing = dict(zip(fund["setup_id"], fund.get("filing_accepted", pd.Series(dtype=object))))

    vix = pd.read_csv(VIX, parse_dates=["DATE"], date_format="%m/%d/%Y").set_index("DATE")["CLOSE"].sort_index()
    industry = sector_lookup(sorted(df["ticker"].unique()))
    etf = {t: SECTOR_ETF.get(industry.get(t), "SPY") for t in df["ticker"].unique()}
    cache = {}

    def daily(t):
        if t not in cache:
            cache[t] = load_daily(t)
        return cache[t]

    rows = []
    for s in df.itertuples():
        f = filing.get(s.setup_id)
        rows.append(_row(s, daily(s.ticker), daily(etf[s.ticker]), vix,
                         f if isinstance(f, str) and f else None))
    out = pd.DataFrame(rows)
    unmapped = sorted({industry.get(t) for t, e in etf.items() if e == "SPY"} - {None})
    log.info("sector ETF = SPY for industries %s", unmapped)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = build()
    with OUT.open("w") as f:
        for r in out.to_dict("records"):
            f.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()})
                    + "\n")
    cov = {c: f"{out[c].notna().mean():.0%}" for c in COLS}
    log.info("wrote %s (%d filled setups); coverage %s", OUT, len(out), cov)
    print(out[list(COLS)].describe(percentiles=[0.1, 0.5, 0.9]).T.round(3).to_string())


if __name__ == "__main__":
    main()
