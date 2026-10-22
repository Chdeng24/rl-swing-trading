"""Fake filled-trade feature table with a planted signal (SPEC section 10).

Lets the env and PPO be developed and tested before real data exists. The table has exactly the
columns `rl.env` expects from a real feature table (see `rl.env.TABLE_FEATURES` / `META_COLS`).

Planted signal (SPEC section 10): P(win) rises with `conviction` and falls with `atr_pct`, so mean R goes
from about -0.4 at conviction 0 to about +0.15 at conviction 1. With the v1 exits (+1% target / -5% stop)
a win is +0.2R and a loss is -1R, so the break-even win rate is ~83%. A good sizer should size down
low-conviction / high-ATR trades and size up the rest. `earnings_within_hold` is a weaker third signal.
Everything else is noise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = {
    "INTC": "tech", "AMD": "tech", "NVDA": "tech", "MU": "tech", "DRAM": "tech",
    "AMZN": "consumer", "TSLA": "consumer", "NKE": "consumer",
    "XOM": "energy", "OXY": "energy",
    "JPM": "financials", "GS": "financials",
    "PFE": "health", "MRNA": "health", "SPCX": "industrials", "BA": "industrials",
}

SL_PCT = 0.05
COST = 0.001  # 5 bps slippage on entry and exit
WIN_RET = 0.01 - COST  # +1% target
LOSS_RET = -SL_PCT - COST  # -5% stop
SESSION_OPEN_MIN = 9 * 60 + 30
SESSION_LEN_MIN = 390


def win_prob(conviction: np.ndarray, earnings_within_hold: np.ndarray, atr_pct: np.ndarray | float = 3.0) -> np.ndarray:
    """The planted signal. Exposed so tests can check the generator against it."""
    return np.clip(0.55 + 0.45 * conviction - 0.04 * (atr_pct - 3.0) - 0.10 * earnings_within_hold, 0.05, 0.98)


def _ts(day: pd.Timestamp, minute: int) -> pd.Timestamp:
    """Regular-session timestamp, `minute` minutes after 09:30 ET."""
    return (day + pd.Timedelta(minutes=SESSION_OPEN_MIN + int(minute))).tz_localize("America/New_York")


def make_synthetic(n_days: int = 400, seed: int = 0, start: str = "2025-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days + 6)  # +6 so 5-session holds stay in range
    spy_1d = rng.normal(0.0, 1.0, len(days))  # % return of SPY on the prior day
    spy_5d = pd.Series(spy_1d).rolling(5, min_periods=1).sum().to_numpy()
    tickers = list(TICKERS)

    rows = []
    for d_i in range(n_days):
        day = days[d_i]
        n_setups = max(1, rng.poisson(4))
        n_filled = rng.binomial(n_setups, 0.6)
        for k in range(n_filled):
            ticker = tickers[rng.integers(len(tickers))]
            conviction = float(rng.beta(2, 2))
            earn = float(rng.random() < 0.10)
            atr = float(rng.lognormal(np.log(3.0), 0.4))
            similar_count = int(rng.integers(0, 11))
            similar_mean_r = float(rng.normal(-0.05, 0.2)) if similar_count else np.nan

            fill_min = int(min(SESSION_LEN_MIN - 2, rng.exponential(60)))
            entry_time = _ts(day, fill_min)
            win = rng.random() < win_prob(np.array(conviction), np.array(earn), atr)
            if rng.random() < 0.05:  # neither level hit: exit at the 5th session's close
                exit_reason, ret = "max_hold", float(np.clip(rng.normal(-0.005, 0.015), LOSS_RET, WIN_RET))
                exit_day = 5
            elif win:
                exit_reason, ret = "target", WIN_RET
                exit_day = int(rng.choice([0, 0, 0, 1, 2]))
            else:
                exit_reason, ret = "stop", LOSS_RET
                exit_day = int(rng.integers(0, 5))
            if exit_day == 0:
                exit_min = int(rng.integers(fill_min + 1, SESSION_LEN_MIN))
            else:
                exit_min = int(rng.integers(0, SESSION_LEN_MIN))
            exit_time = _ts(days[d_i + exit_day], exit_min)

            rows.append(
                dict(
                    setup_id=f"syn{d_i:04d}:{ticker}:{k}",
                    ticker=ticker,
                    industry=TICKERS[ticker],
                    trade_date=day.date(),
                    entry_time=entry_time,
                    exit_time=exit_time,
                    exit_reason=exit_reason,
                    ret_pct=ret,
                    r_multiple=ret / SL_PCT,
                    atr_pct=atr,
                    gap_pct=float(rng.normal(0.0, 2.0)),
                    ret_5d=float(rng.normal(0.0, 4.0)),
                    rel_volume=float(rng.lognormal(0.0, 0.5)),
                    minutes_open_to_fill=float(fill_min),
                    spy_ret_1d=float(spy_1d[d_i]),
                    spy_ret_5d=float(spy_5d[d_i]),
                    earnings_within_hold=earn,
                    last_eps_surprise_pct=float(rng.normal(3.0, 10.0)),
                    analyst_net_change=float(rng.integers(-2, 3)),
                    news_count_48h=float(rng.poisson(3)),
                    bias=float(rng.choice([1.0, 1.0, -1.0])),
                    setups_in_post=float(n_setups),
                    tweet_stop_dist_pct=float(rng.uniform(0.5, 4.0)),
                    similar_mean_r=similar_mean_r,
                    similar_count=float(similar_count),
                    conviction=conviction,
                )
            )

    df = pd.DataFrame(rows).sort_values("entry_time", kind="stable").reset_index(drop=True)
    df["tweeter_win_rate_last20"] = recent_win_rate(df)
    # pure-noise fundamentals / news columns (separate RNG, so the planted-signal draws above are unchanged)
    extra = np.random.default_rng(seed + 1)
    n = len(df)
    df["has_fundamentals"] = (extra.random(n) < 0.85).astype(float)
    for c, sd in (("rev_yoy", 0.2), ("eps_yoy", 0.5), ("gross_margin", 0.15), ("net_margin", 0.1),
                  ("rev_qoq", 0.15), ("eps_qoq", 0.6), ("op_margin", 0.15), ("gross_margin_chg_yoy", 0.05)):
        df[c] = extra.normal(0.0, sd, n) * df["has_fundamentals"]
    df["log_market_cap"] = extra.normal(26.0, 1.5, n)
    for c, mu, sd in (("premarket_rel_volume", 0.05, 0.05), ("dist_sma20", 0.02, 0.1), ("dist_sma50", 0.04, 0.15),
                      ("days_to_earnings_est", 45, 25), ("vix_prev_close", 17, 4), ("vix_chg_5d", 0, 0.15),
                      ("sector_ret_5d", 0.005, 0.03), ("sector_ret_20d", 0.02, 0.06), ("stock_vs_sector_20d", 0, 0.2)):
        df[c] = extra.normal(mu, sd, n)
    df["days_since_filing"] = extra.uniform(0, 100, n) * df["has_fundamentals"]
    df["news_sentiment_signed"] = np.clip(extra.normal(0.0, 0.3, n), -1, 1)
    df["catalyst_confirmed"] = (extra.random(n) < 0.05).astype(float)
    df["news_contradicts_trade"] = (extra.random(n) < 0.02).astype(float)
    return df


def recent_win_rate(df: pd.DataFrame, window: int = 20) -> np.ndarray:
    """Point-in-time: win rate of the last `window` trades that EXITED strictly before each fill.
    NaN until at least one trade has exited (the env fills NaN with the train mean)."""
    exits = df.sort_values("exit_time")
    exit_times = exits["exit_time"].to_numpy()
    wins = (exits["r_multiple"].to_numpy() > 0).astype(float)
    out = np.full(len(df), np.nan)
    for i, t in enumerate(df["entry_time"].to_numpy()):
        n_done = np.searchsorted(exit_times, t, side="left")
        if n_done:
            out[i] = wins[max(0, n_done - window) : n_done].mean()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic_features.parquet")
    args = ap.parse_args()
    df = make_synthetic(args.days, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    q = pd.qcut(df["conviction"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    print(f"{len(df)} trades over {df['trade_date'].nunique()} days -> {args.out}")
    print(df.groupby(q, observed=True)["r_multiple"].agg(["mean", "count"]).round(3))


if __name__ == "__main__":
    main()
