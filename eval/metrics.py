"""Dollar P&L metrics and the paired block bootstrap (SPEC section 11).

Unlimited bankroll: a trade at multiplier m deploys m x $100 and makes m x $100 x ret_pct. Arms deploy
different amounts, so they are compared on scale-free numbers: the Sharpe of daily dollar P&L and the return
on capital deployed (total P&L / total dollars put into trades).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from market import calendar as cal

TRADING_DAYS = 252
BREAKEVEN_WIN_RATE = 0.05 / (0.05 + 0.01)  # +1% target / -5% stop, before costs


def _et_date(ts) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(cal.ET).dt.date


def daily_pnl(trades: pd.DataFrame, start, end, col: str = "pnl") -> pd.Series:
    """Dollar P&L booked on the exit date (ET), one value per session in [start, max(end, last exit)].

    `trades` needs `exit_time` and `col` (dollars). Days with no exits are 0.
    """
    by_day = trades[col].astype(float).groupby(_et_date(trades["exit_time"])).sum() if len(trades) else pd.Series(
        dtype=float)
    last = max([end, *by_day.index]) if len(by_day) else end
    # exits always fall in a session on real data; the union keeps P&L from being dropped if one doesn't
    days = sorted({s.date for s in cal.sessions_between(start, last)} | set(by_day.index))
    return by_day.reindex(days, fill_value=0.0).rename(col)


def sharpe(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def max_dollar_drawdown(pnl: pd.Series | np.ndarray) -> float:
    """Largest peak-to-trough fall of cumulative dollar P&L (starting from 0)."""
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(pnl, dtype=float))])
    return float((np.maximum.accumulate(cum) - cum).max())


def peak_dollars_open(trades: pd.DataFrame) -> float:
    """Most dollars simultaneously in open trades (a position is open on [entry_time, exit_time))."""
    t = trades[trades["dollars"] > 0]
    if t.empty:
        return 0.0
    ev = pd.concat([pd.DataFrame({"t": pd.to_datetime(t["entry_time"], utc=True), "d": t["dollars"], "k": 1}),
                    pd.DataFrame({"t": pd.to_datetime(t["exit_time"], utc=True), "d": -t["dollars"], "k": 0})])
    ev = ev.sort_values(["t", "k"], kind="stable")  # exits before entries at the same instant
    return float(ev["d"].cumsum().max())


def arm_metrics(trades: pd.DataFrame, daily: pd.Series) -> dict:
    """`trades`: one row per filled trade with mult, dollars, pnl, ret_pct. Trade stats (win rate, average
    return, trade count) count trades actually taken (mult > 0); average multiplier is over all trades."""
    taken = trades[trades["dollars"] > 0]
    deployed = float(trades["dollars"].sum())
    total = float(trades["pnl"].sum())
    nan = float("nan")
    return {
        "sharpe": sharpe(daily),
        "roc_pct": 100 * total / deployed if deployed > 0 else nan,
        "total_pnl": total,
        "max_dd_dollars": max_dollar_drawdown(daily),
        "win_rate": float((taken["ret_pct"] > 0).mean()) if len(taken) else nan,
        "avg_ret_pct": 100 * float(taken["ret_pct"].mean()) if len(taken) else nan,
        "avg_mult": float(trades["mult"].mean()) if len(trades) else nan,
        "deployed": deployed,
        "peak_open_dollars": peak_dollars_open(trades),
        "trades": int(len(taken)),
        "candidates": int(len(trades)),
        "days": int(len(daily)),
    }


def block_bootstrap_indices(n: int, block: int = 5, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """Circular moving-block bootstrap: (n_boot, n) day indices. Blocks keep short-range autocorrelation
    (overlapping multi-day holds) that an i.i.d. bootstrap would destroy."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def _ci(point: float, d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    if not len(d):
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_le_0": float("nan")}
    return {"diff": point, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_le_0": float((d <= 0).mean())}


def sharpe_diff_ci(a: pd.Series, b: pd.Series, block: int = 5, n_boot: int = 5000, seed: int = 0) -> dict:
    """95% CI for Sharpe(a) - Sharpe(b) of daily dollar P&L, PAIRED: both arms resample the same days, since
    they trade the same setups and differ only in sizing."""
    a, b = a.align(b, fill_value=0.0)
    x, y = a.to_numpy(), b.to_numpy()
    idx = block_bootstrap_indices(len(x), block, n_boot, seed)

    def _sh(m):
        sd = m.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, m.mean(axis=1) / sd * np.sqrt(TRADING_DAYS), np.nan)

    return _ci(sharpe(x) - sharpe(y), _sh(x[idx]) - _sh(y[idx]))


def roc_diff_ci(pnl_a: pd.Series, dep_a: pd.Series, pnl_b: pd.Series, dep_b: pd.Series, block: int = 5,
                n_boot: int = 5000, seed: int = 0) -> dict:
    """95% CI for ROC(a) - ROC(b) in percentage points, resampling the same day blocks for both arms. Each
    series is per exit day (P&L and dollars deployed booked on the trade's exit date)."""
    frame = pd.concat([pnl_a, dep_a, pnl_b, dep_b], axis=1).fillna(0.0).to_numpy()
    idx = block_bootstrap_indices(len(frame), block, n_boot, seed)
    s = frame[idx].sum(axis=1)  # (n_boot, 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 100 * (s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3])
    tot = frame.sum(axis=0)
    point = 100 * (tot[0] / tot[1] - tot[2] / tot[3]) if tot[1] > 0 and tot[3] > 0 else float("nan")
    return _ci(point, d)


def roc_ci(pnl: pd.Series, dep: pd.Series, block: int = 5, n_boot: int = 5000, seed: int = 0) -> dict:
    """95% CI for one arm's return on capital deployed (%), resampling blocks of test days (P&L and dollars
    deployed both booked on each trade's exit day)."""
    frame = pd.concat([pnl, dep], axis=1).fillna(0.0).to_numpy()
    tot = frame.sum(axis=0)
    point = 100 * tot[0] / tot[1] if tot[1] > 0 else float("nan")
    idx = block_bootstrap_indices(len(frame), block, n_boot, seed)
    s = frame[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 * s[:, 0] / s[:, 1]
    r = r[np.isfinite(r)]
    if not len(r):
        return {"roc": point, "lo": float("nan"), "hi": float("nan")}
    return {"roc": point, "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5))}
