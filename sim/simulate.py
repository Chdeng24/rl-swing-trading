"""Limit-order fill simulator on regular-session 1-minute bars (SPEC section 8), longs and shorts.

Nothing is executed; we only ask whether historical prices reached our limits.

Long (short mirrors every comparison; tick = $0.01):
  entry   buy limit L, live during trade_date's regular session only. Fills on the first bar with
          low <= L - tick (trade-through, a touch is not enough) at min(L, open).
  levels  recomputed from the actual fill F: target T = F * (1 + TP_PCT), stop S = F * (1 - SL_PCT).
  stop    low <= S, fill min(S, open). Checked from the entry bar on.
  target  high >= T + tick, fill max(T, open). Not checked on the entry bar (print order unknown).
  order   a bar that opens already past a level fills at that open (gap_fill=True when it is a later
          session's first bar). Otherwise a bar that hits both stop and target counts as the stop.
  hold    up to the close of the 5th session after trade_date, then exit at that bar's close.
  costs   5 bps slippage on entry and on exit. entry_px / exit_px are the fill prices before slippage;
          ret_pct = sgn * (exit_eff / entry_eff - 1) with entry_eff = F * (1 + sgn * 5bp),
          exit_eff = exit * (1 - sgn * 5bp). r_multiple = ret_pct / SL_PCT.

Usage: python -m sim.simulate [--orders data/orders.jsonl] [--out data/sim_trades.parquet]
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import BARS_DIR, DATA_DIR, settings
from common.io import append_jsonl, existing_ids, read_jsonl, read_models, write_jsonl
from common.schemas import SimTrade
from market import calendar as cal
from market import pit
from market.bars import has_minute, load_minute
from market.finnhub import FinnhubClient
from sim.orders import OrderRecord

log = logging.getLogger(__name__)

TICK = 0.01
SLIPPAGE_BPS = 5.0
MAX_HOLD_SESSIONS = 5


@dataclass
class Fill:
    filled: bool
    entry_i: int | None = None
    entry_time: datetime | None = None
    entry_px: float | None = None
    stop_px: float | None = None
    target_px: float | None = None
    exit_time: datetime | None = None
    exit_px: float | None = None
    exit_reason: str = "not_filled"
    gap_fill: bool = False
    ret_pct: float | None = None
    r_multiple: float | None = None
    hold_minutes: int | None = None


def simulate_bars(bias: str, entry_limit: float, sessions: list[pd.DataFrame], tp_pct: float | None = None,
                  sl_pct: float | None = None, max_hold: int = MAX_HOLD_SESSIONS, tick: float = TICK,
                  slippage_bps: float = SLIPPAGE_BPS) -> Fill | None:
    """Simulate one order. `sessions[0]` is trade_date, then the following sessions in order; each a
    regular-session minute-bar frame (may be empty for a halted/missing day).

    Returns None when the trade is still open after the sessions provided but fewer than max_hold + 1
    were given (outcome unknown yet).
    """
    tp = settings.tp_pct if tp_pct is None else tp_pct
    sl = settings.sl_pct if sl_pct is None else sl_pct
    long = bias == "long"
    sgn = 1.0 if long else -1.0
    L = entry_limit

    def arr(df):
        return (df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float),
                df["close"].to_numpy(float), list(df["timestamp"]))

    # --- entry: first trade-through on trade_date
    o, h, lo, c, ts = arr(sessions[0])
    idx = np.flatnonzero((lo <= L - tick) if long else (h >= L + tick))
    if len(idx) == 0:
        return Fill(filled=False)
    ei = int(idx[0])
    F = float(min(L, o[ei]) if long else max(L, o[ei]))
    S, T = F * (1 - sgn * sl), F * (1 + sgn * tp)
    res = Fill(filled=True, entry_i=ei, entry_time=ts[ei].to_pydatetime(), entry_px=F, stop_px=S, target_px=T)

    def stop_hit(i):
        return lo[i] <= S if long else h[i] >= S

    def target_hit(i):
        return h[i] >= T + tick if long else lo[i] <= T - tick

    def opened_past_stop(i):
        return o[i] <= S if long else o[i] >= S

    def opened_past_target(i):
        return o[i] >= T + tick if long else o[i] <= T - tick

    def stop_fill(i):
        return min(S, o[i]) if long else max(S, o[i])

    def target_fill(i):
        return max(T, o[i]) if long else min(T, o[i])

    exit_ = None
    last_bar = None
    for k, df in enumerate(sessions[: max_hold + 1]):
        o, h, lo, c, ts = arr(df)
        for i in range(ei if k == 0 else 0, len(o)):
            first_of_session = k > 0 and i == 0
            if k == 0 and i == ei:
                if stop_hit(i):  # entry bar: only the stop is checked
                    exit_ = (ts[i], stop_fill(i), "stop", False)
            elif opened_past_stop(i):
                exit_ = (ts[i], stop_fill(i), "stop", first_of_session)
            elif opened_past_target(i):
                exit_ = (ts[i], target_fill(i), "target", first_of_session)
            elif stop_hit(i):  # also covers stop + target in the same bar -> stop
                exit_ = (ts[i], stop_fill(i), "stop", False)
            elif target_hit(i):
                exit_ = (ts[i], target_fill(i), "target", False)
            if exit_:
                break
        if len(o):
            last_bar = (ts[-1], c[-1])
        if exit_:
            break
    if exit_ is None:
        if len(sessions) < max_hold + 1:
            return None
        exit_ = (last_bar[0], last_bar[1], "max_hold", False)

    t, px, reason, gap = exit_
    slip = slippage_bps / 1e4
    entry_eff, exit_eff = F * (1 + sgn * slip), float(px) * (1 - sgn * slip)
    res.exit_time = t.to_pydatetime()
    res.exit_px = float(px)
    res.exit_reason = reason
    res.gap_fill = bool(gap)
    res.ret_pct = float(sgn * (exit_eff / entry_eff - 1))
    res.r_multiple = res.ret_pct / sl
    res.hold_minutes = int((res.exit_time - res.entry_time).total_seconds() // 60)
    return res


# --------------------------------------------------------------------------- features + runner


def hold_window(trade_date: date, max_hold: int = MAX_HOLD_SESSIONS) -> list[date]:
    return [trade_date] + [s.date for s in cal.next_sessions(trade_date, max_hold)]


def _rel_volume(order: OrderRecord, day0: pd.DataFrame, fill_i: int | None, bars_root: Path) -> float | None:
    """Volume from the open up to (not including) the fill bar vs the prior session's same minutes.
    For unfilled orders and first-minute fills, the whole-session-to-date window is not meaningful, so
    the first 30 minutes are used (known only after 10:00, but unfilled trades never reach the env)."""
    n = fill_i if fill_i else 30
    prior = cal.prev_session(order.trade_date).date
    pdf = load_minute(order.ticker, prior, bars_root)
    if pdf.empty or day0.empty:
        return None
    p_open = cal.session(prior).open
    d_open = cal.session(order.trade_date).open
    cut = pd.Timedelta(minutes=n)
    num = day0.loc[day0["timestamp"] < d_open + cut, "volume"].sum()
    den = pdf.loc[pdf["timestamp"] < p_open + cut, "volume"].sum()
    return round(float(num / den), 4) if den > 0 else None


def features_for(order: OrderRecord, day0: pd.DataFrame, fill: Fill, bars_root: Path,
                 earnings: list[date]) -> dict:
    """Observation inputs known at fill time (pre-open context plus the fill itself). No outcomes."""
    levels = pit.get_prior_levels(order.ticker, order.posted_at, bars_root)
    ctx = pit.get_daily_context(order.ticker, order.posted_at, bars_root)
    # pit reports the as-of price basis; orders and bars are split-adjusted
    prior_close = levels["prior_close"] / levels["split_factor"] if levels.get("prior_close") else None
    sess = cal.session(order.trade_date)
    window = hold_window(order.trade_date)
    next_d = window[1]
    open_px = float(day0["open"].iloc[0]) if len(day0) else None
    return {
        "bias_short": int(order.bias == "short"),
        "stop_dist_pct": settings.sl_pct,
        "tweet_stop_dist_pct": order.tweet_stop_dist_pct,
        "atr_pct": levels.get("atr_pct"),
        "gap_pct": round(open_px / prior_close - 1, 5) if open_px and prior_close else None,
        "premarket_gap_pct": ctx.get("gap_pct"),
        "premarket_rel_volume": ctx.get("premarket_rel_volume"),
        "trend_20d_pct": ctx.get("trend_20d_pct"),
        "entry_vs_prior_close_pct": round(order.entry_limit / prior_close - 1, 5) if prior_close else None,
        "rel_volume": _rel_volume(order, day0, fill.entry_i, bars_root),
        "minutes_open_to_fill": int((fill.entry_time - sess.open).total_seconds() // 60) if fill.filled else None,
        "spy_return_prior_day": pit.spy_prior_day_return(order.posted_at, bars_root),
        "earnings_within_1d": any(order.trade_date <= d <= next_d for d in earnings),
        "earnings_within_hold": any(window[0] <= d <= window[-1] for d in earnings),
    }


def simulate_order(order: OrderRecord, bars_root: Path = BARS_DIR, client: FinnhubClient | None = None
                   ) -> tuple[SimTrade | None, str | None]:
    """Returns (trade, None) or (None, skip_reason)."""
    window = hold_window(order.trade_date)
    if not has_minute(order.ticker, order.trade_date, bars_root):
        return None, "no_bars_trade_date"
    sessions = []
    for d in window:
        if not has_minute(order.ticker, d, bars_root):
            break  # not downloaded yet / in the future: stop here, simulate_bars reports unresolved
        sessions.append(load_minute(order.ticker, d, bars_root))
    if sessions[0].empty:
        return None, "empty_bars_trade_date"
    fill = simulate_bars(order.bias, order.entry_limit, sessions)
    if fill is None:
        return None, "unresolved"
    try:
        earnings = pit.earnings_dates(order.ticker, order.posted_at, client, bars_root)
    except Exception as e:  # earnings feature is optional; never block the simulation on it
        log.warning("earnings lookup failed for %s: %s", order.ticker, e)
        earnings = []
    feats = features_for(order, sessions[0], fill, bars_root, earnings)
    r4 = lambda x: None if x is None else round(x, 4)  # noqa: E731
    t = SimTrade(
        setup_id=order.setup_id, trade_date=order.trade_date, filled=fill.filled,
        entry_time=fill.entry_time, entry_px=r4(fill.entry_px),
        stop_px=r4(fill.stop_px) if fill.filled else order.stop,
        target_px=r4(fill.target_px) if fill.filled else order.take_profit,
        exit_time=fill.exit_time, exit_px=r4(fill.exit_px), exit_reason=fill.exit_reason,
        gap_fill=fill.gap_fill, ret_pct=None if fill.ret_pct is None else round(fill.ret_pct, 6),
        r_multiple=r4(fill.r_multiple), hold_minutes=fill.hold_minutes,
        minutes_open_to_fill=feats["minutes_open_to_fill"], features=feats,
    )
    return t, None


def trades_to_frame(rows: list[dict]) -> pd.DataFrame:
    """Same layout as fixtures/sim_trades.parquet: features as a JSON string column."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["features"] = df["features"].map(lambda f: f if isinstance(f, str) else json.dumps(f))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--orders", default=DATA_DIR / "orders.jsonl", type=Path)
    ap.add_argument("--out", default=DATA_DIR / "sim_trades.parquet", type=Path)
    ap.add_argument("--bars", default=BARS_DIR, type=Path)
    ap.add_argument("--offline", action="store_true", help="Finnhub cache only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    jsonl = a.out.with_suffix(".jsonl")  # append-only log that makes the run resumable
    skipped_path = a.out.with_name(a.out.stem + "_skipped.jsonl")
    done = existing_ids(jsonl, "setup_id")
    orders = [o for o in read_models(a.orders, OrderRecord) if o.setup_id not in done]
    client = FinnhubClient(offline=a.offline)
    skipped, n_new = [], 0
    for i, o in enumerate(orders):
        t, why = simulate_order(o, a.bars, client)
        if t is None:
            skipped.append({"setup_id": o.setup_id, "ticker": o.ticker, "trade_date": o.trade_date, "reason": why})
        else:
            append_jsonl(jsonl, [t])
            n_new += 1
        if (i + 1) % 200 == 0:
            log.info("simulated %d/%d", i + 1, len(orders))
    write_jsonl(skipped_path, skipped)
    rows = list(read_jsonl(jsonl))
    trades_to_frame(rows).to_parquet(a.out, index=False)
    reasons = pd.Series([s["reason"].split(":")[0] for s in skipped]).value_counts().to_dict()
    log.info("sim: %d new trades, %d total -> %s; skipped %d %s", n_new, len(rows), a.out, len(skipped), reasons)


if __name__ == "__main__":
    main()
