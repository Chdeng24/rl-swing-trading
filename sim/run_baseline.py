"""Arm A baseline: every filled trade at multiplier 1.0 (SPEC section 9). Prints the summary.

Usage: python -m sim.run_baseline [--trades data/sim_trades.parquet] [--orders data/orders.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import DATA_DIR, settings
from common.io import read_jsonl
from market import calendar as cal

BASE_DOLLARS = 100.0  # arm A: $100 per filled trade, unlimited bankroll (SPEC size rule)


def sessions_held(entry: pd.Timestamp, exit_: pd.Timestamp) -> int:
    return len(cal.sessions_between(entry.tz_convert(cal.ET).date(), exit_.tz_convert(cal.ET).date())) - 1


def summarize(trades: pd.DataFrame, n_orders: int | None = None, n_skipped: int | None = None,
              n_dropped: int | None = None) -> dict:
    filled = trades[trades["filled"]].copy()
    r = filled["r_multiple"].astype(float)
    ret = filled["ret_pct"].astype(float)
    wins, losses = r[r > 0], r[r <= 0]
    tp, sl = settings.tp_pct, settings.sl_pct
    hold_h = filled["hold_minutes"].astype(float) / 60
    filled["sessions_held"] = [sessions_held(a, b) for a, b in zip(filled["entry_time"], filled["exit_time"])]
    breakeven = (-losses.mean() / (wins.mean() - losses.mean())) if len(wins) and len(losses) else None

    # Arm A dollars: $100 per trade, P&L booked on the exit date; unlimited bankroll, so scale-free
    # metrics are return on capital deployed and Sharpe of daily dollar P&L.
    filled["pnl"] = BASE_DOLLARS * ret
    filled["exit_date"] = filled["exit_time"].dt.tz_convert(cal.ET).dt.date
    daily = filled.groupby("exit_date")["pnl"].sum()
    if len(daily):
        days = cal.sessions_between(min(trades["trade_date"]), max(daily.index))
        daily = daily.reindex([s.date for s in days], fill_value=0.0)
    cum = daily.cumsum()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if len(daily) > 1 and daily.std() > 0 else None
    events = sorted([(t, 1) for t in filled["entry_time"]] + [(t, -1) for t in filled["exit_time"]],
                    key=lambda x: (x[0], x[1]))  # exits before entries at the same minute
    open_n = peak = 0
    for _, step in events:
        open_n += step
        peak = max(peak, open_n)

    return {
        "orders": n_orders,
        "orders_dropped_sanity": n_dropped,
        "skipped_no_data_or_unresolved": n_skipped,
        "simulated": int(len(trades)),
        "filled": int(len(filled)),
        "fill_rate": float(len(filled) / len(trades)) if len(trades) else None,
        "win_rate": float((r > 0).mean()) if len(r) else None,
        "target_hit_rate": float((filled["exit_reason"] == "target").mean()) if len(r) else None,
        "breakeven_win_rate_nominal": (sl / (sl + tp)),
        "breakeven_win_rate_observed": None if breakeven is None else float(breakeven),
        "avg_ret_pct": float(ret.mean()) if len(r) else None,
        "median_ret_pct": float(ret.median()) if len(r) else None,
        "avg_r": float(r.mean()) if len(r) else None,
        "median_r": float(r.median()) if len(r) else None,
        "total_r": float(r.sum()),
        "avg_win_r": float(wins.mean()) if len(wins) else None,
        "avg_loss_r": float(losses.mean()) if len(losses) else None,
        "exit_reasons": filled["exit_reason"].value_counts().to_dict(),
        "gap_fills": int(filled["gap_fill"].sum()),
        "avg_hold_hours": float(hold_h.mean()) if len(r) else None,
        "avg_hold_sessions": float(filled["sessions_held"].mean()) if len(r) else None,
        "by_bias": {
            b: {"filled": int(len(g)), "win_rate": float((g["r_multiple"] > 0).mean()), "avg_r": float(g["r_multiple"].mean())}
            for b, g in filled.assign(bias=filled["features"].map(lambda f: "short" if json.loads(f).get("bias_short") else "long")).groupby("bias")
        },
        "arm_a_total_pnl_usd": float(filled["pnl"].sum()),
        "arm_a_capital_deployed_usd": float(BASE_DOLLARS * len(filled)),
        "arm_a_return_on_capital_deployed": float(filled["pnl"].sum() / (BASE_DOLLARS * len(filled))) if len(filled) else None,
        "arm_a_max_drawdown_usd": float((cum - cum.cummax().clip(lower=0)).min()) if len(cum) else None,
        "arm_a_sharpe_daily_usd": sharpe,
        "arm_a_peak_usd_open": float(BASE_DOLLARS * peak),
        "first_trade_date": str(min(trades["trade_date"])) if len(trades) else None,
        "last_trade_date": str(max(trades["trade_date"])) if len(trades) else None,
    }


def fmt(s: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{x:.2%}"  # noqa: E731
    num = lambda x, n=3: "n/a" if x is None else f"{x:+.{n}f}"  # noqa: E731
    be = s["breakeven_win_rate_nominal"]
    verdict = "ABOVE" if s["win_rate"] is not None and s["win_rate"] > be else "BELOW"
    lines = [
        "=== Arm A baseline (all filled trades, 1.0x) ===",
        f"period              {s['first_trade_date']} .. {s['last_trade_date']}",
        f"orders              {s['orders']}  (dropped by 15% check: {s['orders_dropped_sanity']}; "
        f"not simulated, no bars / unresolved: {s['skipped_no_data_or_unresolved']})",
        f"simulated setups    {s['simulated']}",
        f"filled              {s['filled']}  fill rate {pct(s['fill_rate'])}",
        f"win rate (R>0)      {pct(s['win_rate'])}  vs ~{be:.1%} needed for +1%/-5% before costs -> {verdict}",
        f"target hit rate     {pct(s['target_hit_rate'])}",
        f"breakeven (observed avg win/loss R, after costs)  {pct(s['breakeven_win_rate_observed'])}",
        f"average return      {pct(s['avg_ret_pct'])} per trade after costs (median {pct(s['median_ret_pct'])})",
        f"average R           {num(s['avg_r'])}  (median {num(s['median_r'])}, total {num(s['total_r'], 1)})",
        f"avg win / loss R    {num(s['avg_win_r'])} / {num(s['avg_loss_r'])}",
        f"exit reasons        {s['exit_reasons']}  gap fills {s['gap_fills']}",
        f"average hold        {s['avg_hold_hours']:.1f} h ({s['avg_hold_sessions']:.2f} sessions after entry day)"
        if s["avg_hold_hours"] is not None else "average hold        n/a",
        f"by bias             {s['by_bias']}",
        f"arm A $100/trade    total P&L ${s['arm_a_total_pnl_usd']:,.2f} on ${s['arm_a_capital_deployed_usd']:,.0f} deployed "
        f"(return on capital deployed {pct(s['arm_a_return_on_capital_deployed'])}), max DD ${s['arm_a_max_drawdown_usd']:,.2f}, "
        f"Sharpe (daily $ P&L) {num(s['arm_a_sharpe_daily_usd'], 2)}, peak open ${s['arm_a_peak_usd_open']:,.0f}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trades", default=DATA_DIR / "sim_trades.parquet", type=Path)
    ap.add_argument("--orders", default=DATA_DIR / "orders.jsonl", type=Path)
    ap.add_argument("--out", default=DATA_DIR / "baseline_summary.json", type=Path)
    a = ap.parse_args()
    trades = pd.read_parquet(a.trades)
    for c in ("entry_time", "exit_time"):
        trades[c] = pd.to_datetime(trades[c], utc=True)
    trades["trade_date"] = pd.to_datetime(trades["trade_date"]).dt.date
    n_orders = sum(1 for _ in read_jsonl(a.orders)) if a.orders.exists() else None
    skipped = a.trades.with_name(a.trades.stem + "_skipped.jsonl")
    n_skipped = sum(1 for _ in read_jsonl(skipped)) if skipped.exists() else None
    dropped = a.orders.with_name(a.orders.stem + "_dropped.jsonl")
    n_dropped = sum(1 for _ in read_jsonl(dropped)) if dropped.exists() else None
    s = summarize(trades, n_orders, n_skipped, n_dropped)
    a.out.write_text(json.dumps(s, indent=2, default=str))
    print(fmt(s))


if __name__ == "__main__":
    main()
