"""Order builder (SPEC section 7): plain Python, no LLM. setups.jsonl -> data/orders.jsonl.

    entry_limit = zone_high for longs, zone_low for shorts (the edge price reaches first)
    take_profit = entry * (1 + TP_PCT) long / entry * (1 - TP_PCT) short   (planned; the simulator
    stop        = entry * (1 - SL_PCT) long / entry * (1 + SL_PCT) short    recomputes from the fill)
    tweet_stop_dist_pct = distance to a numeric level parsed from risk_text, else None (feature only)

Orders with |entry / prior_close - 1| > 15% (likely parse errors) or no prior daily bar are dropped and
logged to data/orders_dropped.jsonl. Tweet prices are as traded on the day; order prices are converted
to the split-adjusted basis of data/bars (see market.bars.split_factor).

Usage: python -m sim.orders [--setups data/setups.jsonl] [--out data/orders.jsonl]
"""
from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime
from pathlib import Path

from common.config import BARS_DIR, DATA_DIR, settings
from common.io import append_jsonl, existing_ids, read_models, write_jsonl
from common.schemas import Order, Setup
from market import pit
from market.bars import split_factor

log = logging.getLogger(__name__)

MAX_ENTRY_DEVIATION = 0.15
NUM_RE = re.compile(r"(?<![\w.])\$?(\d{1,5}(?:\.\d{1,4})?)(?![\w%]|\.\d)")


class OrderRecord(Order):
    """Order plus what the simulator needs for point-in-time features. Readers using Order ignore the
    extra fields."""
    posted_at: datetime
    split_factor: float = 1.0  # tweet price = order price * split_factor


def _px(x: float) -> float:
    return round(x, 4 if x < 1 else 2)


def planned_prices(bias: str, zone_low: float, zone_high: float, tp_pct: float | None = None,
                   sl_pct: float | None = None) -> tuple[float, float, float]:
    """(entry_limit, take_profit, stop) in the tweet's price basis."""
    tp = settings.tp_pct if tp_pct is None else tp_pct
    sl = settings.sl_pct if sl_pct is None else sl_pct
    lo, hi = sorted((zone_low, zone_high))
    entry = _px(hi if bias == "long" else lo)
    if bias == "long":
        return entry, _px(entry * (1 + tp)), _px(entry * (1 - sl))
    return entry, _px(entry * (1 - tp)), _px(entry * (1 + sl))


def check_entry(entry: float, prior_close: float | None) -> str | None:
    """Reason to drop the order, or None."""
    if prior_close is None:
        return "no prior close"
    if entry <= 0:
        return "non-positive entry"
    if abs(entry / prior_close - 1) > MAX_ENTRY_DEVIATION:
        return f"entry {entry} more than {MAX_ENTRY_DEVIATION:.0%} from prior close {prior_close}"
    return None


def tweet_risk_level(bias: str, risk_text: str, entry: float) -> float | None:
    """Numeric invalidation level in risk_text, if any: the highest number below a long's entry (lowest
    above a short's), else the number closest to entry. Numbers > 15% from entry are ignored."""
    nums = [float(m) for m in NUM_RE.findall(risk_text.replace(",", ""))]
    nums = [n for n in nums if abs(n / entry - 1) <= MAX_ENTRY_DEVIATION]
    if not nums:
        return None
    side = [n for n in nums if (n < entry if bias == "long" else n > entry)]
    if side:
        return max(side) if bias == "long" else min(side)
    return min(nums, key=lambda n: abs(n - entry))


def build_order(s: Setup, bars_root: Path = BARS_DIR) -> tuple[OrderRecord | None, str | None]:
    """(order, None) or (None, drop_reason). Checks run in the tweet's basis, then prices are converted."""
    entry, tp, stop = planned_prices(s.bias, s.zone_low, s.zone_high)
    levels = pit.get_prior_levels(s.ticker, s.posted_at, bars_root)
    why = check_entry(entry, levels.get("prior_close"))
    if why:
        return None, why
    lvl = tweet_risk_level(s.bias, s.risk_text, entry)
    f = split_factor(s.ticker, s.trade_date, bars_root)
    conv = (lambda x: x) if f == 1.0 else (lambda x: round(x / f, 6))
    return OrderRecord(
        setup_id=s.setup_id, ticker=s.ticker, bias=s.bias, trade_date=s.trade_date,
        entry_limit=conv(entry), take_profit=conv(tp), stop=conv(stop),
        tweet_stop_dist_pct=round(abs(entry - lvl) / entry, 5) if lvl is not None else None,
        posted_at=s.posted_at, split_factor=f,
    ), None


def build_orders(setups: list[Setup], bars_root: Path = BARS_DIR) -> tuple[list[OrderRecord], list[dict]]:
    orders, dropped = [], []
    for s in setups:
        o, why = build_order(s, bars_root)
        if o:
            orders.append(o)
        else:
            dropped.append({"setup_id": s.setup_id, "ticker": s.ticker, "trade_date": s.trade_date,
                            "zone_low": s.zone_low, "zone_high": s.zone_high, "reason": why})
    return orders, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", default=DATA_DIR / "setups.jsonl", type=Path)
    ap.add_argument("--out", default=DATA_DIR / "orders.jsonl", type=Path)
    ap.add_argument("--bars", default=BARS_DIR, type=Path)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    setups = read_models(a.setups, Setup)
    done = existing_ids(a.out, "setup_id")
    # Dropped setups are re-checked every run (new bars may make them valid), so rewrite that log.
    orders, dropped = build_orders([s for s in setups if s.setup_id not in done], a.bars)
    append_jsonl(a.out, orders)
    dropped_path = a.out.with_name(a.out.stem + "_dropped.jsonl")
    write_jsonl(dropped_path, dropped)
    for d in dropped:
        log.info("dropped %s %s: %s", d["setup_id"], d["trade_date"], d["reason"])
    log.info("orders: %d new, %d already present, %d dropped -> %s", len(orders), len(done), len(dropped),
             dropped_path)


if __name__ == "__main__":
    main()
