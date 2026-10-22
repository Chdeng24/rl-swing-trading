import shutil

import pandas as pd
import pytest

from common.config import FIXTURES_DIR
from common.io import read_models
from common.schemas import Order, Setup
from market import pit
from market.bars import daily_path
from sim.orders import build_order, build_orders, check_entry, planned_prices, tweet_risk_level

ROOT = FIXTURES_DIR / "bars"
SETUPS = {s.ticker: s for s in read_models(FIXTURES_DIR / "setups.jsonl", Setup)}


def test_planned_prices_long_short():
    assert planned_prices("long", 91, 92, 0.01, 0.05) == (92.0, 92.92, 87.4)
    assert planned_prices("short", 8.4, 8.6, 0.01, 0.05) == (8.4, 8.32, 8.82)
    assert planned_prices("long", 92, 91, 0.01, 0.05)[0] == 92.0  # zone given backwards


def test_check_entry():
    assert check_entry(92, 93.4) is None
    assert "15%" in check_entry(92, 120.0)
    assert check_entry(92, None) == "no prior close"


@pytest.mark.parametrize("bias,text,entry,level", [
    ("long", "Clean loss of the zone.", 92.0, None),
    ("long", "Back below 38 and the breakout failed.", 38.5, 38.0),
    ("long", "Under 140.", 144.0, 140.0),
    ("short", "Reclaim of 8.75.", 8.4, 8.75),
    ("long", "Loss of 91-92", 92.5, 92.0),
    ("long", "Loss of Friday's low.", 230.0, None),
    ("long", "Below 50", 92.0, None),  # > 15% away: not a plausible level
])
def test_tweet_risk_level(bias, text, entry, level):
    assert tweet_risk_level(bias, text, entry) == level


def test_build_orders_on_fixtures():
    orders, dropped = build_orders(list(SETUPS.values()), ROOT)
    assert not dropped and len(orders) == 5
    by = {o.ticker: o for o in orders}
    assert (by["INTC"].entry_limit, by["INTC"].take_profit, by["INTC"].stop) == (92.0, 92.92, 87.4)
    assert by["INTC"].tweet_stop_dist_pct is None
    assert by["SPCX"].tweet_stop_dist_pct == pytest.approx(4 / 144, abs=1e-5)
    assert by["SNAP"].bias == "short" and by["SNAP"].entry_limit == 8.4
    Order.model_validate(by["INTC"].model_dump())  # still a valid common Order


def test_far_entry_and_missing_bars_are_dropped():
    s = SETUPS["INTC"].model_copy(update={"zone_low": 120.0, "zone_high": 121.0})
    o, why = build_order(s, ROOT)
    assert o is None and "15%" in why
    s = SETUPS["INTC"].model_copy(update={"ticker": "NOPE", "setup_id": "x:NOPE"})
    assert build_order(s, ROOT) == (None, "no prior close")


def test_split_after_trade_date_converts_tweet_prices_to_adjusted_basis(tmp_path):
    """INTC 'later split 2:1': tweets quote pre-split prices (2x the adjusted bars)."""
    root = tmp_path / "bars"
    shutil.copytree(ROOT, root)
    raw = pd.read_parquet(daily_path("INTC", root))
    raw[["open", "high", "low", "close"]] *= 2
    daily_path("INTC", root, raw=True).parent.mkdir(parents=True)
    raw.to_parquet(daily_path("INTC", root, raw=True), index=False)

    s = SETUPS["INTC"].model_copy(update={"zone_low": 182.0, "zone_high": 184.0})
    lv = pit.get_prior_levels("INTC", s.posted_at, root)
    assert lv["split_factor"] == 2.0 and lv["prior_close"] == 186.8  # as traded that day
    o, why = build_order(s, root)
    assert why is None and o.split_factor == 2.0
    assert (o.entry_limit, o.take_profit, o.stop) == (92.0, 92.92, 87.4)  # adjusted basis for the bars
