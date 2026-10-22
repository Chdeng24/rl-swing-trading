"""Simulator unit tests (SPEC section 8), long and short, on tiny hand-made bars; plus fixtures/."""
from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from common.config import FIXTURES_DIR
from common.io import read_jsonl, read_models
from common.schemas import Setup
from market.finnhub import FinnhubClient
from sim.orders import build_orders
from sim.simulate import SLIPPAGE_BPS, simulate_bars, simulate_order

T0 = datetime(2026, 10, 19, 13, 30, tzinfo=timezone.utc)
TP, SL = 0.01, 0.05
SLIP = SLIPPAGE_BPS / 1e4


def bars(rows, day=0):
    """rows: list of (open, high, low, close)."""
    start = T0 + timedelta(days=day)
    return pd.DataFrame({
        "timestamp": [start + timedelta(minutes=i) for i in range(len(rows))],
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows],
        "volume": [1000] * len(rows),
    })


def mirror(rows):
    """Reflect long-test prices around 100 so the same scenario exercises the short side."""
    return [(200 - o, 200 - lo, 200 - h, 200 - c) for o, h, lo, c in rows]


QUIET = [(100.3, 100.6, 100.1, 100.4)]  # strictly inside stop 95 .. target 101 (and mirrored 99 .. 105)


def sim(bias, day0, *later, n_sessions=6):
    m = (lambda r: r) if bias == "long" else mirror
    rest = list(later) + [QUIET] * (n_sessions - 1 - len(later))
    sessions = [bars(m(day0))] + [bars(m(r), k + 1) for k, r in enumerate(rest)]
    return simulate_bars(bias, 100.0, sessions, tp_pct=TP, sl_pct=SL), sessions


def ret(bias, entry, exit_):
    sgn = 1 if bias == "long" else -1
    return sgn * (exit_ * (1 - sgn * SLIP) / (entry * (1 + sgn * SLIP)) - 1)


def px(bias, x):
    return x if bias == "long" else 200 - x


BOTH = pytest.mark.parametrize("bias", ["long", "short"])


@BOTH
def test_touch_does_not_fill_trade_through_does(bias):
    touch = [(101, 101.5, 100.00, 100.5), (100.5, 101, 100.00, 100.8)]
    f, _ = sim(bias, touch)
    assert not f.filled and f.exit_reason == "not_filled"
    through = [(101, 101.5, 100.00, 100.5), (100.5, 100.6, 99.99, 100.2)]
    f, _ = sim(bias, through)
    assert f.filled and f.entry_i == 1 and f.entry_px == 100.0


@BOTH
def test_bar_opening_past_limit_fills_at_open_and_levels_follow_the_fill(bias):
    f, _ = sim(bias, [(99.5, 99.8, 99.2, 99.6)])
    F = px(bias, 99.5)
    assert f.entry_px == F
    sgn = 1 if bias == "long" else -1
    assert f.target_px == pytest.approx(F * (1 + sgn * TP))
    assert f.stop_px == pytest.approx(F * (1 - sgn * SL))


@BOTH
def test_unfilled_order_expires_at_session_end(bias):
    day0 = [(101, 101.5, 100.5, 101)] * 3
    f, _ = sim(bias, day0, [(99, 99.5, 98, 99)])  # trades through next day: too late
    assert not f.filled and f.exit_reason == "not_filled" and f.ret_pct is None


@BOTH
def test_target_needs_trade_through(bias):
    day0 = [(100.5, 100.5, 99.9, 100.2), (100.2, 101.00, 100.1, 100.9), (100.9, 101.01, 100.5, 101)]
    f, s = sim(bias, day0)
    assert f.exit_reason == "target" and f.exit_px == pytest.approx(px(bias, 101.0))
    assert f.exit_time == s[0]["timestamp"][2] and f.hold_minutes == 2
    assert f.ret_pct == pytest.approx(ret(bias, 100.0, px(bias, 101.0)))
    assert f.r_multiple == pytest.approx(f.ret_pct / SL)
    assert 0 < f.ret_pct < TP  # slippage on both sides


@BOTH
def test_gap_past_stop_fills_at_open(bias):
    day0 = [(100.5, 100.5, 99.9, 100.2), (100.2, 100.4, 100.0, 100.3)]
    f, _ = sim(bias, day0, [(90.0, 91.0, 89.0, 90.5)])
    assert f.exit_reason == "stop" and f.gap_fill
    assert f.exit_px == pytest.approx(px(bias, 90.0))
    assert f.ret_pct == pytest.approx(ret(bias, 100.0, px(bias, 90.0)))
    assert f.ret_pct < -0.099  # gap risk is worse than the 5% stop


@BOTH
def test_gap_past_target_fills_at_open(bias):
    f, _ = sim(bias, [(100.5, 100.5, 99.9, 100.2)], [(103.0, 103.5, 102.0, 103.2)])
    assert f.exit_reason == "target" and f.gap_fill and f.exit_px == pytest.approx(px(bias, 103.0))


@BOTH
def test_same_bar_stop_and_target_assumes_stop(bias):
    day0 = [(100.5, 100.5, 99.9, 100.2), (100.2, 101.5, 94.5, 100.0)]
    f, _ = sim(bias, day0)
    assert f.exit_reason == "stop" and not f.gap_fill
    assert f.exit_px == pytest.approx(px(bias, 95.0))
    assert f.r_multiple == pytest.approx(ret(bias, 100.0, px(bias, 95.0)) / SL)
    assert f.r_multiple < -1


@BOTH
def test_entry_bar_checks_stop_only(bias):
    up = [(100.5, 102.0, 99.9, 100.5), (100.5, 100.6, 100.2, 100.4)]
    f, _ = sim(bias, up)
    assert f.exit_reason == "max_hold"  # the entry bar's spike through the target is ignored
    down = [(100.5, 100.6, 94.0, 94.5)]
    f, s = sim(bias, down)
    assert f.exit_reason == "stop" and f.exit_time == s[0]["timestamp"][0] and f.hold_minutes == 0


@BOTH
def test_max_hold_exits_at_fifth_session_close(bias):
    last = [(100.3, 100.6, 100.1, 100.4), (100.4, 100.7, 100.2, 100.55)]
    f, s = sim(bias, [(100.5, 100.5, 99.9, 100.2)], QUIET, QUIET, QUIET, QUIET, last)
    assert f.exit_reason == "max_hold" and f.exit_px == pytest.approx(px(bias, 100.55))
    assert f.exit_time == s[5]["timestamp"].iloc[-1]
    assert f.hold_minutes == 5 * 24 * 60 + 1


@BOTH
def test_open_position_with_missing_future_sessions_is_unresolved(bias):
    f, _ = sim(bias, [(100.5, 100.5, 99.9, 100.2)], n_sessions=2)
    assert f is None


def test_fixture_trades():
    """Outcome paths scripted in fixtures/make_fixtures.py; prices/returns per SPEC section 8."""
    root = FIXTURES_DIR / "bars"
    setups = read_models(FIXTURES_DIR / "setups.jsonl", Setup)
    ref = {r["setup_id"]: r for r in read_jsonl(FIXTURES_DIR / "sim_trades.jsonl")}
    orders, dropped = build_orders(setups, root)
    assert not dropped
    client = FinnhubClient(cache_dir=tempfile.mkdtemp(), offline=True)
    reasons = set()
    for order in orders:
        t, why = simulate_order(order, root, client)
        assert why is None, why
        r = ref[order.setup_id]
        reasons.add(t.exit_reason)
        assert (t.filled, t.exit_reason, t.gap_fill) == (r["filled"], r["exit_reason"], r["gap_fill"])
        if r["entry_time"]:
            assert t.entry_px == pytest.approx(r["entry_px"])
            assert t.entry_time == datetime.fromisoformat(r["entry_time"])
            if "ret_pct" in r:  # reference generated under the current SPEC (levels from the fill)
                assert t.exit_time == datetime.fromisoformat(r["exit_time"])
                assert t.ret_pct == pytest.approx(r["ret_pct"], abs=1e-5)
            assert t.r_multiple == pytest.approx(t.ret_pct / SL, abs=1e-4)
            assert t.minutes_open_to_fill == t.features["minutes_open_to_fill"]
    assert reasons == {"target", "not_filled", "max_hold", "stop"}
