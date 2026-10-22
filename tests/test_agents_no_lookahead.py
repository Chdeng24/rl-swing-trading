"""NO LOOKAHEAD for the context agent (SPEC section 9): every tool result the model can see is built
only from data stamped strictly before as_of = posted_at.

Three layers:
1. Each tool, run on the fixtures with a fake Finnhub that also holds future news/earnings: every timestamp
   in the output precedes as_of, and future earnings appear as a date only.
2. Poisoning: overwrite all bars at/after as_of with absurd values; tool outputs must not change.
3. find_similar_setups against a scratch pgvector table: rows resolved at/after as_of are never returned.
Plus the full agent loop with a scripted model: tools are bound to as_of (a model-supplied as_of is ignored)
and the 6-call budget holds.
"""
from __future__ import annotations

import asyncio
import math
import json
import re
import shutil
import uuid
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from agents import context as ctx
from agents import embed
from common.config import FIXTURES_DIR
from common.schemas import Setup
from market import calendar as cal
from market.finnhub import FinnhubClient

ROOT = FIXTURES_DIR / "bars"
ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
ISO_D = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Keys whose value is a label, not observed data: the as_of echo itself, the session the post belongs to,
# the next earnings date (a public schedule or a past-only estimate, never actuals) and the trade's own hold
# window (calendar sessions, not observed data).
LABEL_KEYS = {"as_of", "session_date", "next_scheduled", "hold_window", "next_date"}


class FakeFinnhub(FinnhubClient):
    """Offline Finnhub holding events on both sides of as_of."""

    def __init__(self, as_of: datetime):
        super().__init__(offline=True)
        self.as_of = as_of

    def earnings_calendar(self, symbol):
        d = self.as_of.astimezone(cal.ET).date()
        return [
            {"date": (d - timedelta(days=90)).isoformat(), "hour": "amc", "epsActual": 0.5, "epsEstimate": 0.4,
             "revenueActual": 1e9, "revenueEstimate": 9e8, "symbol": symbol},
            {"date": (d + timedelta(days=1)).isoformat(), "hour": "amc", "epsActual": 99.0, "epsEstimate": 0.6,
             "revenueActual": 9e12, "revenueEstimate": 1e9, "symbol": symbol},
        ]

    def company_news(self, symbol, frm, to):
        t = self.as_of.timestamp()
        mk = lambda dt, h: {"datetime": int(t + dt), "headline": h, "source": "x", "summary": h}
        return [mk(-3600, "PAST: one hour before"), mk(0, "FUTURE: exactly at as_of"),
                mk(60, "FUTURE: one minute after"), mk(86400, "FUTURE: next day"),
                mk(-49 * 3600, "PAST: outside 48h lookback")]

    def earnings_surprises(self, symbol):
        # Quarter ended 2026-09-30: its report date is unknown before as_of, so it must never surface as
        # an upcoming date inferred from (future) volume.
        return [{"period": "2026-09-30", "actual": 77.0, "estimate": 1.0},
                {"period": "2026-06-30", "actual": 1.1, "estimate": 1.0}]

    def recommendation_trends(self, symbol):
        d = self.as_of.astimezone(cal.ET).date()
        this_month = date(d.year, d.month, 1)
        prev = (this_month - timedelta(days=1)).replace(day=1)
        prev2 = (prev - timedelta(days=1)).replace(day=1)
        row = lambda p, b: {"period": p.isoformat(), "strongBuy": 0, "buy": b, "hold": 3, "sell": 1, "strongSell": 0}
        return [row(this_month, 999), row(prev, 6), row(prev2, 4)]  # this month is not complete at as_of

    def company_profile(self, symbol):
        return {}


def walk(obj, key=None):
    """Yield (key, string) for every string leaf, skipping label subtrees."""
    if key in LABEL_KEYS:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v, key)
    elif isinstance(obj, str):
        yield key, obj


def assert_point_in_time(out: dict, as_of: datetime):
    local_d = as_of.astimezone(cal.ET).date()
    for k, s in walk(out):
        if ISO_DT.match(s):
            assert datetime.fromisoformat(s) < as_of, f"{k}={s} is not before as_of {as_of}"
        elif ISO_D.match(s):
            d = date.fromisoformat(s)
            assert d < local_d or (d == local_d and cal.session(d) and cal.session(d).open > as_of
                                   and k not in {"prior_date", "date"}), f"{k}={s} not before {local_d}"
    text = json.dumps(out)
    assert "FUTURE" not in text and "99.0" not in text and "9000000000000" not in text


@pytest.fixture(scope="module")
def fixture_setups() -> list[Setup]:
    from common.io import read_models
    return read_models(FIXTURES_DIR / "setups.jsonl", Setup)


def _shift(s: Setup, as_of: datetime) -> Setup:
    return s.model_copy(update={"posted_at": as_of, "trade_date": cal.session_for_post(as_of)})


AS_OFS = [
    datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc),    # the fixture post, 08:03 ET premarket
    datetime(2026, 10, 19, 13, 30, tzinfo=timezone.utc),   # exactly 09:30 ET
    datetime(2026, 10, 19, 15, 17, tzinfo=timezone.utc),   # mid-session
    datetime(2026, 10, 16, 19, 59, tzinfo=timezone.utc),   # one minute before the prior session's close
]


def run_all_tools(setup: Setup, root=ROOT) -> dict:
    tools = ctx.ContextTools(setup, FakeFinnhub(setup.posted_at), db_conn=None, bars_root=root,
                             news_source="finnhub")  # FakeFinnhub serves the news; Alpaca path tested below

    async def go():
        return {
            "earnings": await tools.call("get_earnings", {}),
            "analyst": await tools.call("get_analyst_trend", {}),
            "news": await tools.call("get_news", {"lookback_hours": 48}),
            "news_week": await tools.call("get_news", {"lookback_hours": 168}),
            "daily": await tools.call("get_daily_context", {}),
            "spy_like_other_ticker": await tools.call("get_daily_context", {"ticker": "AMZN"}),
        }
    return asyncio.run(go())


@pytest.mark.parametrize("as_of", AS_OFS, ids=lambda a: a.isoformat())
def test_tools_return_only_past_data(fixture_setups, as_of):
    for s in fixture_setups:
        out = run_all_tools(_shift(s, as_of))
        for name, o in out.items():
            assert "error" not in o or "no daily bars" in o["error"], (name, o)
            assert_point_in_time(o, as_of)
        # news: only the item an hour before survives the 48h window
        assert [n["headline"] for n in out["news"]["items"]] == ["PAST: one hour before"]
        # earnings: the upcoming date comes from the calendar (date/hour only) or is estimated; never inferred
        e = out["earnings"]
        assert e["next_date_basis"] in (None, "calendar", "estimated")
        # the 2026-09-30 quarter's window (to 12-14) is still open, so its actual (77) is never shown
        assert e["last_eps_surprise_pct"] != 7600.0
        # analysts: the month in progress (buy=999) is excluded
        assert out["analyst"]["latest"]["buy"] == 6 and out["analyst"]["buy_change"] == 2
        # minute bars used for the gap must have closed before as_of
        t = out["daily"].get("gap_reference_time")
        if t:
            assert datetime.fromisoformat(t) + timedelta(minutes=1) <= as_of


def _poison(dst, as_of: datetime):
    """Copy the fixture bars and overwrite every bar at/after as_of with absurd values."""
    shutil.copytree(ROOT, dst)
    for p in dst.rglob("*.parquet"):
        df = pd.read_parquet(p)
        if "timestamp" not in df:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        if p.parent.name == "daily":  # a daily bar is known only after that session closes
            closes = [cal.session(d).close if cal.session(d) else datetime.combine(d, time(16), cal.ET)
                      for d in (t.tz_convert(cal.ET).date() for t in ts)]
            late = np.array([c >= as_of for c in closes])
        else:
            late = (ts + pd.Timedelta(minutes=1) > as_of).to_numpy()
        for c in ("open", "high", "low", "close", "vwap"):
            if c in df:
                df.loc[late, c] = 99999.0
        if "volume" in df:
            df.loc[late, "volume"] = 10 ** 12
        df.to_parquet(p, index=False)


@pytest.mark.parametrize("as_of", AS_OFS, ids=lambda a: a.isoformat())
def test_poisoned_future_does_not_change_tool_output(fixture_setups, tmp_path, as_of):
    poisoned = tmp_path / "bars"
    _poison(poisoned, as_of)
    for s in fixture_setups:
        s2 = _shift(s, as_of)
        assert run_all_tools(s2, ROOT) == run_all_tools(s2, poisoned)


def test_agent_loop_binds_as_of_and_caps_tool_calls(fixture_setups, monkeypatch):
    """Scripted model: tries to pass a future as_of, calls every tool, then keeps asking for more."""
    s = fixture_setups[0]
    seen_tool_results: list[dict] = []
    turns = {"n": 0}

    def tc(name, args):
        turns["n"] += 1
        return {"id": f"c{turns['n']}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}

    async def fake_chat(messages, tools=None, **_):
        seen_tool_results.extend(json.loads(m["content"]) for m in messages[len(seen_tool_results) + 2:]
                                 if m["role"] == "tool")
        if tools is None:
            return {"role": "assistant", "tool_calls": [],
                    "content": '{"conviction": 0.8, "flags": ["gap_extended", "made_up_flag"], "rationale": "ok"}'}
        future = "2027-01-01T00:00:00Z"
        return {"role": "assistant", "content": "", "tool_calls": [
            tc("get_earnings", {"ticker": s.ticker, "as_of": future}),
            tc("get_analyst_trend", {"ticker": s.ticker, "as_of": future}),
            tc("get_news", {"ticker": s.ticker, "as_of": future, "lookback_hours": 9999}),
            tc("get_daily_context", {"ticker": s.ticker, "as_of": future}),
            tc("find_similar_setups", {"setup_id": "someone-else", "as_of": future}),
        ]}

    monkeypatch.setattr(ctx, "chat", fake_chat)
    tools = ctx.ContextTools(s, FakeFinnhub(s.posted_at), db_conn=None, bars_root=ROOT, news_source="finnhub")
    res = asyncio.run(ctx.assess(s, tools))

    assert len(res.tools_called) == ctx.MAX_TOOL_CALLS
    assert res.flags[0] == "gap_extended" and "made_up_flag" not in res.flags
    assert "insufficient_history" in res.flags  # similarity store unavailable -> mechanical flag
    for out in (o for outs in tools.results.values() for o in outs):
        assert_point_in_time(out, s.posted_at)
    assert tools.results["get_news"][0]["lookback_hours"] == 168  # clamped


class CalendarFinnhub(FakeFinnhub):
    def __init__(self, as_of, days_ahead):
        super().__init__(as_of)
        self.days_ahead = days_ahead

    def earnings_calendar(self, symbol):
        d = self.as_of.astimezone(cal.ET).date()
        return [{"date": (d + timedelta(days=self.days_ahead)).isoformat(), "hour": "bmo", "symbol": symbol}]

    def earnings_surprises(self, symbol):
        return []


@pytest.mark.parametrize("days_ahead,within", [(0, True), (3, True), (7, True), (8, False), (30, False)])
def test_earnings_within_hold_window(days_ahead, within):
    from agents import tools as pt
    as_of = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)  # Monday; hold = 10-19 .. 10-26
    out = pt.get_earnings("INTC", as_of, date(2026, 10, 19), CalendarFinnhub(as_of, days_ahead), ROOT)
    assert out["hold_window"] == ["2026-10-19", "2026-10-26"]
    assert out["next_date_basis"] == "calendar" and out["within_hold"] is within
    assert ctx.earnings_within_hold(out) is within


def test_upcoming_earnings_never_inferred_from_future_volume(tmp_path):
    """Report dates are inferred from volume spikes. A spike after as_of must never become an 'upcoming'
    date (it would leak that the reaction was large). Regression test for a leak fixed in market.pit."""
    from agents import tools as pt
    from market import pit
    as_of = datetime(2026, 10, 16, 19, 59, tzinfo=timezone.utc)  # before the 10-16 daily bar completes
    poisoned = tmp_path / "bars"
    _poison(poisoned, as_of)  # 10-16 daily volume -> 1e12: a huge "reaction" 16 days after the Q3 period end
    fh = FakeFinnhub(as_of)
    fh.earnings_calendar = lambda symbol: []
    pit_out = pit.get_earnings("INTC", as_of, fh, poisoned)
    ours = pt.get_earnings("INTC", as_of, date(2026, 10, 16), fh, poisoned)
    assert pit_out["next_scheduled"] is None
    assert pit_out == pit.get_earnings("INTC", as_of, fh, ROOT)
    assert ours["next_date_basis"] != "inferred_volume_spike" and ours["next_date"] != "2026-10-16"
    assert ours == pt.get_earnings("INTC", as_of, date(2026, 10, 16), fh, ROOT)  # unaffected by poison


# --------------------------------------------------------------------------- pgvector


@pytest.fixture
def scratch_table():
    try:
        conn = embed.connect()
    except Exception as e:
        pytest.skip(f"Postgres unavailable: {e}")
    table = f"test_vectors_{uuid.uuid4().hex[:8]}"
    embed.ensure_table(conn, table, dim=8)
    yield conn, table
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.close()


def test_find_similar_only_sees_resolved_before_as_of(scratch_table):
    conn, table = scratch_table
    rng = np.random.default_rng(0)
    as_of = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)
    base = rng.normal(size=8).astype(np.float32)
    rows = [("query", None, None)]
    rows += [(f"past{i}", 1.0 if i % 2 else -1.0, as_of - timedelta(days=i + 1)) for i in range(4)]
    rows += [("past_unfilled", None, as_of - timedelta(hours=1))]
    rows += [("at_as_of", 50.0, as_of), ("future", 50.0, as_of + timedelta(minutes=1)),
             ("unresolved", 50.0, None)]
    for sid, r, resolved in rows:
        v = base + rng.normal(scale=0.01, size=8).astype(np.float32)  # all near-identical: all "similar"
        conn.execute(f"INSERT INTO {table} VALUES (%s,'X',%s,'t',%s,%s,%s)",
                     (sid, as_of - timedelta(days=30), v, r, resolved))

    out = embed.find_similar("query", as_of, conn, table)
    ids = {e["resolved_at"] for e in out["examples"]}
    assert out["neighbors"] == 5 and out["count"] == 4 and out["unfilled_neighbors"] == 1
    assert all(datetime.fromisoformat(t) < as_of for t in ids)
    assert out["mean_r"] == 0.0 and out["win_rate"] == 0.5
    assert out["insufficient_history"] is True  # 4 < 5
    assert_point_in_time(out, as_of)

    later = embed.find_similar("query", as_of + timedelta(minutes=2), conn, table)
    assert later["count"] == 6 and later["insufficient_history"] is False


def test_prune_missing(scratch_table, fixture_setups):
    conn, table = scratch_table
    v = np.zeros(8, dtype=np.float32); v[0] = 1
    for sid in [fixture_setups[0].setup_id, "dropped_post:XYZ"]:
        conn.execute(f"INSERT INTO {table} (setup_id, ticker, posted_at, text, embedding) VALUES (%s,'X',now(),'t',%s)",
                     (sid, v))
    assert embed.prune_missing(fixture_setups, conn, table) == 1
    assert embed.embedded_ids(conn, table) == {fixture_setups[0].setup_id}


def test_alpaca_news_is_point_in_time_and_logs_provider(fixture_setups, monkeypatch):
    """Default news source is Alpaca (full history). Its window fetch may return items outside
    [as_of - lookback, as_of); the tool must drop them and say which provider answered."""
    from market import pit
    s = fixture_setups[0]
    t0 = s.posted_at

    def fake_alpaca(ticker, start, end, offline=False):
        mk = lambda dt, h: {"datetime": (t0 + dt).isoformat(), "headline": h, "source": "benzinga", "summary": h}
        return [mk(timedelta(hours=-2), "PAST: two hours before"), mk(timedelta(0), "FUTURE: at as_of"),
                mk(timedelta(minutes=5), "FUTURE: after"), mk(timedelta(hours=-60), "PAST: outside window")]

    monkeypatch.setattr(pit, "_alpaca_news", fake_alpaca)
    tools = ctx.ContextTools(s, FakeFinnhub(t0), db_conn=None, bars_root=ROOT)
    assert tools.news_source == "alpaca"
    out = asyncio.run(tools.call("get_news", {}))
    assert out["provider"] == "alpaca"
    assert [n["headline"] for n in out["items"]] == ["PAST: two hours before"]
    assert_point_in_time(out, t0)


def test_news_sentiment_sees_only_past_headlines(fixture_setups, monkeypatch):
    from agents import news_sentiment as ns
    from market import pit
    s = fixture_setups[0]
    t0 = s.posted_at

    def fake_alpaca(ticker, start, end, offline=False):
        mk = lambda dt, h: {"datetime": (t0 + dt).isoformat(), "headline": h, "source": "x", "summary": h}
        return [mk(timedelta(hours=-1), "PAST headline"), mk(timedelta(0), "FUTURE at as_of"),
                mk(timedelta(minutes=1), "FUTURE after")]

    seen = {}

    async def fake_chat(messages, model=None, **_):
        seen["prompt"] = messages[-1]["content"]
        return {"content": '{"news_sentiment": 0.5, "catalyst_confirmed": true, "news_contradicts_trade": false}',
                "tool_calls": [], "model": model}

    monkeypatch.setattr(pit, "_alpaca_news", fake_alpaca)
    monkeypatch.setattr(ns, "chat", fake_chat)
    out = asyncio.run(ns.rate(s, FakeFinnhub(t0), "m"))
    assert "PAST headline" in seen["prompt"] and "FUTURE" not in seen["prompt"]
    assert out["news_count"] == 1 and out["news_sentiment_signed"] == (0.5 if s.bias == "long" else -0.5)


def test_fundamentals_use_only_filings_accepted_before_as_of():
    from agents import fundamentals as fd

    def filing(year, q, accepted, rev, eps):
        return {"form": "10-Q", "year": year, "quarter": q, "acceptedDate": accepted,
                "report": {"ic": [{"concept": "us-gaap_Revenues", "value": rev},
                                  {"concept": "us-gaap_GrossProfit", "value": rev / 2},
                                  {"concept": "us-gaap_EarningsPerShareDiluted", "value": eps}]}}

    class FakeFH:
        def get(self, endpoint, **_):
            return {"data": [filing(2025, 2, "2025-07-24 16:05:00", 100.0, 1.0),
                             filing(2026, 2, "2026-07-24 16:05:00", 120.0, 1.5),
                             filing(2026, 3, "2026-10-19 08:30:00", 999.0, 99.0)]}  # accepted after as_of

    as_of = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)  # 08:03 ET
    out = fd.fundamentals_at("X", as_of, FakeFH())
    assert out["filing_accepted"].startswith("2026-07-24") and out["rev_yoy"] == 0.2 and out["eps_yoy"] == 0.5
    assert out["gross_margin"] == 0.5 and datetime.fromisoformat(out["filing_accepted"]) < as_of


def test_fundamentals_quarterly_fields_point_in_time(monkeypatch):
    from agents import fundamentals as fd

    def filing(form, year, q, accepted, rev, op):
        return {"form": form, "year": year, "quarter": q, "acceptedDate": accepted,
                "report": {"ic": [{"concept": "us-gaap_Revenues", "value": rev},
                                  {"concept": "us-gaap_OperatingIncomeLoss", "value": op},
                                  {"concept": "us-gaap_WeightedAverageNumberOfDilutedSharesOutstanding", "value": 1e9}]}}

    class FakeFH:
        def get(self, endpoint, freq=None, **_):
            if freq == "annual":
                return {"data": [filing("10-K", 2025, 0, "2026-02-01 16:00:00", 400.0, 40.0)]}
            return {"data": [filing("10-Q", 2025, 3, "2025-11-01 16:00:00", 280.0, 28.0),   # YTD 9M
                             filing("10-Q", 2026, 1, "2026-05-01 16:00:00", 150.0, 30.0),   # Q1
                             filing("10-Q", 2026, 2, "2026-08-01 16:00:00", 330.0, 66.0),   # YTD 6M -> Q2 = 180
                             filing("10-Q", 2026, 3, "2026-10-19 08:30:00", 999.0, 9.0)]}   # after as_of

    monkeypatch.setattr(fd, "_last_close", lambda t, as_of: 20.0)
    as_of = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)
    out = fd.fundamentals_at("X", as_of, FakeFH())
    assert out["filing_accepted"].startswith("2026-08-01")
    assert out["rev_qoq"] == 0.2 and out["op_margin"] == 0.2  # Q2 180 vs Q1 150; 66/330
    # Q1 2026 (150) vs Q4 2025 = FY 400 - 9M 280 = 120
    out_q1 = fd.fundamentals_at("X", datetime(2026, 7, 1, tzinfo=timezone.utc), FakeFH())
    assert out_q1["rev_qoq"] == 0.25
    assert abs(out["log_market_cap"] - math.log(2e10)) < 1e-3
