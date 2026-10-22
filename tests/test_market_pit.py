"""NO LOOKAHEAD: point-in-time helpers never return data stamped at or after as_of (SPEC section 7)."""
from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from common.config import FIXTURES_DIR
from market import calendar as cal
from market import pit
from market.bars import daily_path, load_minute, minute_path
from market.finnhub import FinnhubClient

ROOT = FIXTURES_DIR / "bars"
TICKERS = ["INTC", "DRAM", "AMZN", "SPCX", "SNAP"]
ET = cal.ET


def et(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=ET)


AS_OFS = [
    et(2026, 10, 19, 8, 3),    # the fixture post: premarket
    et(2026, 10, 19, 9, 30),   # exactly at the open
    et(2026, 10, 19, 11, 17),  # mid-session
    et(2026, 10, 19, 16, 0),   # exactly at the close
    et(2026, 10, 18, 12, 0),   # Sunday
    et(2026, 10, 16, 15, 59),  # one minute before the prior session's close
]


@pytest.mark.parametrize("as_of", AS_OFS, ids=lambda a: a.isoformat())
@pytest.mark.parametrize("ticker", TICKERS)
def test_returned_timestamps_precede_as_of(ticker, as_of):
    utc = as_of.astimezone(timezone.utc)

    daily = pit.completed_daily(ticker, as_of, ROOT)
    assert all(cal.session(d).close <= utc for d in daily["date"])

    for d in (date(2026, 10, 16), date(2026, 10, 19)):
        mb = pit.minute_before(ticker, d, as_of, ROOT)
        assert (mb["timestamp"] + timedelta(minutes=1) <= utc).all()

    lv = pit.get_prior_levels(ticker, as_of, ROOT)
    assert cal.session(date.fromisoformat(lv["prior_date"])).close <= utc
    for r in lv["recent_sessions"]:
        assert cal.session(date.fromisoformat(r["date"])).close <= utc

    ctx = pit.get_daily_context(ticker, as_of, ROOT)
    assert cal.session(date.fromisoformat(ctx["prior_date"])).close <= utc
    if ctx["gap_reference_time"]:
        assert datetime.fromisoformat(ctx["gap_reference_time"]) + timedelta(minutes=1) <= utc


def _poison(src, dst, ticker, as_of):
    """Copy the bars and overwrite everything at/after as_of with absurd prices and volume."""
    shutil.copytree(src, dst)
    utc = as_of.astimezone(timezone.utc)
    for p in (dst / ticker).glob("*.parquet"):
        df = pd.read_parquet(p)
        late = df["timestamp"] + pd.Timedelta(minutes=1) > utc
        df.loc[late, ["open", "high", "low", "close"]] = 9999.0
        df.loc[late, "volume"] = 10**9
        df.to_parquet(p, index=False)
    p = daily_path(ticker, dst)
    df = pd.read_parquet(p)
    dates = df["timestamp"].dt.tz_convert(ET).dt.date
    late = [(s := cal.session(d)) is not None and s.close > utc for d in dates]
    df.loc[late, ["open", "high", "low", "close"]] = 9999.0
    # also append a future daily bar for the trade date itself
    extra = df.iloc[[-1]].copy()
    extra["timestamp"] = pd.Timestamp("2026-10-19", tz=ET).tz_convert("UTC")
    extra[["open", "high", "low", "close"]] = 9999.0
    pd.concat([df, extra]).to_parquet(p, index=False)


@pytest.mark.parametrize("as_of", AS_OFS[:3], ids=lambda a: a.isoformat())
def test_future_data_cannot_change_outputs(tmp_path, as_of):
    poisoned = tmp_path / "bars"
    _poison(ROOT, poisoned, "INTC", as_of)
    assert pit.get_prior_levels("INTC", as_of, ROOT) == pit.get_prior_levels("INTC", as_of, poisoned)
    assert pit.get_daily_context("INTC", as_of, ROOT) == pit.get_daily_context("INTC", as_of, poisoned)


def test_prior_levels_on_fixture_post():
    lv = pit.get_prior_levels("INTC", datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc), ROOT)
    assert lv["prior_date"] == "2026-10-16" and lv["prior_close"] == 93.40
    assert lv["recent_sessions"][-1]["weekday"] == "Friday"
    assert lv["atr"] > 0


def test_daily_context_premarket_gap_uses_only_bars_before_as_of():
    as_of = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)
    ctx = pit.get_daily_context("INTC", as_of, ROOT)
    assert ctx["gap_reference"] == "last_premarket"
    assert ctx["gap_reference_time"] == "2026-10-19T12:02:00+00:00"
    assert ctx["premarket_volume"] == load_minute("INTC", date(2026, 10, 19), ROOT, "pre").head(3)["volume"].sum()
    mid = pit.get_daily_context("INTC", et(2026, 10, 19, 11, 0), ROOT)
    assert mid["gap_reference"] == "session_open"


def test_naive_as_of_rejected():
    with pytest.raises(ValueError):
        pit.get_prior_levels("INTC", datetime(2026, 10, 19, 8, 0), ROOT)


# ------------------------------------------------------------------ Finnhub-backed helpers


class FakeFinnhub(FinnhubClient):
    def __init__(self, tmp_path, news=(), earnings=(), recs=()):
        super().__init__(cache_dir=tmp_path, offline=True)
        self._news, self._earn, self._recs = list(news), list(earnings), list(recs)

    def company_news(self, symbol, frm, to):
        return self._news

    def earnings_calendar(self, symbol):
        return self._earn

    def recommendation_trends(self, symbol):
        return self._recs


AS_OF = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)


def test_news_strictly_before_as_of_and_inside_lookback(tmp_path):
    ts = lambda dt: int(dt.timestamp())  # noqa: E731
    news = [
        {"datetime": ts(AS_OF - timedelta(hours=1)), "headline": "ok-1h"},
        {"datetime": ts(AS_OF - timedelta(hours=47)), "headline": "ok-47h"},
        {"datetime": ts(AS_OF - timedelta(hours=49)), "headline": "too old"},
        {"datetime": ts(AS_OF), "headline": "at as_of"},
        {"datetime": ts(AS_OF + timedelta(minutes=5)), "headline": "future"},
    ]
    out = pit.get_news("INTC", AS_OF, 48, client=FakeFinnhub(tmp_path, news=news))
    assert [n["headline"] for n in out] == ["ok-1h", "ok-47h"]
    assert all(datetime.fromisoformat(n["datetime"]) < AS_OF for n in out)


def test_earnings_hides_future_actuals(tmp_path):
    ev = [
        {"date": "2026-07-23", "hour": "amc", "epsActual": 0.5, "epsEstimate": 0.4},
        {"date": "2026-10-19", "hour": "amc", "epsActual": 9.9, "epsEstimate": 0.6},  # same day, later
        {"date": "2026-10-29", "hour": "amc", "epsActual": 9.9, "epsEstimate": 0.6},
    ]
    out = pit.get_earnings("INTC", AS_OF, client=FakeFinnhub(tmp_path, earnings=ev), root=ROOT)
    assert out["last_reported"]["date"] == "2026-07-23" and out["last_reported"]["eps_actual"] == 0.5
    assert out["next_scheduled"] == {"date": "2026-10-19", "hour": "amc", "source": "calendar"}
    assert out["days_to_next"] == 0
    assert "9.9" not in str(out)


def test_analyst_trend_excludes_current_month(tmp_path):
    recs = [{"period": p, "strongBuy": 1, "buy": b, "hold": 5, "sell": 1, "strongSell": 0}
            for p, b in (("2026-10-01", 99), ("2026-09-01", 6), ("2026-08-01", 3))]
    out = pit.get_analyst_trend("INTC", AS_OF, client=FakeFinnhub(tmp_path, recs=recs))
    assert [r["period"] for r in out["periods"]] == ["2026-09-01", "2026-08-01"]
    assert out["change"] > 0


def test_finnhub_cache_roundtrip_and_offline(tmp_path, monkeypatch):
    c = FinnhubClient(cache_dir=tmp_path, api_key="x")
    calls = []
    monkeypatch.setattr(c, "_fetch", lambda ep, params: calls.append(ep) or [{"period": "2026-09-01"}])
    assert c.recommendation_trends("INTC") == [{"period": "2026-09-01"}]
    assert c.recommendation_trends("INTC") == [{"period": "2026-09-01"}]
    assert calls == ["stock/recommendation"]
    assert "token" not in str(list(tmp_path.rglob("*.json"))[0].read_text())
    off = FinnhubClient(cache_dir=tmp_path / "empty", offline=True)
    assert off.recommendation_trends("INTC") == []


def test_inferred_earnings_from_volume_spike(tmp_path):
    root = tmp_path / "bars"
    shutil.copytree(ROOT, root)
    p = daily_path("INTC", root)
    df = pd.read_parquet(p)
    spike = df.index[-2]
    df.loc[spike, "volume"] = df["volume"].median() * 6
    df.to_parquet(p, index=False)
    spike_d = df.loc[spike, "timestamp"].tz_convert(ET).date()

    class Q(FakeFinnhub):
        def earnings_surprises(self, symbol):
            return [{"period": (spike_d - timedelta(days=30)).isoformat(), "actual": 1.0, "estimate": 0.9}]

    after = datetime.combine(spike_d + timedelta(days=60), datetime.min.time(), ET).replace(hour=8)
    ev = pit.earnings_events("INTC", after, Q(tmp_path), root)
    assert [(e["date"], e["source"], e["eps_actual"]) for e in ev] == [(spike_d, "inferred_volume_spike", 1.0)]

    # Before the spike's session closed, it must be invisible: no future-inferred "next" date.
    before = datetime.combine(spike_d, datetime.min.time(), ET).replace(hour=8)
    out = pit.get_earnings("INTC", before, client=Q(tmp_path), root=root)
    assert out["next_scheduled"] is None and out["last_reported"] is None
    assert pit.earnings_dates("INTC", before, Q(tmp_path), root) == []

    # The day after, inside the still-open window: date known, EPS withheld.
    next_d = datetime.combine(spike_d + timedelta(days=1), datetime.min.time(), ET).replace(hour=8)
    ev = pit.earnings_events("INTC", next_d, Q(tmp_path), root)
    assert ev and ev[0]["date"] == spike_d and ev[0]["eps_actual"] is None


def test_news_offline_falls_back_to_alpaca_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pit, "ALPACA_NEWS_DIR", tmp_path / "alpaca")
    start = AS_OF - timedelta(hours=48)
    p = tmp_path / "alpaca" / f"INTC_{start:%Y%m%dT%H%M}_{AS_OF:%Y%m%dT%H%M}.json"
    p.parent.mkdir()
    p.write_text(json.dumps([
        {"datetime": (AS_OF - timedelta(hours=2)).isoformat(), "headline": "old", "source": "b", "summary": ""},
        {"datetime": AS_OF.isoformat(), "headline": "at as_of", "source": "b", "summary": ""},
    ]))
    fh = FakeFinnhub(tmp_path)  # offline, no Finnhub news
    out = pit.get_news("INTC", AS_OF, 48, client=fh)
    assert [(n["headline"], n["provider"]) for n in out] == [("old", "alpaca")]
    assert pit.get_news("INTC", AS_OF, 48, client=fh, source="finnhub") == []
    empty = FakeFinnhub(tmp_path / "x")
    monkeypatch.setattr(pit, "ALPACA_NEWS_DIR", tmp_path / "none")
    assert pit.get_news("INTC", AS_OF, 48, client=empty) == []  # offline: no network
