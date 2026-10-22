"""Point-in-time tool implementations for the context agent (SPEC section 9).

Each takes `as_of` (tz-aware) and returns a JSON-serialisable dict built only from data stamped strictly
before it. They wrap market.pit primitives and add the fields section 9 asks for.

Earnings: report dates come from market.pit.earnings_events(as_of), which infers past dates from volume
spikes in sessions that closed before as_of and withholds EPS while a quarter's window is still open.
Upcoming dates come only from Finnhub's calendar (free tier: upcoming dates relative to today, so mostly
absent in a backtest); otherwise the next date is estimated as the last known report + 91 days
(`next_date_basis="estimated"`).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from common.config import BARS_DIR
from market import calendar as cal
from market import pit
from market.finnhub import FinnhubClient

MAX_HOLD_SESSIONS = 5
QUARTER_DAYS = 91
ESTIMATE_SLACK_DAYS = 7  # an estimated date this close to the hold window counts as "within"


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def hold_window(trade_date: date, n: int = MAX_HOLD_SESSIONS) -> list[date]:
    """trade_date plus the next n sessions: every session a filled trade can still be open."""
    return [s.date for s in cal.next_sessions(trade_date, n + 1, include=True)]


def earnings_events_pit(ticker: str, as_of: datetime, client: FinnhubClient | None = None,
                        root: Path = BARS_DIR) -> list[dict]:
    """Earnings events knowable at as_of (market.pit.earnings_events, point-in-time since 2026-10-21)."""
    return pit.earnings_events(ticker, as_of, client, root)


def get_earnings(ticker: str, as_of: datetime, trade_date: date, client: FinnhubClient | None = None,
                 root: Path = BARS_DIR) -> dict:
    """Next earnings date, whether it falls within the 5-session hold, and the last EPS surprise %."""
    local_d = as_of.astimezone(cal.ET).date()
    events = earnings_events_pit(ticker, as_of, client, root)
    past = [e for e in events if e["date"] < local_d]
    upcoming = [e for e in events if e["date"] >= local_d]
    window = hold_window(trade_date)

    out: dict = {"ticker": ticker, "as_of": as_of.isoformat(), "hold_window": [window[0].isoformat(),
                 window[-1].isoformat()], "next_date": None, "next_hour": None, "next_date_basis": None,
                 "within_hold": False, "last_report_date": None, "last_eps_surprise_pct": None,
                 "data_available": bool(past or upcoming)}  # not bool(events): those include inferred future dates
    if past:
        out["last_report_date"] = past[-1]["date"].isoformat()
        known = [e for e in past if e["eps_actual"] is not None and e["eps_estimate"] not in (None, 0)]
        if known:
            a, e = known[-1]["eps_actual"], known[-1]["eps_estimate"]
            out["last_eps_surprise_pct"] = _r((a - e) / abs(e) * 100, 2)
            out["last_eps_surprise_date"] = known[-1]["date"].isoformat()
    if upcoming:
        nxt = upcoming[0]
        out.update(next_date=nxt["date"].isoformat(), next_hour=nxt["hour"], next_date_basis="calendar",
                   within_hold=nxt["date"] in window)
    elif past:
        est = past[-1]["date"] + timedelta(days=QUARTER_DAYS)
        while est < local_d:  # missed quarters: roll forward
            est += timedelta(days=QUARTER_DAYS)
        lo, hi = window[0] - timedelta(days=ESTIMATE_SLACK_DAYS), window[-1] + timedelta(days=ESTIMATE_SLACK_DAYS)
        out.update(next_date=est.isoformat(), next_date_basis="estimated", within_hold=lo <= est <= hi)
    return out


def get_analyst_trend(ticker: str, as_of: datetime, client: FinnhubClient | None = None) -> dict:
    """Latest completed month's buy/hold/sell counts and the change in net-bullish share vs the month before."""
    t = pit.get_analyst_trend(ticker, as_of, client, months=2)
    periods = t.get("periods") or []
    latest = periods[0] if periods else None
    prior = periods[1] if len(periods) > 1 else None

    def counts(p):
        if not p:
            return None
        return {"period": p["period"], "buy": p["strongBuy"] + p["buy"], "hold": p["hold"],
                "sell": p["sell"] + p["strongSell"]}

    out = {"ticker": ticker, "as_of": as_of.isoformat(), "latest": counts(latest),
           "net_bullish": t.get("net_bullish"), "net_bullish_change": t.get("change")}
    if latest and prior:
        out["buy_change"] = counts(latest)["buy"] - counts(prior)["buy"]
        out["sell_change"] = counts(latest)["sell"] - counts(prior)["sell"]
    return out


def _returns(ticker: str, as_of: datetime, root: Path) -> dict:
    d = pit.completed_daily(ticker, as_of, root)
    c = d["close"] if len(d) else None
    return {
        "ret_1d": _r(c.iloc[-1] / c.iloc[-2] - 1) if c is not None and len(c) >= 2 else None,
        "ret_5d": _r(c.iloc[-1] / c.iloc[-6] - 1) if c is not None and len(c) >= 6 else None,
        "daily": d,
    }


def get_daily_context(ticker: str, as_of: datetime, root: Path = BARS_DIR) -> dict:
    """Gap % (if known), 5-day return, ATR %, prior-day relative volume, SPY 1d/5d."""
    base = pit.get_daily_context(ticker, as_of, root)
    if "error" in base:
        return base
    r = _returns(ticker, as_of, root)
    vol = r.pop("daily")["volume"].astype(float)
    rel = vol.iloc[-1] / vol.iloc[-21:-1].mean() if len(vol) >= 6 and vol.iloc[-21:-1].mean() > 0 else None
    spy = _returns("SPY", as_of, root)
    return {
        "ticker": ticker,
        "as_of": as_of.isoformat(),
        "prior_date": base.get("prior_date"),
        "prior_close": base.get("prior_close"),
        "gap_pct": base.get("gap_pct"),
        "gap_reference": base.get("gap_reference"),
        "gap_reference_time": base.get("gap_reference_time"),
        "ret_5d": r["ret_5d"],
        "atr_pct": base.get("atr_pct"),
        "prior_day_rel_volume": _r(rel, 3),
        "premarket_rel_volume": base.get("premarket_rel_volume"),
        "spy_ret_1d": spy["ret_1d"],
        "spy_ret_5d": spy["ret_5d"],
        "history_days": base.get("history_days"),
    }
