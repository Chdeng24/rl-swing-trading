"""Point-in-time market helpers. Every function takes `as_of` (tz-aware) and NEVER returns data stamped
at or after it.

Conventions:
- A minute bar stamped t covers [t, t+1min), so it is usable only when t + 1min <= as_of.
- A daily bar for session d is usable only when that session's close <= as_of.
- Earnings: calendar dates on/after as_of's date come date/hour only (a public schedule). Finnhub's free
  calendar has no history, so past report dates are inferred from volume spikes in bars that closed
  before as_of (see `earnings_events`). Consequence: for historical as_of, upcoming earnings are mostly
  unknown, so "earnings within hold" is under-detected. Documented limitation.
- Analyst trends use only monthly periods that ended before as_of.
- Prices are returned in the basis traded on as_of's ET date (what a trader's chart showed that day, and
  what the tweets quote): split-adjusted bars * `split_factor`. Ratios (ATR %, gap %, trend) are
  basis-free. The simulator works on split-adjusted bars; sim.orders converts.

All outputs are JSON-serialisable dicts so the agents can hand them straight to the LLM as tool results.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from common.config import BARS_DIR, DATA_DIR
from market import calendar as cal
from market.bars import load_daily, load_minute, split_factor
from market.finnhub import FinnhubClient

log = logging.getLogger(__name__)

ONE_MIN = timedelta(minutes=1)
ATR_N = 14
TREND_N = 20
ALPACA_NEWS_DIR = DATA_DIR / "alpaca_news"

_default_client: FinnhubClient | None = None


def _client(client: FinnhubClient | None) -> FinnhubClient:
    global _default_client
    if client is not None:
        return client
    if _default_client is None:
        _default_client = FinnhubClient()
    return _default_client


def _check(as_of: datetime) -> datetime:
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    return as_of.astimezone(timezone.utc)


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def completed_daily(ticker: str, as_of: datetime, root: Path = BARS_DIR) -> pd.DataFrame:
    """Daily bars whose session closed at or before as_of."""
    as_of = _check(as_of)
    df = load_daily(ticker, root)
    if df.empty:
        return df
    ok = [(s := cal.session(d)) is not None and s.close <= as_of for d in df["date"]]
    return df[ok].reset_index(drop=True)


def minute_before(ticker: str, d: date, as_of: datetime, root: Path = BARS_DIR, part: str = "all") -> pd.DataFrame:
    """Minute bars of ET date d that were complete before as_of."""
    as_of = _check(as_of)
    df = load_minute(ticker, d, root, part=part)
    return df[df["timestamp"] + ONE_MIN <= as_of].reset_index(drop=True)


def _atr(daily: pd.DataFrame, n: int = ATR_N) -> float | None:
    if len(daily) < 2:
        return None
    prev_close = daily["close"].shift(1)
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - prev_close).abs(),
                    (daily["low"] - prev_close).abs()], axis=1).max(axis=1).iloc[1:]
    return float(tr.tail(n).mean())


# --------------------------------------------------------------------------- prices


def get_prior_levels(ticker: str, as_of: datetime, root: Path = BARS_DIR) -> dict:
    """Prior completed session's OHLC, ATR(14), and the last 5 sessions labelled by weekday so phrases
    like "Friday's low" or "yesterday's high" can be resolved."""
    daily = completed_daily(ticker, as_of, root)
    if daily.empty:
        return {"ticker": ticker, "as_of": as_of.isoformat(), "error": "no daily bars before as_of"}
    last = daily.iloc[-1]
    atr = _atr(daily)
    f = split_factor(ticker, as_of.astimezone(cal.ET).date(), root)
    recent = [
        {"date": r.date.isoformat(), "weekday": r.date.strftime("%A"), "open": _r(r.open * f, 2),
         "high": _r(r.high * f, 2), "low": _r(r.low * f, 2), "close": _r(r.close * f, 2)}
        for r in daily.tail(5).itertuples()
    ]
    last20 = daily.tail(TREND_N)
    return {
        "ticker": ticker,
        "as_of": as_of.isoformat(),
        "prior_date": last.date.isoformat(),
        "prior_open": _r(last.open * f, 2),
        "prior_high": _r(last.high * f, 2),
        "prior_low": _r(last.low * f, 2),
        "prior_close": _r(last.close * f, 2),
        "atr": _r(atr * f) if atr else None,
        "atr_pct": _r(atr / last.close) if atr else None,
        "high_20d": _r(last20["high"].max() * f, 2),
        "low_20d": _r(last20["low"].min() * f, 2),
        "recent_sessions": recent,
        "split_factor": f,
    }


def get_daily_context(ticker: str, as_of: datetime, root: Path = BARS_DIR) -> dict:
    """Gap %, 5-day return, 20-day trend, ATR %, prior-day relative volume (vs the 20 sessions before it),
    premarket relative volume, SPY 1d/5d returns, all as known at as_of.

    gap_pct uses the session open if the session has opened, else the last premarket print.
    premarket_rel_volume = premarket volume up to as_of / prior session's premarket volume over the
    same clock window (None if either is missing).
    """
    as_of = _check(as_of)
    daily = completed_daily(ticker, as_of, root)
    out: dict = {"ticker": ticker, "as_of": as_of.isoformat()}
    if daily.empty:
        return {**out, "error": "no daily bars before as_of"}
    prior_close = float(daily["close"].iloc[-1])
    atr = _atr(daily)
    closes = daily["close"]
    f = split_factor(ticker, as_of.astimezone(cal.ET).date(), root)
    out.update(
        prior_date=daily["date"].iloc[-1].isoformat(),
        prior_close=_r(prior_close * f, 2),
        split_factor=f,
        atr_pct=_r(atr / prior_close) if atr else None,
        trend_20d_pct=_r(closes.iloc[-1] / closes.iloc[-TREND_N - 1] - 1) if len(closes) > TREND_N else None,
        close_vs_sma20_pct=_r(closes.iloc[-1] / closes.tail(TREND_N).mean() - 1) if len(closes) >= TREND_N else None,
        ret_5d_pct=_r(closes.iloc[-1] / closes.iloc[-6] - 1) if len(closes) > 5 else None,
        prior_day_rel_volume=_r(daily["volume"].iloc[-1] / daily["volume"].iloc[-TREND_N - 1:-1].mean(), 3)
        if len(daily) > 5 and daily["volume"].iloc[-TREND_N - 1:-1].mean() > 0 else None,
        history_days=int(len(daily)),
    )
    spy = completed_daily("SPY", as_of, root)["close"]
    out["spy_ret_1d_pct"] = _r(spy.iloc[-1] / spy.iloc[-2] - 1) if len(spy) > 1 else None
    out["spy_ret_5d_pct"] = _r(spy.iloc[-1] / spy.iloc[-6] - 1) if len(spy) > 5 else None

    # The session as_of belongs to (today if before its close, else the next one).
    local_d = as_of.astimezone(cal.ET).date()
    s = cal.session(local_d)
    d = local_d if s and as_of < s.close else cal.next_sessions(local_d, 1)[0].date
    today = minute_before(ticker, d, as_of, root, part="all")
    sess = cal.session(d)
    reg = today[today["timestamp"] >= sess.open]
    pre = today[today["timestamp"] < sess.open]
    if len(reg):
        ref_px, ref_kind, ref_t = float(reg["open"].iloc[0]), "session_open", reg["timestamp"].iloc[0]
    elif len(pre):
        ref_px, ref_kind, ref_t = float(pre["close"].iloc[-1]), "last_premarket", pre["timestamp"].iloc[-1]
    else:
        ref_px, ref_kind, ref_t = None, None, None
    out.update(
        session_date=d.isoformat(),
        gap_pct=_r(ref_px / prior_close - 1) if ref_px else None,
        gap_reference=ref_kind,
        gap_reference_time=ref_t.isoformat() if ref_t is not None else None,
    )

    rel = None
    if len(pre):
        prior_d = daily["date"].iloc[-1]
        prior_pre = load_minute(ticker, prior_d, root, part="pre")
        offset = min(as_of, sess.open) - sess.premarket_open  # same clock window on the prior day
        ps = cal.session(prior_d)
        prior_pre = prior_pre[prior_pre["timestamp"] + ONE_MIN <= ps.premarket_open + offset]
        if prior_pre["volume"].sum() > 0:
            rel = float(pre["volume"].sum() / prior_pre["volume"].sum())
    out["premarket_volume"] = int(pre["volume"].sum()) if len(pre) else 0
    out["premarket_rel_volume"] = _r(rel, 3)
    return out


def spy_prior_day_return(as_of: datetime, root: Path = BARS_DIR) -> float | None:
    daily = completed_daily("SPY", as_of, root)
    if len(daily) < 2:
        return None
    return _r(daily["close"].iloc[-1] / daily["close"].iloc[-2] - 1, 5)


# --------------------------------------------------------------------------- fundamentals / news


SPIKE_WINDOW = (10, 75)  # days after the fiscal period end in which the report reaction is searched
SPIKE_MIN = 1.8  # daily volume / prior 20-session median


def earnings_events(ticker: str, as_of: datetime, client: FinnhubClient | None = None,
                    root: Path = BARS_DIR) -> list[dict]:
    """Earnings events knowable at as_of, oldest first: {date, hour, eps_actual, eps_estimate,
    surprise_pct, source}.

    - Calendar entries (Finnhub free tier lists upcoming dates only) at any date: a public schedule.
      Actuals only for dates before as_of's ET date.
    - Past report dates are inferred from volume spikes in daily bars that CLOSED BEFORE as_of: for each
      quarter in stock/earnings, the session with the largest volume / prior-20-session-median ratio
      (>= 1.8) 10-75 days after the period end (source="inferred_volume_spike", hour unknown). While that
      window is still open at as_of, the date is kept but the EPS withheld (a bigger spike may follow).
    Calendar dates win when both exist within 4 days. Same logic as agents/tools.earnings_events_pit.
    """
    as_of = _check(as_of)
    local_d = as_of.astimezone(cal.ET).date()
    c = _client(client)
    out = []
    for e in c.earnings_calendar(ticker):
        try:
            d = date.fromisoformat(e["date"])
        except (KeyError, TypeError, ValueError):
            continue
        past = d < local_d
        a, est = (e.get("epsActual"), e.get("epsEstimate")) if past else (None, None)
        out.append({"date": d, "hour": e.get("hour") or None, "eps_actual": a, "eps_estimate": est,
                    "surprise_pct": (a - est) / abs(est) * 100 if a is not None and est else None,
                    "source": "calendar"})
    daily = completed_daily(ticker, as_of, root)
    if len(daily) > 25:
        vol = daily["volume"].astype(float)
        ratio = vol / vol.shift(1).rolling(20, min_periods=10).median()
        for q in c.earnings_surprises(ticker):
            try:
                p = date.fromisoformat(q["period"])
            except (KeyError, TypeError, ValueError):
                continue
            lo, hi = p + timedelta(days=SPIKE_WINDOW[0]), p + timedelta(days=SPIKE_WINDOW[1])
            r = ratio[(daily["date"] >= lo) & (daily["date"] <= hi)].dropna()
            if r.empty or r.max() < SPIKE_MIN:
                continue
            d = daily.loc[r.idxmax(), "date"]
            if any(abs((x["date"] - d).days) <= 4 for x in out):
                continue
            settled = hi < local_d
            out.append({"date": d, "hour": None,
                        "eps_actual": q.get("actual") if settled else None,
                        "eps_estimate": q.get("estimate") if settled else None,
                        "surprise_pct": q.get("surprisePercent") if settled else None,
                        "source": "inferred_volume_spike"})
    return sorted(out, key=lambda x: x["date"])


def get_earnings(ticker: str, as_of: datetime, client: FinnhubClient | None = None, root: Path = BARS_DIR) -> dict:
    """Most recent earnings before as_of's ET date (with actuals and surprise %) and the next scheduled one
    (date/hour only, never estimates or actuals). `days_to_next` counts trading sessions from as_of's ET
    date; `within_5_sessions` is True when the next event falls in the hold window (the session as_of
    applies to plus the next 5)."""
    as_of = _check(as_of)
    local_d = as_of.astimezone(cal.ET).date()
    events = earnings_events(ticker, as_of, client, root)
    past = [e for e in events if e["date"] < local_d]
    future = [e for e in events if e["date"] >= local_d]
    out: dict = {"ticker": ticker, "as_of": as_of.isoformat(), "last_reported": None, "next_scheduled": None,
                 "days_to_next": None, "within_5_sessions": False, "last_surprise_pct": None,
                 "data_available": bool(events)}
    if past:
        e = past[-1]
        out["last_reported"] = {"date": e["date"].isoformat(), "hour": e["hour"], "eps_actual": e["eps_actual"],
                                "eps_estimate": e["eps_estimate"], "source": e["source"]}
        known = [x for x in past if x.get("surprise_pct") is not None]
        out["last_surprise_pct"] = _r(known[-1]["surprise_pct"], 2) if known else None
    if future:
        e = future[0]
        out["next_scheduled"] = {"date": e["date"].isoformat(), "hour": e["hour"], "source": e["source"]}
        out["days_to_next"] = len(cal.sessions_between(local_d, e["date"])) - (1 if cal.is_trading_day(local_d) else 0)
        trade_d = cal.session_for_post(as_of)
        out["within_5_sessions"] = e["date"] <= cal.next_sessions(trade_d, 5)[-1].date
    return out


def earnings_dates(ticker: str, as_of: datetime, client: FinnhubClient | None = None,
                   root: Path = BARS_DIR) -> list[date]:
    """Earnings dates knowable at as_of (see earnings_events), for hold-window features."""
    return [e["date"] for e in earnings_events(ticker, as_of, client, root)]


_ALPACA_NEWS_LIMITER = None


def _alpaca_news(ticker: str, start: datetime, end: datetime, offline: bool = False) -> list[dict]:
    """Alpaca historical news (Benzinga, back to 2015), cached per (ticker, window). Offline: cache only.
    Capped at 50 headlines per window. Returns [] if unavailable."""
    global _ALPACA_NEWS_LIMITER
    path = ALPACA_NEWS_DIR / f"{ticker}_{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}.json"
    if path.exists():
        return json.loads(path.read_text())
    if offline:
        return []
    try:
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest

        from common.config import settings
        from market.ratelimit import RateLimiter

        if not settings.alpaca_api_key:
            return []
        if _ALPACA_NEWS_LIMITER is None:
            _ALPACA_NEWS_LIMITER = RateLimiter(190, 60.0)
        _ALPACA_NEWS_LIMITER.acquire()
        nc = NewsClient(settings.alpaca_api_key, settings.alpaca_secret_key)
        res = nc.get_news(NewsRequest(symbols=ticker, start=start, end=end, limit=50))
        items = res.data.get("news", []) if hasattr(res, "data") else []
        rows = [{"datetime": n.created_at.astimezone(timezone.utc).isoformat(), "headline": n.headline,
                 "source": n.source, "summary": (n.summary or "")[:300]} for n in items]
    except Exception as e:  # network / plan issues: news is optional
        log.warning("alpaca news unavailable for %s: %s", ticker, e)
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def get_news(ticker: str, as_of: datetime, lookback_hours: int = 48, client: FinnhubClient | None = None,
             max_items: int = 15, source: str = "auto", alpaca_fallback: bool | None = None) -> list[dict]:
    """Headlines published in [as_of - lookback_hours, as_of), newest first. Each row has `provider`.

    source: "finnhub" (free tier: only ~the last year), "alpaca" (full history, max 50 per window), or
    "auto" (Finnhub, falling back to Alpaca when Finnhub has nothing). For a feature that must mean the
    same thing across years, use "alpaca". An offline client reads both caches without network.
    `alpaca_fallback=False` is the older spelling of source="finnhub".
    """
    if alpaca_fallback is False and source == "auto":
        source = "finnhub"
    as_of = _check(as_of)
    c = _client(client)
    start = as_of - timedelta(hours=lookback_hours)
    rows: list[dict] = []
    if source in ("auto", "finnhub"):
        local_d = as_of.astimezone(cal.ET).date()
        # Cache key per (ticker, ET date, lookback) so the backtest warm-up and agent calls share it.
        frm = local_d - timedelta(days=max(3, lookback_hours // 24 + 1))
        for n in c.company_news(ticker, frm, local_d):
            try:
                t = datetime.fromtimestamp(int(n["datetime"]), tz=timezone.utc)
            except (KeyError, TypeError, ValueError):
                continue
            if start <= t < as_of:
                rows.append({"datetime": t.isoformat(), "headline": n.get("headline", ""),
                             "source": n.get("source", ""), "summary": (n.get("summary") or "")[:300],
                             "provider": "finnhub"})
    if source == "alpaca" or (source == "auto" and not rows):
        rows = [{**r, "provider": "alpaca"} for r in _alpaca_news(ticker, start, as_of, offline=c.offline)
                if start <= datetime.fromisoformat(r["datetime"]) < as_of]
    rows.sort(key=lambda r: r["datetime"], reverse=True)
    return rows[:max_items]


def get_analyst_trend(ticker: str, as_of: datetime, client: FinnhubClient | None = None, months: int = 4) -> dict:
    """Monthly buy/hold/sell counts for periods that ended before as_of, newest first, plus the change in
    net bullish share between the latest two."""
    as_of = _check(as_of)
    local_d = as_of.astimezone(cal.ET).date()
    month_start = date(local_d.year, local_d.month, 1)
    rows = []
    for r in _client(client).recommendation_trends(ticker):
        try:
            p = date.fromisoformat(r["period"])
        except (KeyError, TypeError, ValueError):
            continue
        if p < month_start:  # period p's month is fully over before as_of's month began
            keys = ("strongBuy", "buy", "hold", "sell", "strongSell")
            rows.append({"period": p.isoformat(), **{k: int(r.get(k) or 0) for k in keys}})
    rows.sort(key=lambda r: r["period"], reverse=True)
    rows = rows[:months]

    def bull(r):
        tot = sum(r[k] for k in ("strongBuy", "buy", "hold", "sell", "strongSell"))
        return (r["strongBuy"] + r["buy"] - r["sell"] - r["strongSell"]) / tot if tot else None

    out = {"ticker": ticker, "as_of": as_of.isoformat(), "periods": rows,
           "net_bullish": _r(bull(rows[0])) if rows and bull(rows[0]) is not None else None, "change": None}
    if len(rows) >= 2 and bull(rows[0]) is not None and bull(rows[1]) is not None:
        out["change"] = _r(bull(rows[0]) - bull(rows[1]))
    return out


def get_sector(ticker: str, client: FinnhubClient | None = None) -> str | None:
    """Static company attribute (not time-varying for our purposes)."""
    return _client(client).company_profile(ticker).get("finnhubIndustry") or None
