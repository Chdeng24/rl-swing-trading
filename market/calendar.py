"""NYSE trading calendar: session dates with regular-hours open/close in UTC.

Source of truth is Alpaca's calendar endpoint, cached to data/calendar.json by `refresh_from_alpaca`.
Dates outside the cached range fall back to the rule-based NYSE holiday/early-close schedule below,
which is what tests and fixtures use (no network).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from common.config import DATA_DIR

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
CALENDAR_CACHE = DATA_DIR / "calendar.json"
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
PREMARKET_OPEN = time(4, 0)

# One-off closures that no rule predicts.
SPECIAL_CLOSURES = {date(2025, 1, 9)}  # national day of mourning, President Carter


@dataclass(frozen=True)
class Session:
    date: date
    open: datetime  # UTC
    close: datetime  # UTC

    @property
    def premarket_open(self) -> datetime:
        return datetime.combine(self.date, PREMARKET_OPEN, ET).astimezone(timezone.utc)


def _easter(y: int) -> date:
    """Anonymous Gregorian algorithm."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _nth_weekday(y: int, month: int, weekday: int, n: int) -> date:
    d = date(y, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, month: int, weekday: int) -> date:
    d = date(y, month + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    """Saturday holidays move to Friday, Sunday holidays to Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def _holidays(y: int) -> frozenset[date]:
    h = {
        _nth_weekday(y, 1, 0, 3),  # MLK
        _nth_weekday(y, 2, 0, 3),  # Presidents
        _easter(y) - timedelta(days=2),  # Good Friday
        _last_weekday(y, 5, 0),  # Memorial
        _observed(date(y, 7, 4)),
        _nth_weekday(y, 9, 0, 1),  # Labor
        _nth_weekday(y, 11, 3, 4),  # Thanksgiving
        _observed(date(y, 12, 25)),
    }
    ny = date(y, 1, 1)
    if ny.weekday() != 5:  # NYSE does not close the prior Friday when Jan 1 is a Saturday
        h.add(_observed(ny))
    if y >= 2022:
        h.add(_observed(date(y, 6, 19)))
    return frozenset(h | {d for d in SPECIAL_CLOSURES if d.year == y})


def _early_closes(y: int) -> set[date]:
    out = {_nth_weekday(y, 11, 3, 4) + timedelta(days=1)}  # day after Thanksgiving
    for d in (date(y, 7, 3), date(y, 12, 24)):
        if d.weekday() < 5 and d not in _holidays(y):
            out.add(d)
    return out


def _rule_session(d: date) -> Session | None:
    if d.weekday() >= 5 or d in _holidays(d.year):
        return None
    close_t = EARLY_CLOSE if d in _early_closes(d.year) else REGULAR_CLOSE
    return Session(
        d,
        datetime.combine(d, REGULAR_OPEN, ET).astimezone(timezone.utc),
        datetime.combine(d, close_t, ET).astimezone(timezone.utc),
    )


@lru_cache(maxsize=1)
def _cached() -> tuple[date | None, date | None, dict[date, Session]]:
    if not CALENDAR_CACHE.exists():
        return None, None, {}
    raw = json.loads(CALENDAR_CACHE.read_text())
    sessions = {}
    for row in raw["sessions"]:
        d = date.fromisoformat(row["date"])
        sessions[d] = Session(
            d,
            datetime.combine(d, time.fromisoformat(row["open"]), ET).astimezone(timezone.utc),
            datetime.combine(d, time.fromisoformat(row["close"]), ET).astimezone(timezone.utc),
        )
    return date.fromisoformat(raw["start"]), date.fromisoformat(raw["end"]), sessions


def session(d: date) -> Session | None:
    """The regular session on `d`, or None if the market is closed."""
    start, end, sessions = _cached()
    if start and start <= d <= end:
        return sessions.get(d)
    return _rule_session(d)


def is_trading_day(d: date) -> bool:
    return session(d) is not None


def sessions_between(start: date, end: date) -> list[Session]:
    """All sessions with start <= date <= end."""
    out, d = [], start
    while d <= end:
        s = session(d)
        if s:
            out.append(s)
        d += timedelta(days=1)
    return out


def next_sessions(d: date, n: int, include: bool = False) -> list[Session]:
    """The next `n` sessions after `d` (starting at `d` itself if `include` and it is a session)."""
    out, cur = [], d if include else d + timedelta(days=1)
    while len(out) < n:
        s = session(cur)
        if s:
            out.append(s)
        cur += timedelta(days=1)
    return out


def prev_sessions(d: date, n: int) -> list[Session]:
    """The `n` sessions strictly before `d`, oldest first."""
    out, cur = [], d - timedelta(days=1)
    while len(out) < n:
        s = session(cur)
        if s:
            out.append(s)
        cur -= timedelta(days=1)
    return out[::-1]


def prev_session(d: date) -> Session:
    return prev_sessions(d, 1)[0]


def session_for_post(posted_at: datetime) -> date:
    """ET session a post applies to: same day if before 09:30 ET on a trading day, else the next session."""
    local = posted_at.astimezone(ET)
    d = local.date()
    s = session(d)
    if s and posted_at < s.open:
        return d
    return next_sessions(d, 1)[0].date


def refresh_from_alpaca(start: date, end: date, path: Path = CALENDAR_CACHE) -> int:
    """Fetch Alpaca's calendar for [start, end] and cache it. Returns the session count."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest

    from common.config import settings

    tc = TradingClient(settings.alpaca_api_key, settings.alpaca_secret_key, paper=settings.alpaca_paper)
    cal = tc.get_calendar(GetCalendarRequest(start=start, end=end))
    rows = []
    for c in cal:
        o, cl = c.open, c.close  # naive ET datetimes
        rows.append({"date": c.date.isoformat(), "open": o.time().isoformat(), "close": cl.time().isoformat()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"start": start.isoformat(), "end": end.isoformat(), "sessions": rows}))
    _cached.cache_clear()
    mismatches = [r["date"] for r in rows if _rule_session(date.fromisoformat(r["date"])) is None]
    if mismatches:
        log.warning("Alpaca sessions on rule-based holidays: %s", mismatches)
    return len(rows)
