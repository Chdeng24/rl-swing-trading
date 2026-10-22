"""NYSE session calendar (from Alpaca's /v2/calendar, cached on disk) and trade_date assignment."""
from __future__ import annotations

import json
from bisect import bisect_left
from datetime import date, datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

from common.config import DATA_DIR, settings

ET = ZoneInfo("America/New_York")
CAL_PATH = DATA_DIR / "ingest" / "nyse_calendar.json"
CAL_START, CAL_END = date(2015, 1, 1), date(2027, 12, 31)


def _fetch() -> list[dict]:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest

    tc = TradingClient(settings.alpaca_api_key, settings.alpaca_secret_key, paper=settings.alpaca_paper)
    cal = tc.get_calendar(GetCalendarRequest(start=CAL_START, end=CAL_END))
    return [{"date": c.date.isoformat(), "open": c.open.time().isoformat(),
             "close": c.close.time().isoformat()} for c in cal]


@lru_cache(maxsize=1)
def sessions() -> tuple[list[date], dict[date, tuple[time, time]]]:
    """Sorted trading days and their (open, close) in ET."""
    if CAL_PATH.exists():
        rows = json.loads(CAL_PATH.read_text())
    else:
        rows = _fetch()
        CAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        CAL_PATH.write_text(json.dumps(rows))
    hours = {date.fromisoformat(r["date"]): (time.fromisoformat(r["open"]), time.fromisoformat(r["close"]))
             for r in rows}
    return sorted(hours), hours


def trade_date_for(posted_at: datetime) -> date:
    """The ET session a post applies to: the same day if posted before that day's open,
    otherwise the next session (SPEC section 5)."""
    days, hours = sessions()
    local = posted_at.astimezone(ET)
    i = bisect_left(days, local.date())
    if i < len(days) and days[i] == local.date() and local.time() >= hours[days[i]][0]:
        i += 1
    if i >= len(days):
        raise ValueError(f"{posted_at} is outside the cached calendar")
    return days[i]
