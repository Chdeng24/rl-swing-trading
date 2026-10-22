from datetime import date, datetime, timezone

import pytest

from market import calendar as cal
from market.ratelimit import RateLimiter


@pytest.mark.parametrize("d", [
    date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25), date(2026, 1, 1),
    date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19),
    date(2026, 7, 3),  # July 4 2026 is a Saturday -> observed Friday
    date(2026, 11, 26), date(2026, 12, 25), date(2025, 1, 9),
])
def test_holidays_closed(d):
    assert not cal.is_trading_day(d)


def test_early_closes_and_normal_days():
    assert cal.session(date(2026, 11, 27)).close == datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)
    assert cal.session(date(2025, 12, 24)).close.astimezone(cal.ET).hour == 13
    s = cal.session(date(2026, 10, 19))
    assert s.open == datetime(2026, 10, 19, 13, 30, tzinfo=timezone.utc)
    assert s.close == datetime(2026, 10, 19, 20, 0, tzinfo=timezone.utc)
    assert cal.session(date(2026, 1, 15)).open.hour == 14  # EST


def test_session_navigation():
    assert cal.prev_session(date(2026, 10, 19)).date == date(2026, 10, 16)
    assert [s.date.day for s in cal.next_sessions(date(2026, 10, 19), 5)] == [20, 21, 22, 23, 26]
    assert cal.next_sessions(date(2026, 11, 25), 1)[0].date == date(2026, 11, 27)


def test_session_for_post():
    assert cal.session_for_post(datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)) == date(2026, 10, 19)
    assert cal.session_for_post(datetime(2026, 10, 19, 14, 0, tzinfo=timezone.utc)) == date(2026, 10, 20)
    assert cal.session_for_post(datetime(2026, 10, 17, 14, 0, tzinfo=timezone.utc)) == date(2026, 10, 19)


def test_rate_limiter_blocks_until_window_frees():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    rl = RateLimiter(3, 60.0, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        rl.acquire()
    assert slept == []
    rl.acquire()
    assert sum(slept) == pytest.approx(60.0)
    assert now[0] >= 60.0
