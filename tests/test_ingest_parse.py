import asyncio
import json
from datetime import date, datetime, time, timezone

import pytest

from common.schemas import RawPost
from ingest import calendar, parse

POST = RawPost(
    post_id="111",
    posted_at=datetime(2026, 10, 19, 12, 24, tzinfo=timezone.utc),  # 08:24 ET
    author="tradertvshawn",
    url="https://x.com/tradertvshawn/status/111",
    text="""#STICKYNOTE — OCT 19 📌
$INTC — 91–92 LONG AREA
Upgraded at JPMorgan and now roughly 36% off the recent move/highs. Looking to buy the dip today.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Buyers defend 91–92 and the stock starts reclaiming intraday momentum.
Risk: Clean loss of the zone.

$AAPL — 331 LONG / 337 SHORT
TRADE: 331 hold for the long; 337 rejection for the short.""",
)

INTC = {"ticker": "INTC", "bias": "Long", "zone_low": 91, "zone_high": 92,
        "trigger_text": "Buyers defend 91–92", "risk_text": "Clean loss of the zone.",
        "catalysts": ["JPMorgan upgrade"], "raw_block": "$INTC — 91–92 LONG AREA ..."}


@pytest.fixture(autouse=True)
def fake_calendar(monkeypatch):
    # Fri 2026-10-16, Mon 10-19, Tue 10-20; weekend absent.
    days = [date(2026, 10, 16), date(2026, 10, 19), date(2026, 10, 20)]
    hours = {d: (time(9, 30), time(16, 0)) for d in days}
    monkeypatch.setattr(calendar, "sessions", lambda: (days, hours))


def test_cashtag_hints():
    assert parse.cashtags(POST.text) == ["INTC", "AAPL"]
    assert parse.cashtags("$NIO**: dips, $BRK.B and $nvda") == ["NIO", "BRK.B"]


def test_trade_date_rules():
    utc = lambda *a: datetime(*a, tzinfo=timezone.utc)
    assert calendar.trade_date_for(utc(2026, 10, 19, 12, 24)) == date(2026, 10, 19)  # 08:24 ET premarket
    assert calendar.trade_date_for(utc(2026, 10, 19, 13, 30)) == date(2026, 10, 20)  # 09:30 ET exactly
    assert calendar.trade_date_for(utc(2026, 10, 19, 14, 6)) == date(2026, 10, 20)   # after open
    assert calendar.trade_date_for(utc(2026, 10, 17, 15, 0)) == date(2026, 10, 19)   # Saturday
    assert calendar.trade_date_for(utc(2026, 10, 16, 23, 0)) == date(2026, 10, 19)   # Friday evening


def test_validate_handles_fences_think_and_bad_rows():
    bad_zone = {**INTC, "ticker": "AAPL", "zone_low": 337, "zone_high": 331}
    unknown = {**INTC, "ticker": "MSFT"}
    content = "<think>hmm</think>```json\n" + json.dumps({"setups": [INTC, bad_zone, unknown]}) + "\n```"
    ok, errors = parse.validate(content, POST)
    assert [s.ticker for s in ok] == ["INTC"] and ok[0].bias == "long"
    assert len(errors) == 2 and "does not appear" in errors[1]


def test_validate_rejects_non_json_and_wide_zone():
    assert parse.validate("no json here", POST)[1]
    wide = {**INTC, "zone_low": 50, "zone_high": 92}
    assert parse.validate(json.dumps({"setups": [wide]}), POST)[1]


def test_retry_on_validation_failure(monkeypatch):
    good = json.dumps({"setups": [INTC, {**INTC, "ticker": "AAPL", "bias": "short",
                                         "zone_low": 337, "zone_high": 337, "raw_block": "$AAPL 337 SHORT"}]})
    replies = iter(["not json", good])
    calls = []

    async def fake_chat(messages, **kw):
        calls.append(messages)
        return {"role": "assistant", "content": next(replies), "tool_calls": []}

    monkeypatch.setattr(parse, "chat", fake_chat)
    monkeypatch.setattr(parse, "MIN_INTERVAL_S", 0.0)
    setups, errors, attempts = asyncio.run(parse.parse_post(POST))
    assert attempts == 2 and not errors and len(setups) == 2
    assert "failed validation" in calls[1][-1]["content"]


def test_to_setups_ids_and_dedup():
    rows = [INTC, INTC,  # duplicate ticker+bias -> first kept
            {**INTC, "ticker": "AAPL", "zone_low": 331, "zone_high": 331},
            {**INTC, "ticker": "AAPL", "bias": "short", "zone_low": 337, "zone_high": 337}]
    parsed, _ = parse.validate(json.dumps({"setups": rows}), POST)
    setups = parse.to_setups(POST, parsed)
    assert [s.setup_id for s in setups] == ["111:INTC", "111:AAPL:long", "111:AAPL:short"]
    assert all(s.trade_date == date(2026, 10, 19) for s in setups)
    assert setups[0].zone_low == 91 and setups[0].zone_high == 92
    assert all(s.setups_in_post == 3 for s in setups)
