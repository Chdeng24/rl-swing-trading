from datetime import datetime, timezone

from common.schemas import RawPost
from ingest.fetch import is_note, one_per_et_day
from ingest.twitter import parse_created_at

NOTE = """#STICKYNOTE — OCT 21 📌

PREMARKET / MARKET SETUP: Risk-on tone developing into mega-cap earnings.

$TSLA — 375 LONG AREA
Earnings tonight. Feels like the stock could catch a bid.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Hold 375 and build momentum through the morning.
Risk: Loss of 375 or pre-earnings momentum fading.

$NVDA — 218 LONG
SO WHAT'S THE TRADE?
Bias: Long
"""


def _tw(text, user="tradertvshawn", **kw):
    return {"id": "1", "text": text, "author": {"userName": user}, "isReply": False, **kw}


def test_note_accepted():
    assert is_note(_tw(NOTE), "tradertvshawn")


def test_old_format_accepted():
    old = ("Daily #Stickynote - August 11, 2026 📈🔥\n\nOverall feel: Long bias this morning.\n\n"
           "$SPCX 135 LONG 🚀 – nailed the 130 long yday levels the low, let's see if the 200pd holds.\n\n"
           "$INTC 98 Break LONG 💪 – watching the play off the 95 offer price.\n\n"
           "$NVDA 220 LONG ⚡ – waiting on new models and deal w IBM, looking to get back to ATH.")
    assert is_note(_tw(old), "TraderTVShawn")


def test_recap_reply_retweet_and_other_author_rejected():
    recap = "🫡🫡 Trade #2 off the #stickynote is $AAPL LONG 343.  Now 344.65 #trading"
    assert not is_note(_tw(recap), "tradertvshawn")
    assert not is_note(_tw(NOTE, isReply=True), "tradertvshawn")
    assert not is_note(_tw(NOTE, retweeted_tweet={"id": "2"}), "tradertvshawn")
    assert not is_note(_tw("RT @x: " + NOTE), "tradertvshawn")
    assert not is_note(_tw(NOTE, user="someoneelse"), "tradertvshawn")


def test_parse_created_at_formats():
    want = datetime(2026, 10, 19, 12, 3, tzinfo=timezone.utc)
    assert parse_created_at("Mon Oct 19 12:03:00 +0000 2026") == want
    assert parse_created_at("2026-10-19T12:03:00.000Z") == want
    assert parse_created_at("2026-10-19T08:03:00-04:00") == want


def test_one_note_per_et_day_keeps_earliest():
    mk = lambda pid, *t: RawPost(post_id=pid, posted_at=datetime(*t, tzinfo=timezone.utc),
                                 text="x", author="a", url="u")
    posts = [mk("late", 2025, 8, 13, 15, 0), mk("early", 2025, 8, 13, 12, 0),
             mk("next", 2025, 8, 14, 3, 0),  # 23:00 ET on Aug 13 -> same ET day as "early"
             mk("other", 2025, 8, 14, 12, 0)]
    assert [p.post_id for p in one_per_et_day(posts)] == ["early", "other"]
