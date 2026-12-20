"""Walk backwards in 30-day chunks collecting #STICKYNOTE premarket notes (SPEC section 4).

    python -m ingest.fetch [--target 400]

Resumable: every tweet returned is appended to data/ingest/tweets.jsonl and each finished chunk
is recorded in data/ingest/state.json, so a rerun skips finished chunks and never re-bills them.
Output: the newest `target` notes as RawPost rows in data/raw_posts.jsonl.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import date, timedelta

from common.config import DATA_DIR, settings
from common.io import append_jsonl, read_jsonl, write_jsonl
from common.schemas import RawPost
from ingest.calendar import ET
from ingest.twitter import TwitterClient, parse_created_at

log = logging.getLogger(__name__)

WORK_DIR = DATA_DIR / "ingest"
TWEETS_PATH = WORK_DIR / "tweets.jsonl"
STATE_PATH = WORK_DIR / "state.json"
OUT_PATH = DATA_DIR / "raw_posts.jsonl"

CHUNK_DAYS = 30
MAX_EMPTY_CHUNKS = 3  # stop once this many consecutive chunks have no notes (series start)


def _record_search_rows(state: dict, count: int, *, blipbird: bool, empty_page: bool = False) -> None:
    """Keep pre-migration chunks at their historical search rate."""
    state["tweets_billed"] = state.get("tweets_billed", 0) + count
    if blipbird:
        state["blipbird_search_rows"] = state.get("blipbird_search_rows", 0) + count
        if empty_page:
            state["blipbird_empty_pages"] = state.get("blipbird_empty_pages", 0) + 1


def _estimated_cost(state: dict) -> float:
    new_rows = state.get("blipbird_search_rows", 0)
    old_rows = state["tweets_billed"] - new_rows
    return (old_rows * 0.15 + (new_rows + state.get("blipbird_empty_pages", 0)) * 0.30) / 1000


# The note header changed several times (see ingest/NOTES.md), so classify by shape instead:
# a note is a long original post with several cashtags and direction words. Recaps such as
# "Trade #2 off the #stickynote ..." are short (< ~200 chars) and usually name one ticker.
MIN_NOTE_CHARS = 300
_CASHTAG_RE = re.compile(r"\$([A-Z]{1,5}(?:\.[A-Z])?)\b")
_DIRECTION_RE = re.compile(r"\b(LONG|SHORT|FADE|BIAS:)", re.IGNORECASE)
_KEEP_FIELDS = ("id", "url", "text", "createdAt", "isReply", "inReplyToId", "type", "lang")


def is_note(tw: dict, handle: str) -> bool:
    if tw.get("isReply") or tw.get("inReplyToId") or tw.get("retweeted_tweet"):
        return False
    text = tw.get("text") or ""
    if text.startswith("RT @"):
        return False
    if (tw.get("author") or {}).get("userName", "").lower() != handle.lower():
        return False
    return (
        len(text) >= MIN_NOTE_CHARS
        and "#STICKYNOTE" in text.upper()
        and len(set(_CASHTAG_RE.findall(text))) >= 2
        and len(_DIRECTION_RE.findall(text)) >= 2
    )


def to_raw_post(tw: dict) -> RawPost:
    return RawPost(
        post_id=str(tw["id"]),
        posted_at=parse_created_at(tw["createdAt"]),
        text=tw["text"],
        author=tw["author"]["userName"],
        url=tw.get("url") or f"https://x.com/{tw['author']['userName']}/status/{tw['id']}",
    )


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"done_chunks": [], "tweets_billed": 0, "calls": 0}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE_PATH)


def _slim(tw: dict) -> dict:
    out = {k: tw.get(k) for k in _KEEP_FIELDS}
    out["author"] = {"userName": (tw.get("author") or {}).get("userName")}
    out["retweeted_tweet"] = bool(tw.get("retweeted_tweet"))
    return out


def collect_notes(handle: str) -> dict[str, dict]:
    seen: dict[str, dict] = {}
    for tw in read_jsonl(TWEETS_PATH):
        seen[str(tw["id"])] = tw
    return {i: tw for i, tw in seen.items() if is_note(tw, handle)}


def one_per_et_day(posts: list[RawPost]) -> list[RawPost]:
    """Keep the earliest note per ET calendar day; a second note that day is usually a repost."""
    keep: dict[date, RawPost] = {}
    for p in sorted(posts, key=lambda p: p.posted_at):
        day = p.posted_at.astimezone(ET).date()
        if day in keep:
            log.warning("dropping second note on %s: %s (keeping %s)", day, p.post_id, keep[day].post_id)
            continue
        keep[day] = p
    return list(keep.values())


def run(target: int = 400, handle: str | None = None, stop_at: date | None = None) -> list[RawPost]:
    """Walk back until `target` notes are held, or, with `stop_at`, until that date is covered."""
    handle = handle or settings.tweet_query_handle
    state = _load_state()
    done = set(state["done_chunks"])
    client = TwitterClient()
    seen_ids = {str(tw["id"]) for tw in read_jsonl(TWEETS_PATH)}

    until = date.today() + timedelta(days=1)
    empty_streak = 0
    while True:
        notes = collect_notes(handle)
        if len(notes) >= target or (stop_at and until <= stop_at):
            break
        since = until - timedelta(days=CHUNK_DAYS)
        chunk = f"{since}:{until}"
        if chunk not in done:
            query = f"from:{handle} #STICKYNOTE since:{since} until:{until}"
            new, cursor, pages = [], None, 0
            cursors = set()
            while True:
                tweets, cursor = client.search_page(query, cursor)
                pages += 1
                new.extend(_slim(t) for t in tweets if str(t["id"]) not in seen_ids)
                seen_ids.update(str(t["id"]) for t in tweets)
                if not cursor or not tweets:
                    break
                if cursor in cursors:
                    raise RuntimeError("Repeated search cursor, leaving chunk incomplete")
                cursors.add(cursor)
            append_jsonl(TWEETS_PATH, new)
            done.add(chunk)
            state["done_chunks"] = sorted(done)
            state["calls"] += pages
            # Pagination stops at the first empty page, even if it has a cursor.
            _record_search_rows(state, client.tweets_returned, blipbird=client.blipbird, empty_page=not tweets)
            client.tweets_returned = 0
            _save_state(state)
        chunk_notes = sum(
            1 for tw in collect_notes(handle).values()
            if since <= parse_created_at(tw["createdAt"]).date() < until
        )
        log.info("chunk %s: %d notes (total %d)", chunk, chunk_notes, len(collect_notes(handle)))
        empty_streak = 0 if chunk_notes else empty_streak + 1
        if empty_streak >= MAX_EMPTY_CHUNKS and not stop_at:
            log.warning("%d empty chunks in a row; assuming series start", empty_streak)
            break
        until = since

    posts = one_per_et_day([to_raw_post(tw) for tw in collect_notes(handle).values()])
    posts = sorted(posts, key=lambda p: p.posted_at)[-target:]
    write_jsonl(OUT_PATH, posts)
    cost = _estimated_cost(state)
    log.info("wrote %d posts to %s (%d API calls, %d tweets returned, ~$%.5f)",
             len(posts), OUT_PATH, state["calls"], state["tweets_billed"], cost)
    return posts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=400)
    ap.add_argument("--handle", default=None)
    ap.add_argument("--since", type=date.fromisoformat, default=None,
                    help="walk back to this date regardless of empty chunks (e.g. 2021-01-01)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    posts = run(args.target, args.handle, args.since)
    if posts:
        print(f"posts={len(posts)} range={posts[0].posted_at.date()}..{posts[-1].posted_at.date()}")


if __name__ == "__main__":
    main()
