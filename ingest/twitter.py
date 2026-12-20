"""Post search and ID lookup client (SPEC section 4)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from common.config import settings

log = logging.getLogger(__name__)

BASE = "https://api.twitterapi.io"


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code == 429 or exc.response.status_code >= 500
    )


_retry = retry(
    retry=retry_if_exception(_retryable),
    wait=wait_exponential_jitter(initial=2, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)


class TwitterClient:
    def __init__(self, api_key: str | None = None):
        # Explicit credentials predate provider selection and belong to TwitterAPI.io.
        self.blipbird = api_key is None and settings.tweet_provider == "blipbird"
        key = settings.blipbird_api_key if self.blipbird else api_key or settings.twitterapi_key
        if self.blipbird and not key:
            raise ValueError("TWEET_PROVIDER=blipbird requires BLIPBIRD_API_KEY")
        self._http = httpx.Client(
            base_url="https://api.blipbird.com" if self.blipbird else BASE,
            headers={"X-API-Key": key},
            timeout=60,
        )
        self.calls = 0
        self.tweets_returned = 0

    @_retry
    def _get(self, path: str, params: dict) -> dict:
        self.calls += 1
        r = self._http.get(path, params=params)
        r.raise_for_status()
        return r.json()

    def search_page(self, query: str, cursor: str | None = None) -> tuple[list[dict], str | None]:
        """One page of advanced search. Returns (tweets, next_cursor or None)."""
        params = {"query": query, "queryType": "Latest"}
        if cursor:
            params["cursor"] = cursor
        r = self._get("/twitter/tweet/advanced_search", params)
        tweets = r.get("tweets", r.get("data", {}).get("tweets", [])) or []
        self.tweets_returned += len(tweets)
        nxt = r.get("next_cursor") if r.get("has_next_page") else None
        return tweets, (nxt or None)

    def search_all(self, query: str, max_pages: int = 50) -> list[dict]:
        out, cursor = [], None
        for _ in range(max_pages):
            tweets, cursor = self.search_page(query, cursor)
            out.extend(tweets)
            if not cursor or not tweets:
                break
        return out

    def tweets_by_ids(self, ids: list[str]) -> list[dict]:
        r = self._get("/twitter/tweets", {"tweet_ids": ",".join(ids)})
        tweets = r.get("tweets", r.get("data", {}).get("tweets", [])) or []
        self.tweets_returned += len(tweets)
        return tweets


def parse_created_at(s: str) -> datetime:
    """`Tue Oct 19 12:03:00 +0000 2026` or ISO 8601 -> aware UTC datetime."""
    s = s.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
        except ValueError:
            dt = parsedate_to_datetime(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
