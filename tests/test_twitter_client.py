from dataclasses import replace

import httpx
import pytest

from ingest import twitter
from ingest.fetch import _estimated_cost, _record_search_rows


def test_paging_and_lookup_keep_explicit_keys_on_original_host(monkeypatch):
    monkeypatch.setattr(twitter, "settings", replace(twitter.settings, tweet_provider="blipbird",
                                                    blipbird_api_key="new", twitterapi_key="old"))
    calls = []

    def handle(req):
        calls.append((req.url.host, req.headers["X-API-Key"], req.url.path, req.url.params.get("cursor")))
        return httpx.Response(200, json={"tweets": [{"id": "42"}], "has_next_page": len(calls) == 1,
                                         "next_cursor": "more"})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handle), **kw))
    api = twitter.TwitterClient()
    api.search_all("from:example")
    assert api.tweets_returned == 2
    assert api.tweets_by_ids(["42"]) == [{"id": "42"}]
    twitter.TwitterClient("explicit").tweets_by_ids(["42"])
    assert calls == [
        ("api.blipbird.com", "new", "/twitter/tweet/advanced_search", None),
        ("api.blipbird.com", "new", "/twitter/tweet/advanced_search", "more"),
        ("api.blipbird.com", "new", "/twitter/tweets", None),
        ("api.twitterapi.io", "explicit", "/twitter/tweets", None),
    ]


def test_missing_key_does_not_reuse_old_key(monkeypatch):
    monkeypatch.setattr(twitter, "settings", replace(twitter.settings, tweet_provider="blipbird",
                                                    blipbird_api_key="", twitterapi_key="old"))
    with pytest.raises(ValueError, match="BLIPBIRD_API_KEY"):
        twitter.TwitterClient()


def test_resuming_preserves_old_cost():
    state = {"tweets_billed": 1000}
    assert _estimated_cost(state) == pytest.approx(0.15)
    _record_search_rows(state, 1000, blipbird=True)
    assert _estimated_cost(state) == pytest.approx(0.45)


def test_empty_search_pages_count_separately_from_returned_posts():
    state = {"tweets_billed": 0}
    _record_search_rows(state, 0, blipbird=True, empty_page=True)
    _record_search_rows(state, 2, blipbird=True, empty_page=True)
    _record_search_rows(state, 0, blipbird=False, empty_page=True)
    assert state["tweets_billed"] == 2
    assert _estimated_cost(state) == pytest.approx(0.0012)


def test_repeated_cursor_does_not_complete_chunk(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from ingest import fetch

    client = Mock()
    client.search_page.side_effect = [([{"id": "42"}], "same")] * 2
    monkeypatch.setattr(fetch, "TwitterClient", lambda: client)
    monkeypatch.setattr(fetch, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(fetch, "TWEETS_PATH", tmp_path / "tweets.jsonl")
    with pytest.raises(RuntimeError, match="Repeated search cursor"):
        fetch.run(handle="example")
    assert not fetch.STATE_PATH.exists()
