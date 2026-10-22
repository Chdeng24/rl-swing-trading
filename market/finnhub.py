"""Finnhub REST client (free tier), 60 calls/min, every response cached to data/finnhub/.

Endpoints used:
    calendar/earnings       earnings dates (+ actuals once reported)
    company-news            headlines with unix `datetime`
    stock/recommendation    monthly analyst buy/hold/sell counts
    stock/earnings          quarterly EPS surprises
    stock/profile2          company profile (sector = finnhubIndustry)

Cache keys exclude the token. `offline=True` never touches the network (tests, re-runs): a cache miss
returns None.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from common.config import DATA_DIR, settings
from market.ratelimit import RateLimiter

log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines include the token in the URL

BASE = "https://finnhub.io/api/v1"
CACHE_DIR = DATA_DIR / "finnhub"
EARNINGS_FROM = date(2024, 1, 1)  # one wide earnings window per ticker keeps the cache key stable

_LIMITER = RateLimiter(58, 60.0)  # shared across clients: the quota is per API key


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, (httpx.TransportError,))


class FinnhubClient:
    def __init__(self, cache_dir: Path = CACHE_DIR, offline: bool = False, api_key: str | None = None):
        self.cache_dir = Path(cache_dir)
        self.offline = offline or not (api_key or settings.finnhub_api_key)
        self._key = api_key or settings.finnhub_api_key
        self._http: httpx.Client | None = None
        self.calls = 0

    # ------------------------------------------------------------------ plumbing
    def cache_path(self, endpoint: str, params: dict) -> Path:
        canon = json.dumps(sorted(params.items()), default=str)
        h = hashlib.sha256(canon.encode()).hexdigest()[:20]
        sym = str(params.get("symbol", "_"))
        return self.cache_dir / endpoint.replace("/", "_") / f"{sym}_{h}.json"

    @retry(retry=retry_if_exception(_retryable), wait=wait_exponential_jitter(initial=2, max=60),
           stop=stop_after_attempt(6), reraise=True)
    def _fetch(self, endpoint: str, params: dict) -> Any:
        if self._http is None:
            self._http = httpx.Client(base_url=BASE, timeout=30.0)
        _LIMITER.acquire()
        self.calls += 1
        r = self._http.get(f"/{endpoint}", params={**params, "token": self._key})
        r.raise_for_status()
        return r.json()

    def get(self, endpoint: str, _cache_name: str | None = None, **params) -> Any | None:
        path = (self.cache_dir / endpoint.replace("/", "_") / f"{_cache_name}.json") if _cache_name \
            else self.cache_path(endpoint, params)
        if path.exists():
            return json.loads(path.read_text())
        if self.offline:
            return None
        try:
            data = self._fetch(endpoint, params)
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):  # premium-only or bad symbol: cache the refusal
                log.warning("finnhub %s %s refused: %s", endpoint, params.get("symbol"), e.response.status_code)
                data = None
            else:
                raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    # ------------------------------------------------------------------ endpoints
    def earnings_calendar(self, symbol: str) -> list[dict]:
        """All earnings events from EARNINGS_FROM to ~4 months ahead, cached once per symbol."""
        to = date.today() + timedelta(days=120)
        r = self.get("calendar/earnings", _cache_name=symbol, symbol=symbol,
                     **{"from": EARNINGS_FROM.isoformat(), "to": to.isoformat()})
        return (r or {}).get("earningsCalendar", []) or []

    def company_news(self, symbol: str, frm: date, to: date) -> list[dict]:
        r = self.get("company-news", symbol=symbol, **{"from": frm.isoformat(), "to": to.isoformat()})
        return r if isinstance(r, list) else []

    def recommendation_trends(self, symbol: str) -> list[dict]:
        r = self.get("stock/recommendation", symbol=symbol)
        return r if isinstance(r, list) else []

    def earnings_surprises(self, symbol: str) -> list[dict]:
        r = self.get("stock/earnings", symbol=symbol)
        return r if isinstance(r, list) else []

    def company_profile(self, symbol: str) -> dict:
        r = self.get("stock/profile2", symbol=symbol)
        return r if isinstance(r, dict) else {}

