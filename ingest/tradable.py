"""Tradability check against the Alpaca assets API, cached in data/ingest/assets.json."""
from __future__ import annotations

import json
import logging

from common.config import DATA_DIR, settings

log = logging.getLogger(__name__)

ASSETS_PATH = DATA_DIR / "ingest" / "assets.json"


def _load() -> dict[str, dict]:
    return json.loads(ASSETS_PATH.read_text()) if ASSETS_PATH.exists() else {}


def _lookup(tc, symbol: str) -> dict:
    from alpaca.common.exceptions import APIError

    try:
        a = tc.get_asset(symbol)
    except APIError as e:
        if "not found" in str(e).lower():
            return {"found": False, "tradable": False}
        raise
    # raw_data client: alpaca-py's Asset model rejects index symbols (class "us_index").
    return {"found": True,
            "tradable": bool(a.get("tradable")) and a.get("status") == "active" and a.get("class") == "us_equity",
            "status": a.get("status"), "class": a.get("class"), "exchange": a.get("exchange"), "name": a.get("name")}


def check(symbols: set[str]) -> dict[str, dict]:
    """symbol -> {"found", "tradable", ...}. Only symbols not yet cached hit the API."""
    cache = _load()
    missing = sorted(s for s in symbols if s not in cache)
    if missing:
        from alpaca.trading.client import TradingClient

        tc = TradingClient(settings.alpaca_api_key, settings.alpaca_secret_key,
                           paper=settings.alpaca_paper, raw_data=True)
        for s in missing:
            cache[s] = _lookup(tc, s)
        ASSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        ASSETS_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {s: cache[s] for s in symbols}


def tradable_symbols(symbols: set[str]) -> set[str]:
    return {s for s, info in check(symbols).items() if info["tradable"]}
