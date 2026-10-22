"""Alpaca bars: on-disk layout, loaders, and resumable downloader.

Layout (root defaults to data/bars; fixtures/bars uses the same layout):
    {root}/{TICKER}/{YYYY-MM-DD}.parquet      regular-session minute bars (09:30 <= ts < close ET)
    {root}/{TICKER}/pre/{YYYY-MM-DD}.parquet  premarket minute bars (04:00 <= ts < 09:30 ET)
    {root}/daily/{TICKER}.parquet             daily bars, one row per session (split-adjusted)
    {root}/daily_raw/{TICKER}.parquet         unadjusted daily bars, only used for `split_factor`
Columns: timestamp (UTC, bar start), open, high, low, close, volume, trade_count, vwap.

Loaders always re-filter by session window, so files that also contain premarket bars (the fixtures do)
are read correctly. An empty parquet file marks "downloaded, no data" so resumed runs skip it.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from common.config import BARS_DIR, DATA_DIR, settings
from market import calendar as cal
from market.ratelimit import RateLimiter

log = logging.getLogger(__name__)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
ASSETS_CACHE = DATA_DIR / "assets.json"


def minute_path(ticker: str, d: date, root: Path = BARS_DIR) -> Path:
    return Path(root) / ticker / f"{d.isoformat()}.parquet"


def pre_path(ticker: str, d: date, root: Path = BARS_DIR) -> Path:
    return Path(root) / ticker / "pre" / f"{d.isoformat()}.parquet"


def daily_path(ticker: str, root: Path = BARS_DIR, raw: bool = False) -> Path:
    return Path(root) / ("daily_raw" if raw else "daily") / f"{ticker}.parquet"


def _empty() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return _empty()
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def load_minute(ticker: str, d: date, root: Path = BARS_DIR, part: str = "regular") -> pd.DataFrame:
    """Minute bars for one ET date. part = "regular" | "pre" | "all" (pre + regular)."""
    s = cal.session(d)
    if s is None:
        return _empty()
    frames = [_read(minute_path(ticker, d, root)), _read(pre_path(ticker, d, root))]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else _empty()
    lo = {"regular": s.open, "pre": s.premarket_open, "all": s.premarket_open}[part]
    hi = {"regular": s.close, "pre": s.open, "all": s.close}[part]
    ts = df["timestamp"]
    out = df[(ts >= lo) & (ts < hi)].drop_duplicates("timestamp").sort_values("timestamp")
    return out.reset_index(drop=True)


def has_minute(ticker: str, d: date, root: Path = BARS_DIR) -> bool:
    return minute_path(ticker, d, root).exists()


def load_daily(ticker: str, root: Path = BARS_DIR, raw: bool = False) -> pd.DataFrame:
    """Daily bars with an added `date` column (ET session date), sorted."""
    df = _read(daily_path(ticker, root, raw))
    df["date"] = df["timestamp"].dt.tz_convert(cal.ET).dt.date
    return df.sort_values("timestamp").reset_index(drop=True)


def _clean_ratio(f: float) -> float:
    if abs(f - 1) < 0.005:
        return 1.0
    return round(f, 3) if f >= 1 else 1 / round(1 / f, 3)


_split_cache: dict[tuple, pd.Series] = {}


def split_factor(ticker: str, d: date, root: Path = BARS_DIR) -> float:
    """Price-basis factor on ET date d: price as traded on d = split-adjusted price * factor.

    Ratio of unadjusted to split-adjusted close on the latest session <= d that has both (the split
    ratio is announced before it takes effect). 1.0 when no raw bars exist (fixtures, no splits).
    """
    key = (ticker, str(root))
    if key not in _split_cache:
        raw, adj = load_daily(ticker, root, raw=True), load_daily(ticker, root)
        if raw.empty or adj.empty:
            _split_cache[key] = pd.Series(dtype=float)
        else:
            m = adj[["date", "close"]].merge(raw[["date", "close"]], on="date", suffixes=("", "_raw"))
            _split_cache[key] = pd.Series((m["close_raw"] / m["close"]).to_numpy(), index=m["date"])
    ser = _split_cache[key]
    ser = ser[ser.index <= d]
    return 1.0 if ser.empty else _clean_ratio(float(ser.iloc[-1]))


# --------------------------------------------------------------------------- downloader


class AlpacaBars:
    """Resumable SIP downloader (IEX fallback). ~200 req/min free plan, so we limit to 190."""

    def __init__(self, root: Path = BARS_DIR, rpm: int = 190):
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient

        self.root = Path(root)
        self.client = StockHistoricalDataClient(settings.alpaca_api_key, settings.alpaca_secret_key)
        self.limiter = RateLimiter(rpm, 60.0)
        self.feed = DataFeed.SIP
        self.requests = 0

    def _fetch(self, tickers: list[str], timeframe, start: datetime, end: datetime, raw: bool = False) -> pd.DataFrame:
        from alpaca.common.exceptions import APIError
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest

        for attempt in range(5):
            req = StockBarsRequest(symbol_or_symbols=tickers, timeframe=timeframe, start=start, end=end,
                                   feed=self.feed, adjustment=Adjustment.RAW if raw else Adjustment.SPLIT)
            self.limiter.acquire()
            self.requests += 1
            try:
                df = self.client.get_stock_bars(req).df
                break
            except APIError as e:
                msg = str(e).lower()
                if self.feed == DataFeed.SIP and ("sip" in msg or "subscription" in msg):
                    log.warning("SIP refused (%s); falling back to IEX feed", e)
                    self.feed = DataFeed.IEX
                    continue
                if "429" in msg or "too many" in msg or "rate limit" in msg:
                    import time
                    time.sleep(2 ** attempt * 5)
                    continue
                raise
        else:
            raise RuntimeError(f"bars request failed after retries: {tickers} {start}..{end}")
        if df is None or df.empty:
            return pd.DataFrame(columns=["symbol", *COLUMNS])
        df = df.reset_index()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for c in COLUMNS:
            if c not in df:
                df[c] = float("nan")
        return df[["symbol", *COLUMNS]]

    @staticmethod
    def _clusters(dates: list[date], max_gap_sessions: int = 3) -> list[list[date]]:
        """Group sorted session dates into runs so one request covers several nearby days."""
        runs: list[list[date]] = []
        for d in sorted(dates):
            if runs and len(cal.sessions_between(runs[-1][-1], d)) - 1 <= max_gap_sessions and \
                    len(runs[-1]) < 12:
                runs[-1].append(d)
            else:
                runs.append([d])
        return runs

    def download_minute(self, ticker: str, dates: Iterable[date]) -> int:
        """Download premarket + regular minute bars for each session date not already on disk."""
        from alpaca.data.timeframe import TimeFrame

        today = datetime.now(timezone.utc).date()
        need = sorted({d for d in dates if cal.is_trading_day(d) and d < today and
                       not minute_path(ticker, d, self.root).exists()})
        written = 0
        for run in self._clusters(need):
            first, last = cal.session(run[0]), cal.session(run[-1])
            df = self._fetch([ticker], TimeFrame.Minute, first.premarket_open, last.close)
            for d in cal.sessions_between(run[0], run[-1]):
                if minute_path(ticker, d.date, self.root).exists():
                    continue
                ts = df["timestamp"]
                reg = df[(ts >= d.open) & (ts < d.close)][COLUMNS]
                pre = df[(ts >= d.premarket_open) & (ts < d.open)][COLUMNS]
                p = minute_path(ticker, d.date, self.root)
                p.parent.mkdir(parents=True, exist_ok=True)
                pre_p = pre_path(ticker, d.date, self.root)
                pre_p.parent.mkdir(parents=True, exist_ok=True)
                pre.to_parquet(pre_p, index=False)
                reg.to_parquet(p, index=False)  # written last: its existence marks the date complete
                written += 1
        return written

    def download_daily(self, tickers: list[str], start: date, end: date, batch: int = 50, raw: bool = False) -> int:
        """Daily bars covering [start, end]; skips tickers whose file already covers the range.
        raw=True stores unadjusted bars under daily_raw/ (for split_factor)."""
        from alpaca.data.timeframe import TimeFrame

        end = min(end, datetime.now(timezone.utc).date() - timedelta(days=1))
        todo = []
        for t in tickers:
            df = load_daily(t, self.root, raw)
            first_needed = cal.next_sessions(start, 1, include=True)[0].date
            last_needed = cal.prev_sessions(end + timedelta(days=1), 1)[0].date
            if len(df) and df["date"].min() <= first_needed and df["date"].max() >= last_needed:
                continue
            todo.append(t)
        n = 0
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            s = datetime.combine(start, datetime.min.time(), cal.ET).astimezone(timezone.utc)
            e = datetime.combine(end + timedelta(days=1), datetime.min.time(), cal.ET).astimezone(timezone.utc)
            df = self._fetch(chunk, TimeFrame.Day, s, e, raw=raw)
            for t in chunk:
                new = df[df["symbol"] == t][COLUMNS]
                old = _read(daily_path(t, self.root, raw))
                merged = pd.concat([old, new], ignore_index=True) if len(old) else new
                merged = merged.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                p = daily_path(t, self.root, raw)
                p.parent.mkdir(parents=True, exist_ok=True)
                merged.to_parquet(p, index=False)
                n += 1
        return n


def tradable(tickers: Iterable[str], cache: Path = ASSETS_CACHE) -> dict[str, bool]:
    """Alpaca assets check, cached to data/assets.json. Unknown symbols count as not tradable."""
    import json

    from alpaca.common.exceptions import APIError
    from alpaca.trading.client import TradingClient

    known = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [t for t in set(tickers) if t not in known]
    if missing:
        tc = TradingClient(settings.alpaca_api_key, settings.alpaca_secret_key, paper=settings.alpaca_paper)
        limiter = RateLimiter(190, 60.0)
        for t in missing:
            limiter.acquire()
            try:
                a = tc.get_asset(t)
                known[t] = bool(a.tradable)
            except APIError:
                known[t] = False
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=0, sort_keys=True))
    return {t: known[t] for t in tickers}
