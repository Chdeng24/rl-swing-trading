"""Settings loaded from .env at the repo root. Import `settings` everywhere; never print secrets."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
BARS_DIR = DATA_DIR / "bars"
REPORTS_DIR = ROOT / "reports"
FIXTURES_DIR = ROOT / "fixtures"
LLM_CACHE_DIR = Path(os.getenv("LLM_CACHE_DIR", ROOT / ".llm_cache"))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    tweet_provider: str = field(default_factory=lambda: _env("TWEET_PROVIDER", "twitterapi"))
    blipbird_api_key: str = field(default_factory=lambda: _env("BLIPBIRD_API_KEY"), repr=False)
    twitterapi_key: str = field(default_factory=lambda: _env("TWITTERAPI_KEY"), repr=False)
    tweet_query_handle: str = field(default_factory=lambda: _env("TWEET_QUERY_HANDLE", "TraderTVLive"))

    alpaca_api_key: str = field(default_factory=lambda: _env("ALPACA_API_KEY"), repr=False)
    alpaca_secret_key: str = field(default_factory=lambda: _env("ALPACA_SECRET_KEY"), repr=False)
    alpaca_paper: bool = field(default_factory=lambda: _bool("ALPACA_PAPER", True))

    nvidia_api_key: str = field(default_factory=lambda: _env("NVIDIA_API_KEY"), repr=False)
    nvidia_base_url: str = field(
        default_factory=lambda: _env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    )
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"), repr=False)
    openrouter_base_url: str = field(
        default_factory=lambda: _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    nvidia_model: str = field(default_factory=lambda: _env("NVIDIA_MODEL"))
    nvidia_embed_model: str = field(default_factory=lambda: _env("NVIDIA_EMBED_MODEL"))
    nvidia_embed_dim: int = field(default_factory=lambda: int(_env("NVIDIA_EMBED_DIM", "1024")))
    llm_concurrency: int = field(default_factory=lambda: int(_env("LLM_CONCURRENCY", "4")))
    llm_rpm: float = field(default_factory=lambda: float(_env("LLM_RPM", "35")))
    llm_pool: list[str] = field(default_factory=lambda: [
        m.strip() for m in _env("LLM_POOL").split(",") if m.strip()])
    llm_fallback_models: list[str] = field(default_factory=lambda: [
        m.strip() for m in _env("LLM_FALLBACK_MODELS").split(",") if m.strip()])
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "45")))
    llm_bench_s: float = field(default_factory=lambda: float(_env("LLM_BENCH_S", "900")))
    llm_thinking: bool = field(default_factory=lambda: _bool("LLM_THINKING", False))

    finnhub_api_key: str = field(default_factory=lambda: _env("FINNHUB_API_KEY"), repr=False)
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", "postgresql://trader:trader@localhost:5432/trader")
    )

    # Order compiler defaults (SPEC section 7)
    entry_mode: str = field(default_factory=lambda: _env("ENTRY_MODE", "zone_edge"))
    tp_pct: float = field(default_factory=lambda: float(_env("TP_PCT", "0.01")))
    sl_pct: float = field(default_factory=lambda: float(_env("SL_PCT", "0.05")))


settings = Settings()
