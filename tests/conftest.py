"""Shared pytest fixtures: paths to the hand-made samples in fixtures/ and loaded models."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from common.config import FIXTURES_DIR, settings
from common.io import read_models
from common.schemas import CompiledRule, ContextAssessment, RawPost, Setup, SimTrade


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls a real external API (skipped if the key is missing)")


@pytest.fixture(scope="session")
def fixtures_dir():
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def raw_posts() -> list[RawPost]:
    return read_models(FIXTURES_DIR / "raw_posts.jsonl", RawPost)


@pytest.fixture(scope="session")
def setups() -> list[Setup]:
    return read_models(FIXTURES_DIR / "setups.jsonl", Setup)


@pytest.fixture(scope="session")
def rules() -> list[CompiledRule]:
    return read_models(FIXTURES_DIR / "rules.jsonl", CompiledRule)


@pytest.fixture(scope="session")
def contexts() -> list[ContextAssessment]:
    return read_models(FIXTURES_DIR / "context.jsonl", ContextAssessment)


@pytest.fixture(scope="session")
def sim_trades() -> list[SimTrade]:
    return read_models(FIXTURES_DIR / "sim_trades.jsonl", SimTrade)


@pytest.fixture(scope="session")
def load_bars():
    """load_bars("INTC", date(2026, 10, 19)) -> minute-bar DataFrame (includes premarket on trade_date)."""
    def _load(ticker: str, d: date) -> pd.DataFrame:
        return pd.read_parquet(FIXTURES_DIR / "bars" / ticker / f"{d.isoformat()}.parquet")
    return _load


@pytest.fixture
def needs_nvidia():
    if not settings.nvidia_api_key:
        pytest.skip("NVIDIA_API_KEY not set")
