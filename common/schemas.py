"""Data contracts shared by every pipeline stage (SPEC section 5)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Flag = Literal[
    "earnings_within_hold",  # earnings date within the 5-session hold
    "gap_extended",
    "stale_catalyst",
    "low_liquidity",
    "insufficient_history",
]


class RawPost(BaseModel):
    post_id: str
    posted_at: datetime  # UTC
    text: str
    author: str
    url: str


class Setup(BaseModel):
    setup_id: str  # f"{post_id}:{ticker}"
    post_id: str
    posted_at: datetime
    trade_date: date  # ET session the setup applies to (posts after 09:30 ET apply to the next session)
    ticker: str
    bias: Literal["long", "short"]
    zone_low: float
    zone_high: float  # equal if a single level
    trigger_text: str
    risk_text: str
    catalysts: list[str] = Field(default_factory=list)
    raw_block: str
    setups_in_post: int = 0  # 0 = not filled in (rows written before the field existed)


class CompiledRule(BaseModel):
    setup_id: str
    status: Literal["ok", "uncompilable"]
    entry_limit: float | None = None  # buy limit (long) / sell limit (short)
    stop: float | None = None  # protective stop
    target: float | None = None  # take-profit limit
    expires: Literal["session"] = "session"  # unfilled entry is cancelled at 16:00 ET on trade_date
    unencoded_conditions: list[str] = Field(default_factory=list)
    attempts: int = 0
    errors: list[str] = Field(default_factory=list)


class Order(BaseModel):
    setup_id: str
    ticker: str
    bias: Literal["long", "short"]
    trade_date: date
    entry_limit: float  # long: zone_high; short: zone_low
    take_profit: float  # long: entry*(1+TP_PCT); short: entry*(1-TP_PCT) (recomputed from the actual fill)
    stop: float  # long: entry*(1-SL_PCT); short: entry*(1+SL_PCT) (recomputed from the actual fill)
    tweet_stop_dist_pct: float | None = None  # distance to the tweet's own risk level (feature only)


class ContextAssessment(BaseModel):
    setup_id: str
    conviction: float = Field(ge=0.0, le=1.0)
    flags: list[Flag] = Field(default_factory=list)
    rationale: str  # <= 40 words
    tools_called: list[str] = Field(default_factory=list)


class SimTrade(BaseModel):
    setup_id: str
    trade_date: date
    filled: bool
    entry_time: datetime | None = None
    entry_px: float | None = None
    stop_px: float | None = None
    target_px: float | None = None
    exit_time: datetime | None = None
    exit_px: float | None = None
    exit_reason: Literal["stop", "target", "max_hold", "not_filled"]
    gap_fill: bool = False  # exit filled at a session open past the stop/target
    ret_pct: float | None = None  # signed return after costs (+ is profit, longs and shorts)
    r_multiple: float | None = None  # ret_pct / SL_PCT
    hold_minutes: int | None = None
    minutes_open_to_fill: int | None = None
    features: dict = Field(default_factory=dict)  # observation inputs for the RL env
