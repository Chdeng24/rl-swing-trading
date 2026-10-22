"""Position-sizing environment (SPEC section 10).

One step = one filled trade, in fill-time order. The agent sees the trade's 18 table features plus 4
portfolio-state features, picks a size multiplier, and the reward is computed from the trade's
already-known simulated outcome (ret_pct). The model never sees the outcome as an input.

Unlimited bankroll: the base position is $100 (BASE_DOLLARS) per trade, every filled trade is taken, and
there are no portfolio caps. The only hard rule is that the multiplier is one of SIZE_MULTS.

Any feature table with these columns plugs in (synthetic, or real data built by eval/features.py):

    meta:     setup_id, entry_time, exit_time, ret_pct (fraction, signed, after costs)
              (+ optional r_multiple, trade_date, ticker, industry)
    features: TABLE_FEATURES below

A SimTrade-style `features` dict column is expanded into columns. A `flags` list column (ContextAssessment
style) or a `flag_earnings_within_hold` column fills `earnings_within_hold` if it's missing.
The 4 PORTFOLIO_FEATURES are computed by the env, point-in-time, from the positions it holds.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from common.config import DATA_DIR, settings

SIZE_MULTS = tuple(float(x) for x in os.getenv("SIZE_MULTS", "0,0.5,1.0,1.5,2.0").split(","))
BASELINE_ACTION = SIZE_MULTS.index(1.0)
BASE_DOLLARS = 100.0
REWARD_SCALE = 1 / 100.0  # rewards in units of $100
DD_PENALTY = 0.5

TABLE_FEATURES = (
    "atr_pct",
    "gap_pct",
    "ret_5d",
    "rel_volume",
    "minutes_open_to_fill",
    "spy_ret_1d",
    "spy_ret_5d",
    # earnings_within_hold / last_eps_surprise_pct / analyst_net_change dropped from the observation
    # (2026-10-21): constant or almost all missing on train (Finnhub free tier keeps ~4 recent quarters/months)
    "news_count_48h",
    "bias",  # +1 long / -1 short
    "setups_in_post",
    "tweet_stop_dist_pct",  # 0 if None
    "similar_mean_r",
    "similar_count",
    "tweeter_win_rate_last20",
    "conviction",
    # point-in-time extras keyed by setup_id (agents/): last 10-Q/10-K accepted before the post, and an LLM
    # read of the same 48h headlines the context agent sees
    "rev_yoy",
    "eps_yoy",
    "gross_margin",
    "net_margin",
    "days_since_filing",
    "has_fundamentals",
    "rev_qoq",
    "eps_qoq",  # single-quarter EPS derived from YTD filings: approximate, noisy
    "op_margin",
    "gross_margin_chg_yoy",
    "log_market_cap",
    "premarket_rel_volume",
    "dist_sma20",  # fill price vs 20-day average
    "dist_sma50",
    "days_to_earnings_est",
    "vix_prev_close",
    "vix_chg_5d",
    "sector_ret_5d",
    "sector_ret_20d",
    "stock_vs_sector_20d",
    "news_sentiment_signed",  # sentiment x (+1 long / -1 short)
    "catalyst_confirmed",
    "news_contradicts_trade",
)
# The user's hand-picked lean set (chosen a priori, not by looking at returns), plus atr_pct and bias as the
# minimal "what kind of trade is this" context. Used by rl.sizers.train_lean_ppo.
LEAN_FEATURES = (
    "conviction",
    "news_sentiment_signed",
    "catalyst_confirmed",
    "news_contradicts_trade",
    "similar_mean_r",
    "rev_yoy",
    "eps_yoy",
    "gross_margin",
    "net_margin",
    "days_since_filing",
    "has_fundamentals",
    "rev_qoq",
    "eps_qoq",
    "op_margin",
    "gross_margin_chg_yoy",
    "log_market_cap",
    "premarket_rel_volume",
    "dist_sma20",  # fill price vs 20-day average
    "dist_sma50",
    "days_to_earnings_est",
    "vix_prev_close",
    "vix_chg_5d",
    "sector_ret_5d",
    "sector_ret_20d",
    "stock_vs_sector_20d",
    "atr_pct",
    "bias",
)
FUNDAMENTAL_COLS = (
    "rev_yoy", "eps_yoy", "gross_margin", "net_margin", "days_since_filing",
    "rev_qoq", "eps_qoq", "op_margin", "gross_margin_chg_yoy", "log_market_cap",
)
MARKET_COLS = (  # analysis/market_extras.py
    "premarket_rel_volume", "dist_sma20", "dist_sma50", "days_to_earnings_est", "vix_prev_close", "vix_chg_5d",
    "sector_ret_5d", "sector_ret_20d", "stock_vs_sector_20d",
)
NEWS_COLS = ("news_sentiment_signed", "catalyst_confirmed", "news_contradicts_trade")
PORTFOLIO_FEATURES = ("open_positions", "open_dollars", "same_industry_open", "drawdown_dollars")
META_COLS = ("setup_id", "entry_time", "exit_time", "ret_pct")
ET = "America/New_York"
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- feature table
def load_feature_table(src: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read a feature table (DataFrame, .parquet, .csv or .jsonl) and normalize it to the env's columns."""
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        p = Path(src)
        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix == ".csv":
            df = pd.read_csv(p)
        else:
            df = pd.read_json(p, lines=True)

    if "features" in df.columns:  # SimTrade rows: features live in a dict column
        feats = pd.json_normalize(df["features"].map(lambda d: d if isinstance(d, dict) else {}).tolist())
        df = pd.concat([df.drop(columns="features").reset_index(drop=True), feats], axis=1)
        df = df.loc[:, ~df.columns.duplicated(keep="last")]
    if "filled" in df.columns:
        df = df[df["filled"].astype(bool)]
    if "earnings_within_hold" not in df.columns:
        if "flag_earnings_within_hold" in df.columns:
            df["earnings_within_hold"] = df["flag_earnings_within_hold"]
        elif "flags" in df.columns:
            df["earnings_within_hold"] = df["flags"].map(
                lambda fl: float("earnings_within_hold" in (fl if fl is not None else [])))
    if "bias" in df.columns and not pd.api.types.is_numeric_dtype(df["bias"]):
        df["bias"] = df["bias"].map({"long": 1.0, "short": -1.0})
    if "ret_pct" not in df.columns and "r_multiple" in df.columns:
        df["ret_pct"] = df["r_multiple"] * settings.sl_pct
    if "tweet_stop_dist_pct" in df.columns:
        df["tweet_stop_dist_pct"] = df["tweet_stop_dist_pct"].fillna(0.0)

    df = _join_extras(df)
    missing = [c for c in (*META_COLS, *TABLE_FEATURES) if c not in df.columns]
    if missing:
        raise ValueError(f"feature table is missing columns: {missing}")

    df = df.dropna(subset=["ret_pct", "entry_time", "exit_time"]).copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    if "r_multiple" not in df.columns:
        df["r_multiple"] = df["ret_pct"] / settings.sl_pct
    if "trade_date" not in df.columns:
        df["trade_date"] = df["entry_time"].dt.tz_convert(ET).dt.date
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    if "industry" not in df.columns:  # no industry data: fall back to "same ticker"
        df["industry"] = df["ticker"] if "ticker" in df.columns else "UNKNOWN"
    df["industry"] = df["industry"].fillna("UNKNOWN").astype(str)
    for c in TABLE_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.sort_values("entry_time", kind="stable").reset_index(drop=True)


def _join_extras(df: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Add fundamentals / news-sentiment columns from data/*.jsonl by setup_id when the table lacks them.
    No filing (ETFs, new listings) -> 0 with has_fundamentals = 0; no headlines -> neutral 0 / False."""
    sources = (("fundamentals.jsonl", FUNDAMENTAL_COLS), ("news_sentiment.jsonl", NEWS_COLS),
               ("market_extras.jsonl", MARKET_COLS))
    for name, cols in sources:
        if all(c in df.columns for c in cols) or "setup_id" not in df.columns:
            continue
        p = data_dir / name
        if not p.exists():
            raise ValueError(f"feature table lacks {cols} and {p} does not exist")
        extra = pd.read_json(p, lines=True).drop_duplicates("setup_id", keep="last")
        extra = extra[["setup_id", *[c for c in cols if c in extra.columns]]]
        df = df.drop(columns=[c for c in cols if c in df.columns]).merge(extra, on="setup_id", how="left")
        for c in cols:  # an older file without a newer field: treat the field as missing everywhere
            if c not in df.columns:
                log.warning("%s has no %s column; filled as missing", name, c)
                df[c] = np.nan
        if (n := df[list(cols)].isna().all(axis=1).sum()):
            log.warning("%s: %d of %d setups have no data; filled as neutral", name, n, len(df))
    if "has_fundamentals" not in df.columns:
        df["has_fundamentals"] = df["days_since_filing"].notna().astype(float)
    for c in FUNDAMENTAL_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # ratios on a tiny base explode (EPS 0.01 -> 0.50 = +4900%; net margin -285x for pre-revenue biotech)
    for c in ("rev_yoy", "eps_yoy", "gross_margin", "net_margin", "rev_qoq", "eps_qoq", "op_margin",
              "gross_margin_chg_yoy"):
        df[c] = df[c].clip(-2.0, 2.0)
    df["days_since_filing"] = df["days_since_filing"].clip(upper=365.0)
    # ratios: missing -> 0 (with has_fundamentals = 0). log_market_cap (~23..29) stays NaN, so the scaler
    # fills it with the train mean instead of a nonsense $1 company.
    ratio_cols = [c for c in FUNDAMENTAL_COLS if c != "log_market_cap"]
    df[ratio_cols] = df[ratio_cols].fillna(0.0)
    # market extras: missing stays NaN (the scaler fills the train mean); tame the long right tails
    for c in MARKET_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["premarket_rel_volume"] = df["premarket_rel_volume"].clip(upper=1.0)
    for c in ("dist_sma20", "dist_sma50", "stock_vs_sector_20d"):
        df[c] = df[c].clip(-1.0, 2.0)
    for c in NEWS_COLS:  # bools arrive as object dtype once the merge leaves NaNs
        df[c] = df[c].map(lambda v: float(v) if isinstance(v, (bool, int, float)) else np.nan).fillna(0.0)
    return df


_RAW = {
    "earnings_within_hold", "bias", "conviction", "tweeter_win_rate_last20",
    "has_fundamentals", "news_sentiment_signed", "catalyst_confirmed", "news_contradicts_trade",
}  # already bounded
_COUNT_CAP = {"similar_count": 20.0}  # scaled to [0, 1] by a fixed cap


@dataclass
class FeatureScaler:
    """Normalization fitted on the TRAIN table only, then reused unchanged on test tables."""

    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame, cols=TABLE_FEATURES) -> FeatureScaler:
        mean = {c: float(np.nan_to_num(df[c].mean())) for c in cols}
        std = {c: float(df[c].std()) if df[c].std() > 1e-8 else 1.0 for c in cols}
        return cls(mean, std)

    def transform(self, df: pd.DataFrame, cols=TABLE_FEATURES) -> np.ndarray:
        out = np.empty((len(df), len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            x = df[c].to_numpy(dtype=float)
            x = np.where(np.isnan(x), self.mean[c], x)  # missing -> train mean
            if c in _RAW:
                pass
            elif c in _COUNT_CAP:
                x = np.minimum(x, _COUNT_CAP[c]) / _COUNT_CAP[c]
            else:
                x = np.clip((x - self.mean[c]) / self.std[c], -5.0, 5.0)
            out[:, j] = x
        return out

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: dict) -> FeatureScaler:
        return cls(dict(d["mean"]), dict(d["std"]))


@dataclass
class _Position:
    exit_ns: int
    industry: str
    dollars: float
    pnl_dollars: float  # booked at exit


class Portfolio:
    """Point-in-time dollar book. P&L is booked at exit; nothing about a trade is visible before it exits."""

    def __init__(self) -> None:
        self.pnl = 0.0  # booked dollar P&L
        self.peak = 0.0
        self.open: list[_Position] = []

    def advance_to(self, t_ns: int) -> None:
        """Book every position that exited strictly before t (a same-minute exit is not yet known)."""
        for p in sorted((p for p in self.open if p.exit_ns < t_ns), key=lambda p: p.exit_ns):
            self.pnl += p.pnl_dollars
            self.peak = max(self.peak, self.pnl)
        self.open = [p for p in self.open if p.exit_ns >= t_ns]

    @property
    def open_dollars(self) -> float:
        return sum(p.dollars for p in self.open)

    @property
    def drawdown_dollars(self) -> float:
        return self.peak - self.pnl

    def same_industry(self, industry: str) -> int:
        return sum(p.industry == industry for p in self.open)


# --------------------------------------------------------------------------- env
class SizingEnv(gym.Env):
    """Discrete(len(SIZE_MULTS)) size multiplier per filled trade. Episode = `episode_days` consecutive trading
    days from a random start (or the whole table in order when episode_days is None, for evaluation)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        table: str | Path | pd.DataFrame,
        scaler: FeatureScaler | None = None,
        episode_days: int | None = 20,
        feature_cols: tuple[str, ...] = TABLE_FEATURES,
    ) -> None:
        super().__init__()
        self.df = load_feature_table(table)
        if self.df.empty:
            raise ValueError("feature table has no filled trades")
        self.feature_cols = feature_cols
        self.scaler = scaler or FeatureScaler.fit(self.df, feature_cols)
        self.X = self.scaler.transform(self.df, feature_cols)
        self.entry_ns = self.df["entry_time"].astype("int64").to_numpy()
        self.exit_ns = self.df["exit_time"].astype("int64").to_numpy()
        self.ret = self.df["ret_pct"].to_numpy(dtype=float)
        self.r = self.df["r_multiple"].to_numpy(dtype=float)
        self.industry = self.df["industry"].to_numpy()
        self.trade_date = self.df["trade_date"].to_numpy()
        self.days = sorted(set(self.trade_date))
        day_index = {d: i for i, d in enumerate(self.days)}
        self.day_idx = np.array([day_index[d] for d in self.trade_date])
        self.episode_days = episode_days

        n_obs = len(feature_cols) + len(PORTFOLIO_FEATURES)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(SIZE_MULTS))
        self._lo = self._hi = self._i = 0
        self.book = Portfolio()

    # -- helpers
    def _portfolio_obs(self, i: int) -> np.ndarray:
        b = self.book
        return np.clip(np.array(
            [len(b.open), b.open_dollars / 1000.0, b.same_industry(self.industry[i]), b.drawdown_dollars / 1000.0],
            dtype=np.float32), -10.0, 10.0)

    def _obs(self, i: int) -> np.ndarray:
        self.book.advance_to(self.entry_ns[i])
        return np.concatenate([self.X[i], self._portfolio_obs(i)])

    # -- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        n_days = len(self.days)
        if self.episode_days is None or self.episode_days >= n_days:
            d0, d1 = 0, n_days
        else:
            d0 = options.get("start_day")
            if d0 is None:
                d0 = int(self.np_random.integers(0, n_days - self.episode_days + 1))
            d1 = d0 + self.episode_days
        self._lo = int(np.searchsorted(self.day_idx, d0, side="left"))
        self._hi = int(np.searchsorted(self.day_idx, d1, side="left"))
        self._i = self._lo
        self.book = Portfolio()
        return self._obs(self._i), {"start_day": d0, "n_trades": self._hi - self._lo}

    def step(self, action: int):
        i, b = self._i, self.book
        mult = SIZE_MULTS[int(action)]
        dollars = mult * BASE_DOLLARS
        pnl_dollars = dollars * self.ret[i]

        # Reward from the known outcome: dollar P&L of this trade, minus a penalty for the increase in running
        # dollar drawdown it would cause if booked now (so a loss costs 1.5x what an equal gain earns).
        dd_after = max(b.peak, b.pnl + pnl_dollars) - (b.pnl + pnl_dollars)
        reward = REWARD_SCALE * (pnl_dollars - DD_PENALTY * max(0.0, dd_after - b.drawdown_dollars))

        if mult > 0:
            b.open.append(_Position(int(self.exit_ns[i]), self.industry[i], dollars, pnl_dollars))
        info = {
            "setup_id": self.df.at[i, "setup_id"],
            "trade_date": self.trade_date[i],
            "mult": mult,
            "dollars": dollars,
            "pnl_dollars": pnl_dollars,
            "ret_pct": float(self.ret[i]),
            "r_multiple": float(self.r[i]),
        }

        self._i += 1
        terminated = truncated = False
        if self._i >= len(self.df):
            terminated = True  # no more data at all
            obs = np.concatenate([self.X[i], self._portfolio_obs(i)])
        else:
            truncated = self._i >= self._hi  # window ended; the next trade's obs lets PPO bootstrap
            obs = self._obs(self._i)
        return obs, float(reward), terminated, truncated, info
