"""Build data/features.parquet: one row per filled trade with the 18 section 10 features, point-in-time.

    python -m eval.features [--similar auto|db|ticker] [--test-frac 0.2 | --train-posts N]

Sources: data/raw_posts.jsonl (post order -> split), data/setups.jsonl, data/context.jsonl,
data/sim_trades.parquet (arm A simulation; its `features` dict carries the fill-time market features), and
the offline market.pit helpers (daily bars, Finnhub cache, Alpaca news cache) for ret_5d, spy_ret_5d, EPS
surprise, analyst change and news count. No network and no LLM calls.

Point-in-time rules:
- Market / Finnhub features use as_of = posted_at (strictly earlier data only, enforced by market.pit).
- tweeter_win_rate_last20 uses only trades that exited strictly before the fill.
- similar_mean_r / similar_count use only setups resolved before the setup was posted.
- Split: the oldest (1 - test_frac) of posts (by posted_at) are train, the newest test_frac are test
  (default 0.2: oldest 80% train, newest 20% test). Train trades still open when the first test post appeared
  are purged (their outcome was not knowable at the split).
- Missing raw values are filled with the TRAIN mean (tweet_stop_dist_pct with 0, per SPEC); z_<feature>
  columns use TRAIN-ONLY mean/std. The env's own scaler is also fit on train only.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import DATA_DIR, settings
from common.io import read_jsonl
from rl import env as rl_env
from rl.synthetic import recent_win_rate

log = logging.getLogger(__name__)

# SPEC section 10, in table order. Kept here (not imported from rl.env) so the table is defined by the spec.
FEATURES = (
    "atr_pct", "gap_pct", "ret_5d", "rel_volume", "minutes_open_to_fill", "spy_ret_1d", "spy_ret_5d",
    "earnings_within_hold", "last_eps_surprise_pct", "analyst_net_change", "news_count_48h", "bias",
    "setups_in_post", "tweet_stop_dist_pct", "similar_mean_r", "similar_count", "tweeter_win_rate_last20",
    "conviction",
)
CONTEXT_FLAGS = ("earnings_within_hold", "gap_extended", "stale_catalyst", "low_liquidity", "insufficient_history")
# simulator `features` key -> our column
SIM_KEYS = {"atr_pct": "atr_pct", "gap_pct": "gap_pct", "rel_volume": "rel_volume",
            "minutes_open_to_fill": "minutes_open_to_fill", "minutes_from_open_to_fill": "minutes_open_to_fill",
            "spy_return_prior_day": "spy_ret_1d",
            "earnings_within_hold": "earnings_within_hold", "tweet_stop_dist_pct": "tweet_stop_dist_pct"}
# Extra point-in-time inputs from agents/ (keyed by setup_id), requested after SPEC section 10 was written.
# They go into the table, step 0 and the coverage report; the RL observation uses rl.env.TABLE_FEATURES.
FUNDAMENTAL_FEATURES = ("rev_yoy", "eps_yoy", "gross_margin", "net_margin", "days_since_filing", "rev_qoq", "eps_qoq",
                        "op_margin", "gross_margin_chg_yoy", "log_market_cap")
SENTIMENT_FEATURES = ("news_sentiment_signed", "catalyst_confirmed", "news_contradicts_trade", "sentiment_news_count")
MARKET_EXTRA_FEATURES = ("premarket_rel_volume", "dist_sma20", "dist_sma50", "days_to_earnings_est", "vix_prev_close",
                         "vix_chg_5d", "sector_ret_5d", "sector_ret_20d", "stock_vs_sector_20d")
EXTRA_FEATURES = (*FUNDAMENTAL_FEATURES, *SENTIMENT_FEATURES, *MARKET_EXTRA_FEATURES)
EXTRA_FILES = {"fundamentals.jsonl": FUNDAMENTAL_FEATURES, "news_sentiment.jsonl": SENTIMENT_FEATURES,
               "market_extras.jsonl": MARKET_EXTRA_FEATURES}
PIT_FEATURES = ("ret_5d", "spy_ret_5d", "last_eps_surprise_pct", "analyst_net_change", "news_count_48h")
SIMILAR_K = 10
NEWS_MAX = 1000
EPS_CLIP = 2.0


# --------------------------------------------------------------------------- loaders
def load_sim_trades(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.DataFrame(list(read_jsonl(path)))
    if df.empty:
        return df
    df["features"] = df["features"].map(lambda f: json.loads(f) if isinstance(f, str) else (f or {}))
    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def load_jsonl_frame(path: str | Path) -> pd.DataFrame:
    return pd.DataFrame(list(read_jsonl(path)))


# --------------------------------------------------------------------------- similar-setup stats
def similar_from_ticker(setups: pd.DataFrame, trades: pd.DataFrame, k: int = SIMILAR_K) -> pd.DataFrame:
    """Fallback when pgvector is unavailable: the last k same-ticker trades resolved before the post."""
    done = trades.dropna(subset=["r_multiple"]).sort_values("exit_time")
    rows = []
    for s in setups.itertuples():
        prior = done[(done["ticker"] == s.ticker) & (done["exit_time"] < s.posted_at)].tail(k)
        rows.append({"setup_id": s.setup_id, "similar_count": float(len(prior)),
                     "similar_mean_r": float(prior["r_multiple"].mean()) if len(prior) else np.nan})
    return pd.DataFrame(rows)


def similar_from_db(setups: pd.DataFrame, k: int = SIMILAR_K) -> pd.DataFrame:
    """SPEC section 8 definition: top-k by cosine distance among setups resolved before as_of = posted_at."""
    import psycopg

    sql = """
        SELECT count(*), avg(outcome_r) FROM (
            SELECT v.outcome_r FROM setup_vectors v, setup_vectors q
            WHERE q.setup_id = %(sid)s AND v.setup_id <> q.setup_id
              AND v.resolved_at < %(as_of)s AND v.outcome_r IS NOT NULL
            ORDER BY v.embedding <=> q.embedding LIMIT %(k)s) t
    """
    rows = []
    with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
        for s in setups.itertuples():
            n, mean_r = conn.execute(sql, {"sid": s.setup_id, "as_of": s.posted_at, "k": k}).fetchone()
            rows.append({"setup_id": s.setup_id, "similar_count": float(n or 0),
                         "similar_mean_r": float(mean_r) if mean_r is not None else np.nan})
    return pd.DataFrame(rows)


def _ret_n(ticker: str, as_of, n: int = 5) -> float:
    from market.pit import completed_daily

    c = completed_daily(ticker, as_of)["close"]
    return float(c.iloc[-1] / c.iloc[-n - 1] - 1) if len(c) > n else np.nan


def _eps_surprise(earn: dict) -> float:
    last = earn.get("last_reported") or {}
    a, e = last.get("eps_actual"), last.get("eps_estimate")
    # fraction (0.05 = beat by 5%); clipped because tiny estimates make it explode
    return float(np.clip((a - e) / abs(e), -EPS_CLIP, EPS_CLIP)) if a is not None and e not in (None, 0) else np.nan


def _news_count(ticker: str, as_of, client) -> float:
    """Alpaca headlines in the 48h before as_of (Alpaca, not Finnhub: Finnhub's free tier has no news before
    ~2025-11, which would make this feature jump at the train/test boundary). NaN when that window was never
    cached, so "no data" doesn't look like "0 headlines". Alpaca caps a window at 50 headlines."""
    from datetime import timedelta, timezone

    from market import pit

    end = as_of.astimezone(timezone.utc)
    start = end - timedelta(hours=48)
    if not (pit.ALPACA_NEWS_DIR / f"{ticker}_{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}.json").exists():
        return np.nan  # same cache key as market.pit._alpaca_news
    return float(len(pit.get_news(ticker, as_of, 48, client, max_items=NEWS_MAX, source="alpaca")))


def pit_features(setups: pd.DataFrame) -> pd.DataFrame:
    """ret_5d, spy_ret_5d, last_eps_surprise_pct, analyst_net_change, news_count_48h at as_of = posted_at,
    from local caches only (FinnhubClient(offline=True)). Lookup failures become NaN."""
    from market import pit
    from market.finnhub import FinnhubClient

    client = FinnhubClient(offline=True)
    spy_cache: dict = {}
    rows = []
    for s in setups.itertuples():
        as_of = s.posted_at.to_pydatetime()
        r = {"setup_id": s.setup_id}
        calls = {
            "ret_5d": lambda: _ret_n(s.ticker, as_of),
            "spy_ret_5d": lambda: spy_cache.setdefault((as_of, 5), _ret_n("SPY", as_of)),
            "spy_ret_1d_pit": lambda: spy_cache.setdefault((as_of, 1), _ret_n("SPY", as_of, 1)),
            "last_eps_surprise_pct": lambda: _eps_surprise(pit.get_earnings(s.ticker, as_of, client)),
            "analyst_net_change": lambda: pit.get_analyst_trend(s.ticker, as_of, client).get("change"),
            "news_count_48h": lambda: _news_count(s.ticker, as_of, client),
        }
        for k, f in calls.items():
            try:
                v = f()
                r[k] = np.nan if v is None else float(v)
            except Exception as e:  # missing bars / cache: the feature is NaN, filled with the train mean
                log.debug("%s %s: %s", k, s.setup_id, e)
                r[k] = np.nan
        rows.append(r)
    return pd.DataFrame(rows, columns=["setup_id", *PIT_FEATURES, "spy_ret_1d_pit"])


def sector_lookup(tickers) -> dict[str, str]:
    """Finnhub industry from the local cache; falls back to the ticker itself (=> "same ticker")."""
    out = {t: t for t in tickers}
    try:
        from market.finnhub import FinnhubClient
        from market.pit import get_sector

        client = FinnhubClient(offline=True)
        for t in tickers:
            try:
                out[t] = get_sector(t, client) or t
            except Exception:
                pass
    except Exception as e:
        log.warning("sector lookup unavailable (%s); using ticker as sector", e)
    return out


# --------------------------------------------------------------------------- build
CONTEXT_VERSION = "v2"


def _avg_v2(frame: pd.DataFrame, col: str, f=float) -> float | None:
    """Mean of f(col) over rows of the final prompt version (all rows if the version isn't recorded); None if
    the field is missing, so the report prints n/a rather than an estimate."""
    if frame is None or col not in frame or frame.empty:
        return None
    if "prompt_version" in frame:
        frame = frame[frame["prompt_version"].astype(str) == CONTEXT_VERSION]
    v = pd.to_numeric(frame[col].map(f), errors="coerce").dropna()
    return float(v.mean()) if len(v) else None


def n_train_from_frac(n_posts: int, test_frac: float) -> int:
    return int(round(n_posts * (1 - test_frac)))


def build_features(
    posts: pd.DataFrame,
    setups: pd.DataFrame,
    contexts: pd.DataFrame,
    sims: pd.DataFrame,
    n_train_posts: int | None = None,
    similar: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame] | None = None,
    sectors: dict[str, str] | None = None,
    market: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    test_frac: float = 0.2,
    extras: list[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Returns (feature table, funnel stats). `market=None` skips the pit lookups (those features -> train
    mean); pass `pit_features` for real data. `n_train_posts` overrides `test_frac`."""
    posts = posts.assign(posted_at=pd.to_datetime(posts["posted_at"], utc=True)).sort_values("posted_at", kind="stable")
    n_train_posts = n_train_from_frac(len(posts), test_frac) if n_train_posts is None else n_train_posts
    post_rank = {str(p): i + 1 for i, p in enumerate(posts["post_id"].astype(str))}
    setups = setups.assign(posted_at=pd.to_datetime(setups["posted_at"], utc=True),
                           trade_date=pd.to_datetime(setups["trade_date"]).dt.date,
                           post_id=setups["post_id"].astype(str))
    if "bias" not in setups:
        setups["bias"] = "long"
    per_post = setups.groupby("post_id")["setup_id"].transform("count").astype(float)
    if "setups_in_post" in setups:  # 0 = field not filled in by the parser -> count the post's setups
        sip = pd.to_numeric(setups["setups_in_post"], errors="coerce").fillna(0)
        per_post = per_post.where(sip <= 0, sip)
    setups["setups_in_post"] = per_post
    if "r_multiple" not in sims:
        sims = sims.assign(r_multiple=np.nan)
    if "ret_pct" not in sims:
        sims = sims.assign(ret_pct=np.nan)
    resolved = sims["filled"].astype(bool) & (sims["r_multiple"].notna() | sims["ret_pct"].notna())
    filled = sims[resolved].copy()
    filled = filled.merge(setups[["setup_id", "post_id", "posted_at", "ticker", "bias", "setups_in_post"]],
                          on="setup_id", how="inner")
    # signed return after costs, as a fraction; derive whichever of ret_pct / r_multiple is missing
    filled["ret_pct"] = filled["ret_pct"].fillna(filled["r_multiple"] * settings.sl_pct).astype(float)
    filled["r_multiple"] = filled["r_multiple"].fillna(filled["ret_pct"] / settings.sl_pct).astype(float)
    filled["bias"] = np.where(filled["bias"].astype(str).str.lower() == "short", -1.0, 1.0)

    # fill-time market features from the simulator
    feats = pd.DataFrame(filled["features"].tolist(), index=filled.index)
    top = {c: pd.to_numeric(filled[c], errors="coerce") for c in SIM_KEYS.values() if c in filled}  # SimTrade fields
    for col in set(SIM_KEYS.values()):
        filled[col] = top.get(col, np.nan)
    for key, col in SIM_KEYS.items():  # the features dict wins; SimTrade top-level fields fill gaps
        if key in feats:
            filled[col] = pd.to_numeric(feats[key], errors="coerce").fillna(filled[col])
    filled["tweet_stop_dist_pct"] = filled["tweet_stop_dist_pct"].fillna(0.0)

    # context agent: conviction + flag bits (flag_<name>; B reads flag_earnings_within_hold)
    ctx = contexts.copy()
    for f in CONTEXT_FLAGS:
        ctx[f"flag_{f}"] = ctx["flags"].map(lambda fl, f=f: float(f in (list(fl) if fl is not None else [])))
    flag_cols = [f"flag_{f}" for f in CONTEXT_FLAGS]
    n_before_ctx = len(filled)
    filled = filled.merge(ctx[["setup_id", "conviction", *flag_cols]], on="setup_id", how="inner")
    # Two different earnings signals, deliberately NOT merged: feature #8 `earnings_within_hold` is the
    # simulator's exact-calendar value; arm B's rule reads the agent's broader `flag_earnings_within_hold`.
    filled["earnings_within_hold"] = filled["earnings_within_hold"].astype(float)

    # point-in-time market / fundamentals at posted_at
    pit = market(filled[["setup_id", "ticker", "posted_at"]]) if market is not None else None
    if pit is None or pit.empty:
        pit = pd.DataFrame({"setup_id": filled["setup_id"], **{c: np.nan for c in PIT_FEATURES}})
    filled = filled.merge(pit, on="setup_id", how="left")
    if "spy_ret_1d_pit" in filled:  # simulator didn't record SPY's prior day: same quantity from daily bars
        filled["spy_ret_1d"] = filled["spy_ret_1d"].fillna(filled.pop("spy_ret_1d_pit"))

    # extra point-in-time inputs (fundamentals, news sentiment), already computed as of posted_at by agents/
    extra_cols = []
    for ex in extras or []:
        ex = ex.rename(columns={"news_count": "sentiment_news_count"})
        cols = [c for c in EXTRA_FEATURES if c in ex and c not in filled]
        ex = ex.drop_duplicates("setup_id", keep="last")[["setup_id", *cols]]
        for c in cols:
            ex[c] = pd.to_numeric(ex[c].map(lambda v: float(v) if isinstance(v, bool) else v), errors="coerce")
        filled = filled.merge(ex, on="setup_id", how="left")
        extra_cols += cols

    # similar setups resolved before the post
    sim_stats = (similar or similar_from_ticker)(filled[["setup_id", "ticker", "posted_at"]], filled)
    filled = filled.merge(sim_stats, on="setup_id", how="left")

    filled = filled.sort_values("entry_time", kind="stable").reset_index(drop=True)
    filled["tweeter_win_rate_last20"] = recent_win_rate(filled)
    sectors = sectors or {t: t for t in filled["ticker"].unique()}
    filled["industry"] = filled["ticker"].map(sectors).fillna(filled["ticker"])

    # chronological split by post order, with a purge at the boundary
    filled["post_rank"] = filled["post_id"].map(post_rank)
    filled["split"] = np.where(filled["post_rank"] <= n_train_posts, "train", "test")
    test_posts = posts.iloc[n_train_posts:]
    split_time = test_posts["posted_at"].iloc[0] if len(test_posts) else None
    if split_time is not None:
        purge = (filled["split"] == "train") & (filled["exit_time"] >= split_time)
        filled.loc[purge, "split"] = "purged"

    # Extras follow rl.env's own rule so the table and the env agree: no filing -> 0 with has_fundamentals = 0
    # (ratios clipped), no headlines -> neutral 0. Coverage is counted before that fill.
    missing = {c: int(filled[c].isna().sum()) for c in extra_cols}
    if extra_cols and hasattr(rl_env, "_join_extras"):
        filled = rl_env._join_extras(filled)
        extra_cols += [c for c in ("has_fundamentals",) if c in filled and c not in extra_cols]
        missing.setdefault("has_fundamentals", 0)

    # train-only fill (SPEC features and anything the env rule didn't fill) and z-scores
    train = filled[filled["split"] == "train"]
    stats = {}
    for c in (*FEATURES, *extra_cols):
        x = filled[c].astype(float)
        mu = float(train[c].astype(float).mean()) if len(train) else np.nan
        mu = mu if np.isfinite(mu) else 0.0
        missing.setdefault(c, int(x.isna().sum()))
        x = x.fillna(mu)
        sd = float(x[filled["split"] == "train"].std()) if len(train) > 1 else 1.0
        sd = sd if np.isfinite(sd) and sd > 1e-12 else 1.0
        filled[c] = x
        filled[f"z_{c}"] = (x - mu) / sd
        stats[c] = {"mean": mu, "std": sd}

    keep = ["setup_id", "post_id", "post_rank", "posted_at", "ticker", "industry", "trade_date", "entry_time",
            "exit_time", "exit_reason", "gap_fill", "ret_pct", "r_multiple", "split", *FEATURES, *flag_cols,
            *extra_cols, *[f"z_{c}" for c in (*FEATURES, *extra_cols)]]
    out = filled[[c for c in keep if c in filled.columns]]
    funnel = {
        "posts": int(len(posts)),
        "train_posts": int(min(n_train_posts, len(posts))),
        "test_posts": int(max(len(posts) - n_train_posts, 0)),
        "setups": int(len(setups)),
        "simulated": int(len(sims)),
        "filled": int(n_before_ctx),
        "filled_with_context": int(len(out)),
        "train": int((out["split"] == "train").sum()),
        "purged": int((out["split"] == "purged").sum()),
        "test": int((out["split"] == "test").sum()),
        "split_time": str(split_time),
        "context_prompt_versions": (contexts["prompt_version"].fillna("unknown").value_counts().to_dict()
                                    if "prompt_version" in contexts else {}),
        "context_avg_tools_called": _avg_v2(contexts, "tools_called", lambda t: len(t) if t is not None else np.nan),
        "missing_filled_with_train_mean": missing,
        "coverage_pct": {c: round(100 * (1 - missing[c] / max(len(out), 1)), 1) for c in (*FEATURES, *extra_cols)},
        "extra_features": extra_cols,
        "z_stats": stats,
    }
    return out, funnel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "features.parquet")
    ap.add_argument("--test-frac", type=float, default=0.2, help="newest fraction of posts held out as test")
    ap.add_argument("--train-posts", type=int, default=None, help="overrides --test-frac")
    ap.add_argument("--no-pit", action="store_true", help="skip market.pit lookups (features -> train mean)")
    ap.add_argument("--similar", choices=["auto", "db", "ticker"], default="auto")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    posts = load_jsonl_frame(a.data / "raw_posts.jsonl")
    setups = load_jsonl_frame(a.data / "setups.jsonl")
    contexts = load_jsonl_frame(a.data / "context.jsonl")
    sim_path = a.data / "sim_trades.parquet"
    sims = load_sim_trades(sim_path if sim_path.exists() else a.data / "sim_trades.jsonl")

    similar, source = None, "ticker"
    if a.similar in ("auto", "db"):
        try:
            similar_from_db(setups.head(1).assign(posted_at=pd.to_datetime(setups["posted_at"].head(1), utc=True)))
            similar, source = (lambda s, _t: similar_from_db(s)), "pgvector"
        except Exception as e:
            if a.similar == "db":
                raise
            log.warning("pgvector unavailable (%s); similar stats from same-ticker history", e)

    sectors = sector_lookup(sorted(setups["ticker"].unique()))
    extras = []
    for name in EXTRA_FILES:
        if (a.data / name).exists():
            extras.append(load_jsonl_frame(a.data / name))
        else:
            log.warning("%s not found; its features are left out", name)
    df, funnel = build_features(posts, setups, contexts, sims, a.train_posts, similar, sectors,
                                market=None if a.no_pit else pit_features, test_frac=a.test_frac, extras=extras)
    funnel["similar_source"] = source
    funnel["context_models"] = {}
    models = a.data / "context_models.jsonl"
    funnel["context_avg_llm_calls"] = _avg_v2(load_jsonl_frame(models), "llm_calls") if models.exists() else None
    if models.exists():  # which LLMs scored the final context rows (a row can use more than one)
        m = load_jsonl_frame(models)
        if "prompt_version" in m:
            m = m[m["prompt_version"].astype(str) == CONTEXT_VERSION]
        if "models" in m:
            funnel["context_models"] = m["models"].explode().dropna().value_counts().to_dict()
        if not funnel.get("context_prompt_versions") and "prompt_version" in load_jsonl_frame(models):
            # context.jsonl doesn't carry the version; count it over the context rows from the models log
            mv = load_jsonl_frame(models).drop_duplicates("setup_id", keep="last")
            mv = mv[mv["setup_id"].isin(contexts["setup_id"])]
            funnel["context_prompt_versions"] = mv["prompt_version"].fillna("unknown").value_counts().to_dict()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    a.out.with_name("features_meta.json").write_text(json.dumps(funnel, indent=2, default=str))
    print(json.dumps({k: v for k, v in funnel.items() if k != "z_stats"}, indent=2))
    print(f"wrote {a.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
