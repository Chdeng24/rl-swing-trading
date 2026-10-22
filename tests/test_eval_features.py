import numpy as np
import pandas as pd
import pytest

from common.config import FIXTURES_DIR
from eval.features import FEATURES, build_features, load_jsonl_frame, load_sim_trades, similar_from_ticker
from rl.env import SizingEnv


@pytest.fixture(scope="module")
def fixture_frames():
    return (load_jsonl_frame(FIXTURES_DIR / "raw_posts.jsonl"), load_jsonl_frame(FIXTURES_DIR / "setups.jsonl"),
            load_jsonl_frame(FIXTURES_DIR / "context.jsonl"), load_sim_trades(FIXTURES_DIR / "sim_trades.parquet"))


def test_builds_from_fixtures_and_plugs_into_env(fixture_frames):
    df, funnel = build_features(*fixture_frames)
    n_filled = int(fixture_frames[3]["filled"].sum())
    assert len(df) == n_filled == funnel["filled_with_context"]
    assert len(FEATURES) == 18 and all(c in df for c in FEATURES) and all(f"z_{c}" in df for c in FEATURES)
    assert df[list(FEATURES)].notna().all().all()  # missing values filled with the train mean
    assert set(df["split"]) == {"train"}  # one post -> rounds to the train side
    assert (df["setups_in_post"] == len(fixture_frames[1])).all()  # all fixture setups share one post
    assert set(df["bias"]) <= {-1.0, 1.0}
    assert np.allclose(df["ret_pct"], df["r_multiple"] * 0.05)
    # the env accepts the table as-is
    obs, _ = SizingEnv(df, episode_days=None).reset(seed=0)
    assert np.isfinite(obs).all()


def test_flags_from_context(fixture_frames):
    df, _ = build_features(*fixture_frames)
    ctx = fixture_frames[2].set_index("setup_id")
    for row in df.itertuples():
        assert row.flag_gap_extended == float("gap_extended" in ctx.loc[row.setup_id, "flags"])
        assert row.conviction == ctx.loc[row.setup_id, "conviction"]


def _toy(n_posts=8, n_train=6):
    """One post per calendar day, one filled trade per post, each held 3 days (so trades overlap the split)."""
    days = pd.date_range("2026-03-02", periods=n_posts)
    posts, setups, ctx, sims = [], [], [], []
    for i, d in enumerate(days):
        pid, sid = f"p{i}", f"p{i}:T{i % 2}"
        posted = pd.Timestamp(d) + pd.Timedelta(hours=12)  # 08:00 ET in UTC-ish
        posts.append({"post_id": pid, "posted_at": posted.tz_localize("UTC")})
        setups.append({"setup_id": sid, "post_id": pid, "posted_at": posted.tz_localize("UTC"), "ticker": f"T{i % 2}",
                       "trade_date": d.date()})
        ctx.append({"setup_id": sid, "conviction": i / n_posts, "flags": []})
        entry = (pd.Timestamp(d) + pd.Timedelta(hours=14)).tz_localize("UTC")
        sims.append({"setup_id": sid, "trade_date": d.date(), "filled": True, "entry_time": entry,
                     "exit_time": entry + pd.Timedelta(days=3), "r_multiple": 0.2 if i % 3 else -1.0,
                     "features": {"atr_pct": 0.03 + i / 100, "tweet_stop_dist_pct": 0.01, "gap_pct": 0.0,
                                  "rel_volume": 1.0, "spy_return_prior_day": 0.001 * i}})
    return pd.DataFrame(posts), pd.DataFrame(setups), pd.DataFrame(ctx), pd.DataFrame(sims), n_train


def test_split_by_post_order_with_purge():
    posts, setups, ctx, sims, n_train = _toy()
    df, funnel = build_features(posts, setups, ctx, sims, n_train_posts=n_train)
    assert build_features(posts, setups, ctx, sims, test_frac=0.25)[1]["train_posts"] == n_train
    by_post = df.set_index("post_id")["split"]
    assert by_post["p6"] == by_post["p7"] == "test"
    # p3..p5 exit 3 days later, after p6 is posted -> outcome unknown at the split -> purged
    assert by_post["p0"] == by_post["p1"] == by_post["p2"] == "train"
    assert by_post["p3"] == by_post["p4"] == by_post["p5"] == "purged"
    assert funnel["purged"] == 3


def test_z_scores_use_train_only_stats():
    posts, setups, ctx, sims, n_train = _toy()
    df, funnel = build_features(posts, setups, ctx, sims, n_train_posts=n_train)
    tr = df[df["split"] == "train"]
    assert tr["z_atr_pct"].mean() == pytest.approx(0.0, abs=1e-9)
    assert funnel["z_stats"]["atr_pct"]["mean"] == pytest.approx(tr["atr_pct"].mean())
    assert df.loc[df["split"] == "test", "z_atr_pct"].mean() > 1  # test atr is higher; not re-centred


def test_point_in_time_history_features():
    posts, setups, ctx, sims, n_train = _toy()
    df, _ = build_features(posts, setups, ctx, sims, n_train_posts=n_train)
    df = df.set_index("post_id")
    # 3-day holds: p0 (a loss) has exited before p4's fill, p0+p1 (a win) before p5's
    assert df.loc["p4", "tweeter_win_rate_last20"] == 0.0
    assert df.loc["p5", "tweeter_win_rate_last20"] == 0.5
    assert df.loc["p0", "similar_count"] == 0
    # p7 (ticker T1): same-ticker trades resolved before its post are p1 and p3 (p5 exits after)
    assert df.loc["p7", "similar_count"] == 2
    assert df.loc["p7", "similar_mean_r"] == pytest.approx((0.2 - 1.0) / 2)


def test_similar_from_ticker_excludes_unresolved():
    t = pd.Timestamp("2026-03-02 15:00", tz="UTC")
    trades = pd.DataFrame({"setup_id": ["a", "b"], "ticker": ["X", "X"], "exit_time": [t, t + pd.Timedelta(days=2)],
                           "r_multiple": [0.2, -1.0]})
    q = pd.DataFrame({"setup_id": ["c"], "ticker": ["X"], "posted_at": [t + pd.Timedelta(days=1)]})
    out = similar_from_ticker(q, trades)
    assert out.loc[0, "similar_count"] == 1 and out.loc[0, "similar_mean_r"] == pytest.approx(0.2)
