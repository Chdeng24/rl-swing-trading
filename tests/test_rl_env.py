import numpy as np
import pandas as pd
import pytest

from rl.env import (
    BASELINE_ACTION,
    PORTFOLIO_FEATURES,
    SIZE_MULTS,
    TABLE_FEATURES,
    SizingEnv,
    load_feature_table,
)

A_1X, A_2X = BASELINE_ACTION, SIZE_MULTS.index(2.0)


def ts(day: str, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}", tz="America/New_York")


def table(trades: list[tuple]) -> pd.DataFrame:
    """trades: (entry_ts, exit_ts, ret_pct[, industry]). Only the section 10 columns, nothing else."""
    rows = []
    for k, t in enumerate(trades):
        rows.append(
            {
                "setup_id": f"s{k}",
                "entry_time": t[0],
                "exit_time": t[1],
                "ret_pct": t[2],
                **({"industry": t[3]} if len(t) > 3 else {}),
                **{c: 0.5 for c in TABLE_FEATURES},
            }
        )
    return pd.DataFrame(rows)


def roll(env: SizingEnv, actions) -> list[tuple]:
    obs, _ = env.reset(seed=0)
    out = []
    for a in actions:
        nxt, r, te, tr, info = env.step(a)
        out.append((obs, r, info))
        obs = nxt
        if te or tr:
            break
    return out


def test_loads_minimal_section10_table_and_obs_shape():
    env = SizingEnv(table([(ts("2026-10-19", "09:45"), ts("2026-10-19", "11:00"), 0.009)]))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(TABLE_FEATURES) + len(PORTFOLIO_FEATURES),)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.n == 5


def test_flag_alias_and_missing_columns():
    base = table([(ts("2026-10-19", "09:45"), ts("2026-10-19", "11:00"), 0.009)])
    alias = base.drop(columns="earnings_within_hold", errors="ignore").assign(flags=[["earnings_within_hold"]], bias="short")
    df = load_feature_table(alias)
    assert df.loc[0, "earnings_within_hold"] == 1.0 and df.loc[0, "bias"] == -1.0
    with pytest.raises(ValueError, match="missing"):
        load_feature_table(base.drop(columns="conviction"))


def test_unfilled_rows_dropped_and_r_multiple_derived():
    base = table([(ts("2026-10-19", "09:45"), ts("2026-10-19", "11:00"), 0.009)])
    rows = pd.concat([base, base.assign(setup_id="unfilled", entry_time=None, exit_time=None, ret_pct=None)])
    df = load_feature_table(rows)
    assert list(df["setup_id"]) == ["s0"]
    assert df.loc[0, "r_multiple"] == pytest.approx(0.009 / 0.05)


def test_unlimited_bankroll_no_caps_dollar_reward():
    d = "2026-10-19"
    # 8 overlapping trades, more than any old position cap; every one is sized exactly as asked.
    trades = [(ts(d, f"09:{40 + k}"), ts(d, "15:00"), 0.009) for k in range(8)]
    steps = roll(SizingEnv(table(trades)), [A_2X] * 8)
    infos = [i for _, _, i in steps]
    assert [i["mult"] for i in infos] == [2.0] * 8
    assert [i["dollars"] for i in infos] == [200.0] * 8
    assert infos[0]["pnl_dollars"] == pytest.approx(200 * 0.009)
    assert steps[0][1] == pytest.approx(200 * 0.009 / 100)  # a gain adds no drawdown
    open_n = PORTFOLIO_FEATURES.index("open_positions") + len(TABLE_FEATURES)
    open_d = PORTFOLIO_FEATURES.index("open_dollars") + len(TABLE_FEATURES)
    assert steps[7][0][open_n] == 7 and steps[7][0][open_d] == pytest.approx(1.4)


def test_loss_reward_includes_drawdown_penalty():
    d = "2026-10-19"
    steps = roll(SizingEnv(table([(ts(d, "09:40"), ts(d, "10:00"), -0.051)])), [A_1X])
    pnl = 100 * -0.051
    assert steps[0][1] == pytest.approx((pnl - 0.5 * -pnl) / 100)


def test_zero_size_trade_earns_nothing():
    d = "2026-10-19"
    steps = roll(SizingEnv(table([(ts(d, "09:40"), ts(d, "10:00"), -0.051)])), [SIZE_MULTS.index(0.0)])
    assert steps[0][1] == 0.0 and steps[0][2]["dollars"] == 0.0


def test_no_lookahead_exit_not_visible_until_it_happens():
    d = "2026-10-19"
    trades = [
        (ts(d, "09:40"), ts(d, "12:00"), -0.051),  # loses, but only at 12:00
        (ts(d, "11:00"), ts(d, "11:30"), 0.009),   # fill before that exit: must not see the loss
        (ts(d, "12:00"), ts(d, "13:00"), 0.009),   # same minute as the exit: still not known
        (ts(d, "12:01"), ts(d, "13:00"), 0.009),   # after the exit: loss is booked
    ]
    steps = roll(SizingEnv(table(trades)), [A_1X] * 4)
    open_d = PORTFOLIO_FEATURES.index("open_dollars") + len(TABLE_FEATURES)
    dd = PORTFOLIO_FEATURES.index("drawdown_dollars") + len(TABLE_FEATURES)
    assert steps[1][0][open_d] == pytest.approx(0.1)
    assert steps[1][0][dd] == 0.0
    assert steps[2][0][dd] == 0.0
    assert steps[3][0][dd] == pytest.approx(0.0051)  # +$0.90 booked at 11:30, then -$5.10 at 12:00; in $1,000s


def test_episode_window_is_20_trading_days():
    days = pd.bdate_range("2026-01-05", periods=60)
    trades = [(ts(str(d.date()), "10:00"), ts(str(d.date()), "11:00"), 0.009) for d in days]
    env = SizingEnv(table(trades), episode_days=20)
    env.reset(seed=0, options={"start_day": 10})
    seen, done = [], False
    while not done:
        _, _, te, tr, info = env.step(A_1X)
        seen.append(info["trade_date"])
        done = te or tr
    assert tr and not te
    assert seen == [d.date() for d in days[10:30]]


def test_join_extras_fills_missing(tmp_path):
    from rl.env import _join_extras

    (tmp_path / "fundamentals.jsonl").write_text(
        '{"setup_id": "a", "rev_yoy": 50.0, "eps_yoy": 0.1, "gross_margin": null, "net_margin": 0.2, "days_since_filing": 30}\n'
        '{"setup_id": "b", "rev_yoy": null, "eps_yoy": null, "gross_margin": null, "net_margin": null, "days_since_filing": null}\n'
    )
    (tmp_path / "news_sentiment.jsonl").write_text(
        '{"setup_id": "a", "news_sentiment_signed": -0.5, "catalyst_confirmed": true, "news_contradicts_trade": false}\n'
    )
    (tmp_path / "market_extras.jsonl").write_text('{"setup_id": "a", "dist_sma20": 5.0, "vix_prev_close": 20.0}\n')
    df = _join_extras(pd.DataFrame({"setup_id": ["a", "b", "c"]}), tmp_path).set_index("setup_id")
    assert df.loc["a", "dist_sma20"] == 2.0 and np.isnan(df.loc["b", "vix_prev_close"])  # clipped; NaN kept
    assert df.loc["a", "rev_yoy"] == 2.0  # clipped
    assert df.loc["a", "has_fundamentals"] == 1.0 and df.loc["b", "has_fundamentals"] == 0.0
    assert df.loc["b", "eps_yoy"] == 0.0 and df.loc["a", "gross_margin"] == 0.0
    assert df.loc["a", "catalyst_confirmed"] == 1.0 and df.loc["c", "news_sentiment_signed"] == 0.0


def test_lean_and_ridge_sizers_replay_on_full_obs():
    from rl.env import LEAN_FEATURES, SIZE_MULTS
    from rl.sizers import fit_ridge, train_lean_ppo
    from rl.synthetic import make_synthetic

    df = load_feature_table(make_synthetic(60, seed=0))
    env = SizingEnv(df, episode_days=None)
    obs, _ = env.reset(seed=0)
    ridge = fit_ridge(df)
    lean = train_lean_ppo(df, seed=0, steps=2048)
    assert 0 <= ridge.policy(obs) < len(SIZE_MULTS) and 0 <= lean.policy(obs) < len(SIZE_MULTS)
    assert lean.agent.action_probs(obs[lean._idx]).shape == (len(SIZE_MULTS),)
    assert len(lean._idx) == len(LEAN_FEATURES) + len(PORTFOLIO_FEATURES)
