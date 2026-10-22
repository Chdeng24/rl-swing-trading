from datetime import date

import numpy as np
import pandas as pd
import pytest

from eval.arms import arm_a, arm_b, b_mult, replay
from eval.feature_check import auc, cv_auc, feature_check
from eval.metrics import (arm_metrics, block_bootstrap_indices, daily_pnl, max_dollar_drawdown, peak_dollars_open,
                          roc_diff_ci, sharpe, sharpe_diff_ci)
from rl.synthetic import make_synthetic


def test_sharpe_and_drawdown():
    r = np.array([0.01, -0.01, 0.02, -0.02])
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert max_dollar_drawdown([10.0, -50.0, 20.0]) == pytest.approx(50.0)
    assert max_dollar_drawdown([-5.0, 1.0]) == pytest.approx(5.0)  # from the starting 0
    assert max_dollar_drawdown([1.0, 1.0]) == 0.0
    assert np.isnan(sharpe([0.0, 0.0]))


def test_daily_pnl_booked_on_exit_date_with_zero_days():
    trades = pd.DataFrame({
        "exit_time": [pd.Timestamp("2026-10-20 15:00", tz="America/New_York"),
                      pd.Timestamp("2026-10-20 15:30", tz="America/New_York"),
                      pd.Timestamp("2026-10-22 10:00", tz="America/New_York")],
        "pnl": [0.5, -0.25, 1.0],
    })
    d = daily_pnl(trades, date(2026, 10, 19), date(2026, 10, 21))
    assert list(d.index) == [date(2026, 10, d_) for d_ in (19, 20, 21, 22)]  # extends to the last exit
    assert d.tolist() == pytest.approx([0.0, 0.25, 0.0, 1.0])


def test_peak_open_and_arm_metrics():
    t = lambda h: pd.Timestamp(f"2026-10-20 {h}", tz="America/New_York")  # noqa: E731
    trades = pd.DataFrame({"entry_time": [t("10:00"), t("11:00"), t("12:00")],
                           "exit_time": [t("11:00"), t("13:00"), t("14:00")],
                           "mult": [1.0, 2.0, 0.0], "ret_pct": [0.01, -0.05, 0.01]})
    trades["dollars"] = trades["mult"] * 100
    trades["pnl"] = trades["dollars"] * trades["ret_pct"]
    assert peak_dollars_open(trades) == 200.0  # first exits exactly as second enters; third is 0x
    m = arm_metrics(trades, daily_pnl(trades, date(2026, 10, 20), date(2026, 10, 20)))
    assert m["total_pnl"] == pytest.approx(1.0 - 10.0)
    assert m["roc_pct"] == pytest.approx(100 * -9.0 / 300.0)
    assert m["trades"] == 2 and m["candidates"] == 3 and m["win_rate"] == 0.5
    assert m["avg_mult"] == pytest.approx(1.0)


def test_roc_diff_ci_point_and_identity():
    rng = np.random.default_rng(0)
    pnl, dep = pd.Series(rng.normal(1, 5, 100)), pd.Series(np.full(100, 100.0))
    ci = roc_diff_ci(pnl, dep, pnl, dep, n_boot=200)
    assert ci["diff"] == 0 and ci["lo"] == 0 and ci["hi"] == 0
    ci = roc_diff_ci(pnl + 2, dep, pnl, dep, n_boot=200)
    assert ci["diff"] == pytest.approx(2.0) and ci["lo"] > 0


def test_block_bootstrap_shapes_and_blocks():
    idx = block_bootstrap_indices(23, block=5, n_boot=10, seed=1)
    assert idx.shape == (10, 23)
    assert ((np.diff(idx[:, :5], axis=1) % 23) == 1).all()  # first block is consecutive (circular)


def test_sharpe_diff_ci_identical_series_is_zero_and_clear_edge_excludes_zero():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 0.01, 300))
    ci = sharpe_diff_ci(a, a, n_boot=500)
    assert ci["diff"] == 0 and ci["lo"] == 0 and ci["hi"] == 0
    better = a + 0.003
    ci = sharpe_diff_ci(better, a, n_boot=500)
    assert ci["lo"] > 0


def test_auc_basics():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1, 0, 1], [1, 1, 1, 1]) == 0.5


def test_cv_auc_finds_planted_signal_and_not_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    y = (X[:, 0] + rng.normal(0, 0.7, 600) > 0).astype(float)
    assert cv_auc(X, y)[0] > 0.8
    assert abs(cv_auc(X[:, 1:], y)[0] - 0.5) < 0.08


def test_feature_check_on_synthetic_ranks_conviction_first():
    df = make_synthetic(300, seed=0)
    fc = feature_check(df, ["conviction", "atr_pct", "gap_pct", "rel_volume"], n_perm=20)
    assert fc["correlations"].loc[0, "feature"] == "conviction"
    assert fc["cv_auc"] > 0.55 and fc["perm_p"] < 0.1


def _syn(days, seed):
    df = make_synthetic(days, seed=seed)
    df["flag_earnings_within_hold"] = df["earnings_within_hold"]
    return df


def test_arms_share_trades_and_b_sizes_to_zero():
    df = _syn(60, 2)
    a, b = arm_a(df), arm_b(df)
    assert list(a["setup_id"]) == list(b["setup_id"])  # nothing skipped: same trades, same outcomes
    assert (a["ret_pct"] == b["ret_pct"]).all() and (a["mult"] == 1.0).all()
    zero = (df["conviction"] < 0.4) | (df["flag_earnings_within_hold"] >= 0.5)
    assert (b_mult(df) == np.where(zero, 0.0, 1.0)).all()
    assert (b.loc[b["mult"] == 0, "pnl"] == 0).all()
    assert np.allclose(a["pnl"], 100 * a["ret_pct"])
    r = replay(df, None)  # 1.0x replay through the env reproduces arm A
    assert set(r["setup_id"]) == set(a["setup_id"]) and (r["mult"] == 1.0).all()


def test_select_budget_uses_train_only_and_returns_a_candidate():
    from eval.arms import select_budget

    df = _syn(80, 3)
    out = select_budget(df, seeds=[0], budgets=(0, 2048, 4096))
    assert out["budget"] in (0, 2048, 4096)
    assert set(out["val_reward"]) == {0, 2048, 4096}
    assert out["fit_trades"] + out["val_trades"] <= len(df)


def test_roc_ci_point_matches_totals_and_brackets_it():
    from eval.metrics import roc_ci

    rng = np.random.default_rng(1)
    pnl, dep = pd.Series(rng.normal(0.5, 3, 120)), pd.Series(rng.uniform(50, 300, 120))
    ci = roc_ci(pnl, dep, n_boot=500)
    assert ci["roc"] == pytest.approx(100 * pnl.sum() / dep.sum())
    assert ci["lo"] < ci["roc"] < ci["hi"]
