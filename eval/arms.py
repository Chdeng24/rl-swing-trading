"""Arms A/B/C (SPEC section 11). Every arm sees the same filled trades with the same simulated outcomes;
only the size differs. Unlimited bankroll, no caps, nothing is skipped (a 0x multiplier deploys $0).

A: every filled trade at 1.0x ($100)
B: 0x when conviction < 0.4 or the context agent flagged earnings_within_hold, else 1.0x
C: multiplier from PPO (BC-warmed to 1.0x), trained on TRAIN trades only; conviction and flags are inputs

A and B are fixed rules of the row, so they are computed directly. C has to be replayed through
rl.env.SizingEnv, because its observation includes portfolio state that depends on its own earlier choices.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rl import env as rl_env
from rl.bc import behavior_clone, collect_baseline_obs
from rl.env import FeatureScaler, SizingEnv
from rl.ppo import PPO, PPOConfig

MIN_CONVICTION = 0.4
BASE_DOLLARS = float(getattr(rl_env, "BASE_DOLLARS", 100.0))
SIZE_MULTS = tuple(rl_env.SIZE_MULTS)
BASELINE_ACTION = SIZE_MULTS.index(1.0)
Policy = Callable[[np.ndarray], int]
META = ["setup_id", "entry_time", "exit_time", "ret_pct", "r_multiple", "conviction", "trade_date"]


def _earnings_flag(df: pd.DataFrame) -> pd.Series:
    col = "flag_earnings_within_hold" if "flag_earnings_within_hold" in df else "earnings_within_hold"
    return df[col].astype(float) >= 0.5


def b_mult(df: pd.DataFrame) -> np.ndarray:
    return np.where((df["conviction"] < MIN_CONVICTION) | _earnings_flag(df), 0.0, 1.0)


def sized(df: pd.DataFrame, mult) -> pd.DataFrame:
    """Attach a multiplier to each trade and derive dollars deployed and dollar P&L."""
    out = df[[c for c in META if c in df]].copy()
    out["mult"] = np.asarray(mult, dtype=float)
    out["dollars"] = out["mult"] * BASE_DOLLARS
    out["pnl"] = out["dollars"] * out["ret_pct"].astype(float)
    return out.sort_values("entry_time", kind="stable").reset_index(drop=True)


def arm_a(df: pd.DataFrame) -> pd.DataFrame:
    return sized(df, np.ones(len(df)))


def arm_b(df: pd.DataFrame) -> pd.DataFrame:
    return sized(df, b_mult(df))


def replay(table: pd.DataFrame, policy: Policy | None, scaler: FeatureScaler | None = None) -> pd.DataFrame:
    """Run a policy over the whole table in fill order (one pass). policy=None means 1.0x.
    Returns the sized trades plus the env reward for each step."""
    if table.empty:
        return sized(table.assign(ret_pct=[]) if "ret_pct" not in table else table, [])
    env = SizingEnv(table, scaler, episode_days=None)
    obs, _ = env.reset(seed=0)
    order = list(env.df["setup_id"]) if hasattr(env, "df") else None
    ids, mults, rewards = [], [], []
    while True:
        a = BASELINE_ACTION if policy is None else int(policy(obs))
        obs, reward, terminated, truncated, info = env.step(a)
        ids.append(info.get("setup_id", order[len(ids)] if order else None))
        mults.append(SIZE_MULTS[a])
        rewards.append(float(reward))
        if terminated or truncated:
            break
    chosen = pd.DataFrame({"setup_id": ids, "mult": mults, "reward": rewards})
    rows = table.merge(chosen, on="setup_id", how="inner")
    out = sized(rows, rows["mult"])
    return out.merge(chosen[["setup_id", "reward"]], on="setup_id", how="left")


@dataclass
class TrainedSizer:
    seed: int
    agent: PPO
    scaler: FeatureScaler
    bc: dict
    final_stats: dict

    def policy(self, obs: np.ndarray) -> int:
        return int(self.agent.action_probs(obs).argmax())  # greedy at evaluation time


def train_sizer(train: pd.DataFrame, seed: int, steps: int, log_fn=None) -> TrainedSizer:
    """BC warm start to 1.0x on train observations, then PPO on 20-day train episodes."""
    scaler = FeatureScaler.fit(train)
    env = SizingEnv(train, scaler, episode_days=20)
    agent = PPO(env.observation_space.shape[0], env.action_space.n, PPOConfig(seed=seed))
    bc = behavior_clone(agent, collect_baseline_obs(train, scaler), seed=seed)
    hist = agent.learn(env, steps, log_fn)
    return TrainedSizer(seed, agent, scaler, bc, hist["update"][-1] if hist["update"] else {})


BUDGETS = (0, 10_240, 20_480, 51_200, 102_400, 204_800, 307_200)  # multiples of the 2048-step rollout


def select_budget(train: pd.DataFrame, seeds: list[int], budgets=BUDGETS, val_frac: float = 0.25) -> dict:
    """Pick the PPO step budget using TRAIN data only (the test window is never touched).

    The last `val_frac` of train days is held out (fit trades still open at its start are purged). For each
    seed: BC, then PPO on the fit part, scoring the greedy policy on the held-out part at every budget
    checkpoint by total env reward (scaled dollar P&L minus the drawdown penalty, the training objective).
    Budget 0 = BC only = 1.0x, so "PPO doesn't help" is a possible answer. Ties go to the smaller budget.
    """
    days = sorted(train["trade_date"].unique())
    cut = days[int(len(days) * (1 - val_frac))]
    val = train[train["trade_date"] >= cut]
    val_start = val["entry_time"].min()
    fit = train[(train["trade_date"] < cut) & (train["exit_time"] < val_start)]
    scores = {b: [] for b in budgets}
    for seed in seeds:
        scaler = FeatureScaler.fit(fit)
        env = SizingEnv(fit, scaler, episode_days=20)
        agent = PPO(env.observation_space.shape[0], env.action_space.n, PPOConfig(seed=seed))
        behavior_clone(agent, collect_baseline_obs(fit, scaler), seed=seed)
        policy = lambda o: int(agent.action_probs(o).argmax())  # noqa: E731
        score = lambda: float(replay(val, policy, scaler)["reward"].sum())  # noqa: E731
        pending = sorted(b for b in budgets if b > 0)
        scores[0].append(score())

        def on_update(_stats, step):
            while pending and step >= pending[0]:
                scores[pending.pop(0)].append(score())

        agent.learn(env, max(budgets), on_update)
    mean = {b: float(np.mean(v)) for b, v in scores.items()}
    best = max(mean, key=lambda b: (round(mean[b], 6), -b))
    return {"budget": best, "val_reward": mean, "fit_trades": len(fit), "val_trades": len(val)}


def permutation_importance(
    sizers: list[TrainedSizer], table: pd.DataFrame, cols: list[str], daily_fn, n_rep: int = 5, seed: int = 0
) -> pd.DataFrame:
    """SPEC: shuffle one feature column of the (raw) table across trades, re-run each frozen policy, record
    the Sharpe drop of daily dollar P&L. Also the mean absolute change in the chosen multiplier.
    `daily_fn(trades) -> daily P&L series`. Portfolio features are computed by the env, so they can't be
    shuffled at table level."""
    from eval.metrics import sharpe

    rng = np.random.default_rng(seed)
    base = {s.seed: replay(table, s.policy, s.scaler) for s in sizers}
    base_sh = {k: sharpe(daily_fn(v)) for k, v in base.items()}
    rows = []
    for c in cols:
        dm, ds, dp = [], [], []
        for _ in range(n_rep):
            shuffled = table.copy()
            shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            for s in sizers:
                t = replay(shuffled, s.policy, s.scaler).set_index("setup_id").loc[base[s.seed]["setup_id"]]
                b = base[s.seed]
                dm.append(float(np.abs(t["mult"].to_numpy() - b["mult"].to_numpy()).mean()))
                ds.append(base_sh[s.seed] - sharpe(daily_fn(t.reset_index())))
                dp.append(float(b["pnl"].sum() - t["pnl"].sum()))
        rows.append({"feature": c, "sharpe_drop": float(np.nanmean(ds)), "sharpe_drop_sd": float(np.nanstd(ds)),
                     "mean_abs_mult_change": float(np.mean(dm)), "pnl_drop": float(np.mean(dp))})
    return pd.DataFrame(rows).sort_values("sharpe_drop", ascending=False).reset_index(drop=True)
