"""Sizers that plug into eval's replay(): each has .seed, .scaler (fitted on TABLE_FEATURES) and
.policy(obs) -> action, where obs is the FULL env observation (TABLE_FEATURES then PORTFOLIO_FEATURES).

- train_lean_ppo: the same BC + PPO recipe as eval.arms.train_sizer, but the network only sees LEAN_FEATURES
  (+ portfolio). Its policy picks those columns out of the full observation.
- fit_ridge: supervised baseline. Ridge regression of ret_pct on the scaled features (train only), then the
  size is set by which train quintile the predicted return falls in: bottom 0x ... top 2x. Mean multiplier
  is ~1.0x on train, so it deploys about as much capital as flat sizing and any gain comes from ranking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from rl.bc import behavior_clone, collect_baseline_obs
from rl.env import LEAN_FEATURES, SIZE_MULTS, TABLE_FEATURES, FeatureScaler, SizingEnv, load_feature_table
from rl.ppo import PPO, PPOConfig


def _cols_index(cols: tuple[str, ...]) -> np.ndarray:
    return np.array([TABLE_FEATURES.index(c) for c in cols])


@dataclass
class LeanSizer:
    seed: int
    agent: PPO
    scaler: FeatureScaler
    cols: tuple[str, ...] = LEAN_FEATURES
    bc: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(TABLE_FEATURES)
        self._idx = np.concatenate([_cols_index(self.cols), np.arange(n, n + 4)])  # + the 4 portfolio features

    def policy(self, obs: np.ndarray) -> int:
        return int(self.agent.action_probs(obs[self._idx]).argmax())  # greedy at evaluation time


def train_lean_ppo(train: pd.DataFrame, seed: int, steps: int, cols: tuple[str, ...] = LEAN_FEATURES,
                   log_fn=None) -> LeanSizer:
    """BC warm start to 1.0x, then PPO on 20-day train episodes, observing only `cols` (+ portfolio)."""
    scaler = FeatureScaler.fit(load_feature_table(train))  # all TABLE_FEATURES, so replay() can reuse it
    env = SizingEnv(train, scaler, episode_days=20, feature_cols=cols)
    agent = PPO(env.observation_space.shape[0], env.action_space.n, PPOConfig(seed=seed))
    bc = behavior_clone(agent, collect_baseline_obs(train, scaler, cols), seed=seed)
    agent.learn(env, steps, log_fn)
    return LeanSizer(seed, agent, scaler, cols, bc)


@dataclass
class RidgeSizer:
    scaler: FeatureScaler
    model: RidgeCV
    cuts: np.ndarray  # train quintile edges of the predicted return
    cols: tuple[str, ...] = TABLE_FEATURES
    seed: int = 0  # deterministic; one "seed" so it fits eval's per-seed tables

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def policy(self, obs: np.ndarray) -> int:
        x = obs[_cols_index(self.cols)][None, :]
        return int(np.searchsorted(self.cuts, self.predict(x)[0], side="right"))  # 0..4 -> SIZE_MULTS


def fit_ridge(train: pd.DataFrame, cols: tuple[str, ...] = TABLE_FEATURES) -> RidgeSizer:
    """Ridge on train only; alpha by built-in leave-one-out CV on train."""
    df = load_feature_table(train)
    scaler = FeatureScaler.fit(df)
    x = scaler.transform(df, cols)
    model = RidgeCV(alphas=np.logspace(-1, 4, 26)).fit(x, df["ret_pct"].to_numpy())
    cuts = np.quantile(model.predict(x), [0.2, 0.4, 0.6, 0.8])
    assert len(cuts) == len(SIZE_MULTS) - 1
    return RidgeSizer(scaler, model, cuts, cols)
