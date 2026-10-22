import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from rl.bc import behavior_clone, collect_baseline_obs
from rl.env import BASELINE_ACTION, FeatureScaler
from rl.ppo import PPO, PPOConfig
from rl.synthetic import make_synthetic, win_prob


class ContextBandit(gym.Env):
    """obs is +1 or -1; action 0 pays when obs=+1, action 1 pays when obs=-1. Episodes of 10 steps."""

    observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.s = float(self.np_random.choice([-1.0, 1.0]))
        return np.array([self.s], np.float32), {}

    def step(self, a):
        r = 1.0 if (a == 0) == (self.s > 0) else 0.0
        self.t += 1
        self.s = float(self.np_random.choice([-1.0, 1.0]))
        return np.array([self.s], np.float32), r, False, self.t >= 10, {}


def small_cfg(seed=0):
    return PPOConfig(rollout_steps=256, minibatch_size=64, update_epochs=4, seed=seed)


def test_ppo_learns_contextual_bandit():
    agent = PPO(1, 2, small_cfg())
    agent.learn(ContextBandit(), 256 * 30)
    p = agent.action_probs(np.array([[1.0], [-1.0]], np.float32))
    assert p[0, 0] > 0.9 and p[1, 1] > 0.9


def test_ppo_is_seedable():
    def run():
        agent = PPO(1, 2, small_cfg(seed=3))
        hist = agent.learn(ContextBandit(), 512)
        return hist["episode_return"], [p.detach().clone() for p in agent.actor.parameters()]

    (r1, w1), (r2, w2) = run(), run()
    assert r1 == r2
    assert all(torch.equal(a, b) for a, b in zip(w1, w2))


def test_bc_clones_baseline_action():
    df = make_synthetic(60, seed=1)
    scaler = FeatureScaler.fit(df)
    obs = collect_baseline_obs(df, scaler)
    assert len(obs) == len(df)
    agent = PPO(obs.shape[1], 5, PPOConfig(seed=0))
    stats = behavior_clone(agent, obs, epochs=20)
    assert stats["bc_argmax_is_target"] == 1.0
    assert 0.45 < stats["bc_p_target"] < 0.75  # label smoothing keeps exploration alive
    assert (agent.action_probs(obs).argmax(-1) == BASELINE_ACTION).all()


def test_synthetic_has_planted_signal_and_point_in_time_win_rate():
    df = make_synthetic(400, seed=0)
    q = pd.qcut(df["conviction"], 4, labels=False)
    mean_r = df.groupby(q)["r_multiple"].mean()
    assert mean_r.iloc[-1] > mean_r.iloc[0] + 0.15
    assert win_prob(np.array(1.0), np.array(0.0)) > win_prob(np.array(0.0), np.array(0.0))
    assert win_prob(np.array(0.5), np.array(0.0), 2.0) > win_prob(np.array(0.5), np.array(0.0), 6.0)
    # tweeter_win_rate_last20 only uses trades that exited before this fill
    i = len(df) // 2
    done = df[df["exit_time"] < df.loc[i, "entry_time"]].sort_values("exit_time").tail(20)
    assert df.loc[i, "tweeter_win_rate_last20"] == (done["r_multiple"] > 0).mean()
