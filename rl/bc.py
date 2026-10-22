"""Behavior-cloning warm start (SPEC section 10).

Before PPO, train the actor with cross-entropy to pick the baseline action (1.0x) on train-window
observations. PPO then starts from a policy that already behaves like arm A instead of from a random
one, so early PPO updates explore AROUND the baseline rather than from scratch.

Label smoothing (default 0.5) is deliberate: with 5 actions the target becomes 0.6 on 1.0x and 0.1
on each other action. A fully confident clone (p(1.0x) ~ 1) would leave PPO almost no exploration:
it would rarely sample 0x or 2x, so it could never discover that they pay better in some states.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from rl.env import BASELINE_ACTION, TABLE_FEATURES, FeatureScaler, SizingEnv
from rl.ppo import PPO


def collect_baseline_obs(table: pd.DataFrame, scaler: FeatureScaler | None = None,
                         feature_cols: tuple[str, ...] = TABLE_FEATURES) -> np.ndarray:
    """Observations of every train-window trade, in order, with the portfolio state that 1.0x sizing produces."""
    env = SizingEnv(table, scaler, episode_days=None, feature_cols=feature_cols)
    obs, _ = env.reset(seed=0)
    out = [obs]
    while True:
        obs, _, terminated, truncated, _ = env.step(BASELINE_ACTION)
        if terminated or truncated:
            break
        out.append(obs)
    return np.stack(out).astype(np.float32)


def behavior_clone(
    agent: PPO,
    obs: np.ndarray,
    target_action: int = BASELINE_ACTION,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 64,
    label_smoothing: float = 0.5,
    seed: int = 0,
) -> dict:
    """Train agent.actor in place. Returns the final loss and the mean probability of the target action."""
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(obs, dtype=torch.float32)
    y = torch.full((len(x),), target_action, dtype=torch.long)
    opt = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), batch_size):
            mb = perm[s : s + batch_size]
            loss = loss_fn(agent.actor(x[mb]), y[mb])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        p = torch.softmax(agent.actor(x), -1)
        final = float(loss_fn(agent.actor(x), y))
    return {
        "bc_loss": final,
        "bc_p_target": float(p[:, target_action].mean()),
        "bc_argmax_is_target": float((p.argmax(-1) == target_action).float().mean()),
    }
