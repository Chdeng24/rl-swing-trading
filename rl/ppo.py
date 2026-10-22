"""Proximal Policy Optimization from scratch (SPEC section 10). PyTorch only, no RL libraries.

Works with any gymnasium env that has a Box observation space and a Discrete action space
(our SizingEnv, and CartPole-v1 for the validation run in rl/cartpole_check.py).

Read rl/EXPLAIN.md for the plain-English version of everything below.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PPOConfig:
    rollout_steps: int = 2048  # env steps collected per update
    gamma: float = 0.99  # discount
    gae_lambda: float = 0.95  # GAE bias/variance knob
    clip_coef: float = 0.2  # PPO trust-region width on the probability ratio
    update_epochs: int = 10  # passes over each rollout
    minibatch_size: int = 64
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    hidden: int = 64
    seed: int = 0


def _layer(n_in: int, n_out: int, std: float = np.sqrt(2)) -> nn.Linear:
    """Orthogonal init (standard for PPO): keeps activations well-scaled through tanh layers."""
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Actor(nn.Module):
    """obs -> logits over actions. 2x64 tanh."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        # Tiny final-layer init => near-uniform initial policy, so early exploration is broad.
        self.net = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, n_actions, 0.01)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class Critic(nn.Module):
    """obs -> V(s), the expected discounted return from this state. 2x64 tanh, no weights shared with the actor."""

    def __init__(self, obs_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, 1, 1.0)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


LogFn = Callable[[dict, int], None]


class PPO:
    def __init__(self, obs_dim: int, n_actions: int, cfg: PPOConfig | None = None) -> None:
        self.cfg = cfg = cfg or PPOConfig()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.actor = Actor(obs_dim, n_actions, cfg.hidden)
        self.critic = Critic(obs_dim, cfg.hidden)
        # One optimizer over both nets. They share no parameters, so the joint loss below is the
        # same as training each net on its own term; one optimizer is just less code.
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.lr, eps=1e-5)
        self.global_step = 0

    # ------------------------------------------------------------------ acting
    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(obs))

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        d = self.dist(torch.as_tensor(obs, dtype=torch.float32))
        return int(d.probs.argmax(-1) if greedy else d.sample())

    @torch.no_grad()
    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        return self.dist(torch.as_tensor(obs, dtype=torch.float32)).probs.numpy()

    # ------------------------------------------------------------------ training
    def learn(self, env: gym.Env, total_steps: int, log_fn: LogFn | None = None) -> dict:
        """Alternate: collect a rollout with the current policy, then update on it. Returns learning curves."""
        cfg = self.cfg
        T, D = cfg.rollout_steps, self.obs_dim
        obs_buf = torch.zeros(T, D)
        act_buf = torch.zeros(T, dtype=torch.long)
        logp_buf = torch.zeros(T)
        rew_buf = torch.zeros(T)
        done_buf = torch.zeros(T)
        val_buf = torch.zeros(T)

        history = {"episode_step": [], "episode_return": [], "update_step": [], "update": []}
        obs, _ = env.reset(seed=cfg.seed)
        ep_ret, n_updates = 0.0, total_steps // T

        for update in range(n_updates):
            # ---------------------------------------------------------- 1. ROLLOUT
            # Run the CURRENT policy for T steps and record everything the update needs:
            # observation, sampled action, its log-probability under the policy that chose it
            # ("old" policy, needed for the ratio later), reward, episode-end flag, and V(s).
            # PPO is on-policy: this data is used for this update only, then thrown away.
            for t in range(T):
                o = torch.as_tensor(obs, dtype=torch.float32)
                with torch.no_grad():
                    d = self.dist(o)
                    a = d.sample()
                    obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = o, a, d.log_prob(a), self.critic(o)

                obs, r, terminated, truncated, _ = env.step(int(a))
                ep_ret += r
                # Truncation (time limit / end of an episode window) is NOT a true terminal state:
                # the future would have continued. Fold the critic's estimate of that future into
                # this reward so GAE doesn't wrongly treat the cut-off as "zero reward forever after".
                if truncated and not terminated:
                    with torch.no_grad():
                        r += cfg.gamma * float(self.critic(torch.as_tensor(obs, dtype=torch.float32)))
                rew_buf[t] = r
                done_buf[t] = float(terminated or truncated)
                self.global_step += 1
                if terminated or truncated:
                    history["episode_step"].append(self.global_step)
                    history["episode_return"].append(ep_ret)
                    ep_ret = 0.0
                    obs, _ = env.reset()

            # ---------------------------------------------------------- 2. GAE (advantages)
            # Advantage A_t = "how much better was action a_t than the policy's average at s_t".
            # One-step TD error: delta_t = r_t + gamma * V(s_{t+1}) - V(s_t).
            # GAE is an exponentially weighted sum of future deltas:
            #     A_t = delta_t + (gamma*lambda) * delta_{t+1} + (gamma*lambda)^2 * delta_{t+2} + ...
            # lambda=0 -> pure one-step TD (low variance, biased by critic errors);
            # lambda=1 -> full Monte Carlo return minus V (unbiased, high variance). 0.95 is the usual middle.
            # `nonterminal` zeroes the bootstrap across episode boundaries so episodes don't leak into each other.
            with torch.no_grad():
                next_value = self.critic(torch.as_tensor(obs, dtype=torch.float32))
                adv_buf = torch.zeros(T)
                last_gae = 0.0
                for t in reversed(range(T)):
                    nonterminal = 1.0 - done_buf[t]
                    v_next = next_value if t == T - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * v_next * nonterminal - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last_gae
                    adv_buf[t] = last_gae
                # Critic regression target: advantage + old value = the lambda-return.
                ret_buf = adv_buf + val_buf

            stats = self._update(obs_buf, act_buf, logp_buf, adv_buf, ret_buf)
            recent = history["episode_return"][-20:]
            stats["mean_episode_return_last20"] = float(np.mean(recent)) if recent else float("nan")
            history["update_step"].append(self.global_step)
            history["update"].append(stats)
            if log_fn:
                log_fn(stats, self.global_step)
        return history

    def _update(self, obs_b, act_b, old_logp_b, adv_b, ret_b) -> dict:
        cfg = self.cfg
        T = len(obs_b)
        params = [*self.actor.parameters(), *self.critic.parameters()]
        clipfracs, kls = [], []

        # Several epochs over the same rollout squeeze more learning out of each (expensive) batch
        # of experience. That is only safe because the clipped objective below stops the policy
        # from drifting too far from the one that collected the data.
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(T)
            for start in range(0, T, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                d = self.dist(obs_b[mb])
                new_logp = d.log_prob(act_b[mb])

                # ------------------------------------------------------ 3. PROBABILITY RATIO
                # ratio = pi_new(a|s) / pi_old(a|s), computed as exp(log difference) for stability.
                # ratio > 1: the update made this action more likely; < 1: less likely.
                # Multiplying the advantage by the ratio is importance sampling: it lets us estimate
                # how good the NEW policy is using actions sampled by the OLD one.
                log_ratio = new_logp - old_logp_b[mb]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    # Diagnostics only: approximate KL(old||new) and how often clipping kicked in.
                    kls.append(float(((ratio - 1) - log_ratio).mean()))
                    clipfracs.append(float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean()))

                # Advantage normalization (per minibatch): zero mean, unit std. Keeps the policy
                # gradient's scale stable regardless of the reward scale, so one lr works across envs.
                adv = adv_b[mb]
                if cfg.norm_adv and len(mb) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # ------------------------------------------------------ 4. CLIPPED POLICY LOSS
                # Unclipped surrogate: ratio * A (raise the probability of actions with A > 0).
                # Clipped surrogate: clip(ratio, 1-eps, 1+eps) * A.
                # Taking the MIN of the two (written here as max of the negatives, since we minimize)
                # gives a pessimistic objective: once an action's probability has moved more than
                # eps (20%) in the helpful direction, the gradient for that sample is zero, so the
                # policy cannot be pushed further on this batch. Moves in the harmful direction are
                # never clipped, so mistakes still get corrected. This is PPO's cheap "trust region".
                pg_loss = torch.max(
                    -adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                ).mean()

                # ------------------------------------------------------ 5. VALUE LOSS
                # Regress V(s) onto the lambda-return targets with MSE. A better critic gives
                # lower-variance advantages next rollout. The 0.5 inside is the usual 1/2 of MSE;
                # vf_coef (0.5) weights it against the policy loss in the joint objective.
                v_loss = 0.5 * ((self.critic(obs_b[mb]) - ret_b[mb]) ** 2).mean()

                # ------------------------------------------------------ 6. ENTROPY BONUS
                # Entropy of the action distribution is highest when the policy is uniform.
                # Subtracting ent_coef * entropy from the loss rewards staying a bit random,
                # which keeps exploring and avoids collapsing onto one action too early.
                entropy = d.entropy().mean()

                loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss

                # ------------------------------------------------------ 7. GRADIENT STEP
                # Global grad-norm clipping (0.5) caps the size of any single step, a second
                # safety net (besides the ratio clip) against destructive updates from outlier batches.
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                self.opt.step()

        # Explained variance of the critic on this rollout: 1 = perfect, 0 = no better than a constant.
        with torch.no_grad():
            v = self.critic(obs_b)
            var_ret = ret_b.var()
            ev = float(1 - (ret_b - v).var() / var_ret) if var_ret > 0 else float("nan")
        return {
            "policy_loss": pg_loss.item(),
            "value_loss": v_loss.item(),
            "entropy": entropy.item(),
            "approx_kl": float(np.mean(kls)),
            "clipfrac": float(np.mean(clipfracs)),
            "explained_variance": ev,
        }

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        torch.save(
            {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "cfg": asdict(self.cfg),
             "obs_dim": self.obs_dim, "n_actions": self.n_actions},
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> PPO:
        ck = torch.load(path, weights_only=False)
        agent = cls(ck["obs_dim"], ck["n_actions"], PPOConfig(**ck["cfg"]))
        agent.actor.load_state_dict(ck["actor"])
        agent.critic.load_state_dict(ck["critic"])
        return agent


def mlflow_logger(experiment: str) -> LogFn:
    """Point MLflow at ./mlruns and return a log_fn for PPO.learn. Caller owns start_run/end_run."""
    import os

    # MLflow 3.x refuses the plain-directory store unless opted in; SPEC wants ./mlruns.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    return lambda metrics, step: mlflow.log_metrics(
        {k: v for k, v in metrics.items() if np.isfinite(v)}, step=step
    )
