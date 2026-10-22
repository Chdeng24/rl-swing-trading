"""Validate our PPO against CleanRL's reference ppo.py on CartPole-v1 (SPEC section 10).

CleanRL is cloned and run unmodified, as a subprocess, with only CLI args (--seed, --total-timesteps).
Its ppo.py uses the gymnasium 0.29 vector-env API (`final_info`) and needs tyro + tensorboard, so run it
with a Python that has those, e.g. a separate venv with `pip install "gymnasium==0.29.1" tyro tensorboard`:

    python -m rl.cartpole_check --cleanrl-python /path/to/venv/bin/python [--cleanrl-dir /path/to/cleanrl]

Pass = both implementations reach a mean return >= 475 (rolling mean over 20 episodes).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rl.ppo import PPO, PPOConfig, mlflow_logger

ROOT = Path(__file__).resolve().parent.parent
CLEANRL_URL = "https://github.com/vwxyzjn/cleanrl"
PASS_RETURN = 475.0
WINDOW = 20


def rolling(x: list[float], w: int = WINDOW) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.array([x[max(0, i - w + 1) : i + 1].mean() for i in range(len(x))])


def run_ours(seed: int, steps: int) -> tuple[list[int], list[float]]:
    import mlflow

    log_fn = mlflow_logger("cartpole_check")
    env = gym.make("CartPole-v1")
    agent = PPO(env.observation_space.shape[0], env.action_space.n, PPOConfig(seed=seed))
    with mlflow.start_run(run_name=f"ours_seed{seed}"):
        mlflow.log_params({**agent.cfg.__dict__, "total_steps": steps, "env": "CartPole-v1"})
        hist = agent.learn(env, steps, log_fn)
        mlflow.log_metric("max_rolling20_return", float(rolling(hist["episode_return"]).max()))
    return hist["episode_step"], hist["episode_return"]


def run_cleanrl(seed: int, steps: int, cleanrl_dir: Path, python: str) -> tuple[list[int], list[float]]:
    out = subprocess.run(
        [python, str(cleanrl_dir / "cleanrl" / "ppo.py"), "--seed", str(seed), "--total-timesteps", str(steps)],
        cwd=tempfile.mkdtemp(prefix="cleanrl_run_"),  # its tensorboard runs/ dir goes here, not in the repo
        capture_output=True, text=True, check=True,
    ).stdout
    pts = re.findall(r"global_step=(\d+), episodic_return=\[?([-\d.]+)", out)
    if not pts:
        raise RuntimeError("no episodes parsed from CleanRL output; is gymnasium 0.29 installed for it?\n" + out[-2000:])
    return [int(s) for s, _ in pts], [float(r) for _, r in pts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--cleanrl-dir", type=Path, default=None, help="existing clone; cloned to a temp dir if omitted")
    ap.add_argument("--cleanrl-python", default=sys.executable)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "cartpole_check.png")
    args = ap.parse_args()

    cleanrl_dir = args.cleanrl_dir
    if cleanrl_dir is None:
        cleanrl_dir = Path(tempfile.mkdtemp(prefix="cleanrl_src_")) / "cleanrl"
        subprocess.run(["git", "clone", "--depth", "1", CLEANRL_URL, str(cleanrl_dir)], check=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    verdicts = []
    for seed in args.seeds:
        for name, color, fn in [
            ("ours", "#2563eb", lambda s=seed: run_ours(s, args.steps)),
            ("CleanRL", "#ea580c", lambda s=seed: run_cleanrl(s, args.steps, cleanrl_dir, args.cleanrl_python)),
        ]:
            steps, rets = fn()
            curve = rolling(rets)
            best = float(curve.max())
            first = next((s for s, v in zip(steps, curve) if v >= PASS_RETURN), None)
            verdicts.append((name, seed, best, first))
            ax.plot(steps, rets, color=color, alpha=0.15, lw=0.8)
            ax.plot(steps, curve, color=color, lw=2, label=f"{name} (seed {seed})" if len(args.seeds) > 1 else name)
            print(f"{name:8s} seed={seed} best rolling-{WINDOW} return={best:.1f} "
                  f"first >= {PASS_RETURN:.0f} at step {first}  final={curve[-1]:.1f}")

    ax.axhline(PASS_RETURN, color="#6b7280", ls="--", lw=1, label=f"pass = {PASS_RETURN:.0f}")
    ax.set(xlabel="environment steps", ylabel="episode return", ylim=(0, 520),
           title=f"PPO on CartPole-v1: ours vs CleanRL (rolling mean of {WINDOW} episodes; faint = raw)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")

    ok = all(best >= PASS_RETURN for _, _, best, _ in verdicts)
    print("PASS" if ok else "FAIL", "- both reach mean return >= 475" if ok else "- see numbers above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
