"""BC warm start, then PPO, on synthetic data; proves the sizer learned the planted signal.

    python -m rl.train [--days 1000] [--steps 300000] [--seed 0]

Synthetic days are split chronologically into train / held-out test. Proof = on the held-out days, the
average multiplier the greedy policy chooses for the top conviction quartile is clearly above the bottom
quartile (the BC-only policy, for contrast, picks 1.0x everywhere). Everything is logged to MLflow (./mlruns).
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from rl.bc import behavior_clone, collect_baseline_obs
from rl.env import SIZE_MULTS, FeatureScaler, SizingEnv, load_feature_table
from rl.ppo import PPO, PPOConfig, mlflow_logger
from rl.synthetic import make_synthetic

PROOF_MIN_GAP = 0.5  # top-quartile avg multiplier must exceed bottom-quartile by at least this


def run_policy(agent: PPO, table: pd.DataFrame, scaler: FeatureScaler, greedy: bool = True) -> pd.DataFrame:
    """Run the policy over the whole table in fill order. One row per trade."""
    env = SizingEnv(table, scaler, episode_days=None)
    obs, _ = env.reset(seed=0)
    rows = []
    while True:
        probs = agent.action_probs(obs)
        a = int(probs.argmax()) if greedy else agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(a)
        rows.append({**info, "reward": reward, "expected_mult": float(probs @ np.array(SIZE_MULTS))})
        if terminated or truncated:
            break
    out = pd.DataFrame(rows)
    return out.merge(env.df[["setup_id", "conviction"]], on="setup_id", how="left")


def quartile_report(trades: pd.DataFrame) -> pd.DataFrame:
    q = pd.qcut(trades["conviction"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    return trades.groupby(q, observed=True).agg(
        conviction=("conviction", "mean"),
        mean_r=("r_multiple", "mean"),
        chosen_mult=("mult", "mean"),
        expected_mult=("expected_mult", "mean"),
        trades=("r_multiple", "size"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1000, help="synthetic trading days")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table", default=None, help="use this feature table instead of synthetic data")
    args = ap.parse_args()

    df = load_feature_table(args.table) if args.table else load_feature_table(make_synthetic(args.days, args.seed))
    days = sorted(df["trade_date"].unique())
    cut = days[int(len(days) * args.train_frac)]
    train, test = df[df["trade_date"] < cut], df[df["trade_date"] >= cut]
    scaler = FeatureScaler.fit(train)  # train window only
    env = SizingEnv(train, scaler, episode_days=20)
    cfg = PPOConfig(seed=args.seed)
    agent = PPO(env.observation_space.shape[0], env.action_space.n, cfg)

    log_fn = mlflow_logger("rl_sizer_synthetic")
    with mlflow.start_run(run_name=f"bc_ppo_seed{args.seed}"):
        mlflow.log_params({**cfg.__dict__, "total_steps": args.steps, "data": args.table or "synthetic",
                           "synthetic_days": args.days, "train_trades": len(train), "test_trades": len(test),
                           "train_days_end": str(cut)})

        # 1. BC warm start to 1.0x
        bc = behavior_clone(agent, collect_baseline_obs(train, scaler), seed=args.seed)
        mlflow.log_metrics(bc)
        bc_test = run_policy(agent, test, scaler)
        print(f"BC: p(1.0x)={bc['bc_p_target']:.2f}, argmax=1.0x on {bc['bc_argmax_is_target']:.0%} of train obs")

        # 2. PPO from the BC weights
        hist = agent.learn(env, args.steps, log_fn)

        # 3. Proof: chosen multiplier by conviction quartile
        print(f"\nPPO done: {agent.global_step} steps, {len(hist['episode_return'])} episodes")
        results = {}
        ppo_test = run_policy(agent, test, scaler)
        for name, trades in [("bc_test", bc_test), ("ppo_train", run_policy(agent, train, scaler)),
                             ("ppo_test", ppo_test)]:
            rep = quartile_report(trades)
            results[name] = rep
            print(f"\n[{name}] average multiplier by conviction quartile (greedy policy)")
            print(rep.round(3).to_string())
            gap = rep["chosen_mult"].iloc[-1] - rep["chosen_mult"].iloc[0]
            mlflow.log_metrics({f"{name}_q4_minus_q1_mult": float(gap),
                                f"{name}_q1_mult": float(rep["chosen_mult"].iloc[0]),
                                f"{name}_q4_mult": float(rep["chosen_mult"].iloc[-1]),
                                f"{name}_total_pnl_dollars": float(trades["pnl_dollars"].sum())})

        base = (test["ret_pct"] * 100.0).sum()  # $100 (1.0x) on every trade
        ppo_pnl = ppo_test["pnl_dollars"].sum()
        roc = ppo_pnl / max(ppo_test["dollars"].sum(), 1e-9)
        print(f"\nheld-out total P&L: PPO ${ppo_pnl:+,.0f} (return on capital deployed {roc:+.2%}) "
              f"vs all-1.0x ${base:+,.0f} ({base / (100.0 * len(test)):+.2%})")

        rep = results["ppo_test"]
        gap = rep["chosen_mult"].iloc[-1] - rep["chosen_mult"].iloc[0]
        passed = gap >= PROOF_MIN_GAP
        mlflow.log_metric("planted_signal_learned", float(passed))
        with tempfile.TemporaryDirectory() as tmp:
            agent.save(Path(tmp) / "ppo_sizer.pt")
            (Path(tmp) / "scaler.json").write_text(json.dumps(scaler.to_dict(), indent=2))
            mlflow.log_artifacts(tmp, "model")
        print(f"\nheld-out Q4 - Q1 chosen multiplier = {gap:+.2f} -> "
              f"{'PASS: learned the planted signal' if passed else 'FAIL: signal not learned'}")


if __name__ == "__main__":
    main()
