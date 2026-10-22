"""Full evaluation: step 0 feature check, arms A/B/C, metrics, bootstrap CIs, permutation importance, plots,
reports/results.md. Chronological split by post (built by eval.features): oldest posts train, newest test.

    python -m eval.run [--features data/features.parquet] [--seeds 0 1 2 3 4] [--steps 300000]
    python -m eval.run --synthetic          # dev mode on rl.synthetic data (writes to reports/synthetic/)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import DATA_DIR, REPORTS_DIR, settings
from eval.arms import (MIN_CONVICTION, SIZE_MULTS, TrainedSizer, arm_a, arm_b, permutation_importance,
                       replay, select_budget, train_sizer)
from eval.feature_check import feature_check
from eval.features import CONTEXT_FLAGS, CONTEXT_VERSION, EXTRA_FEATURES, FEATURES
from eval.metrics import BREAKEVEN_WIN_RATE, arm_metrics, daily_pnl, roc_ci, roc_diff_ci, sharpe_diff_ci
from rl import env as rl_env
from rl.bc import collect_baseline_obs
from rl.env import FeatureScaler
from rl.sizers import fit_ridge, train_lean_ppo

LEAN_FEATURES = tuple(getattr(rl_env, "LEAN_FEATURES", ()))
from rl.synthetic import make_synthetic

# reference palette (dataviz skill), light surface; arms take categorical slots 1-4 in fixed order
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ARM_COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "Cv": "#eda100", "C_lean": "#e87ba4",
             "D_ridge": "#008300", "D_ridge_lean": "#6250d6"}
ARM_LABEL = {"A": r"A: all trades, \$100", "B": r"B: context rule, \$0 or \$100", "C": "C: PPO sizing (SPEC budget)",
             "Cv": "Cv: PPO, budget picked on train-only validation", "C_lean": "C_lean: PPO on lean features",
             "D_ridge": "D_ridge: ridge-predicted return, quintile sizing",
             "D_ridge_lean": "D_ridge_lean: ridge on lean features"}
ARM_STYLE = {"A": "-", "B": "-", "C": "-", "Cv": "--", "C_lean": "-", "D_ridge": "-", "D_ridge_lean": "--"}
ARMS = list(ARM_COLOR)
MODEL_ARMS = [a for a in ARMS if a not in ("A", "B")]
QUARTILES = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
# synthetic generator column -> SPEC name (dev mode only)
SYN_ALIASES = {"earnings_within_1d": "earnings_within_hold", "spy_return_prior_day": "spy_ret_1d",
               "recent_20_trade_win_rate": "tweeter_win_rate_last20", "sector": "industry",
               "same_day_setup_count": "setups_in_post"}


def env_features() -> list[str]:
    """The table columns the policy observes (rl.env's list; equals FEATURES once env follows SPEC)."""
    return list(rl_env.TABLE_FEATURES)


def port_features() -> list[str]:
    return list(rl_env.PORTFOLIO_FEATURES)


# --------------------------------------------------------------------------- data
def synthetic_features(days: int = 600, test_frac: float = 0.2, seed: int = 0) -> pd.DataFrame:
    df = make_synthetic(days, seed)
    for old, new in SYN_ALIASES.items():
        if old in df and new not in df:
            df[new] = df[old]
    for c in FEATURES:
        if c not in df:
            df[c] = 0.0
    for f in CONTEXT_FLAGS:
        if f"flag_{f}" not in df:
            df[f"flag_{f}"] = df[f] if f in df else 0.0
    if "ret_pct" not in df:
        df["ret_pct"] = df["r_multiple"] * settings.sl_pct
    df = rl_env.load_feature_table(df) if hasattr(rl_env, "load_feature_table") else df
    day_list = sorted(df["trade_date"].unique())
    cut = day_list[int(len(day_list) * (1 - test_frac))]
    df["split"] = np.where(df["trade_date"] < cut, "train", "test")
    split_time = df.loc[df["split"] == "test", "entry_time"].min()
    df.loc[(df["split"] == "train") & (df["exit_time"] >= split_time), "split"] = "purged"
    return df


def window(df: pd.DataFrame) -> tuple:
    return min(df["trade_date"]), max(df["trade_date"])


# --------------------------------------------------------------------------- evaluation pieces
def run_arms(df: pd.DataFrame, groups: dict[str, list[TrainedSizer]]) -> dict:
    """Every arm over one window, all on the same filled trades. Returns trades, daily dollar P&L and daily
    dollars deployed (booked on exit date) per arm; PPO arms per seed and as the seed mean."""
    start, end = window(df)
    trades = {"A": arm_a(df), "B": arm_b(df)}
    out = {"trades": trades, "seeds": {}, "seed_daily": {}, "seed_dep": {}}
    for g, sizers in groups.items():
        out["seeds"][g] = {s.seed: replay(df, s.policy, s.scaler) for s in sizers}
    idx = None
    series = {}
    for k, t in trades.items():
        series[k] = (daily_pnl(t, start, end), daily_pnl(t, start, end, col="dollars"))
    for g, per_seed in out["seeds"].items():
        for s, t in per_seed.items():
            series[(g, s)] = (daily_pnl(t, start, end), daily_pnl(t, start, end, col="dollars"))
    for p, _ in series.values():
        idx = p.index if idx is None else idx.union(p.index)
    series = {k: (p.reindex(idx, fill_value=0.0), d.reindex(idx, fill_value=0.0)) for k, (p, d) in series.items()}
    out["daily"] = {k: series[k][0] for k in trades}
    out["dep"] = {k: series[k][1] for k in trades}
    for g, per_seed in out["seeds"].items():
        out["seed_daily"][g] = {s: series[(g, s)][0] for s in per_seed}
        out["seed_dep"][g] = {s: series[(g, s)][1] for s in per_seed}
        out["daily"][g] = pd.concat(out["seed_daily"][g].values(), axis=1).mean(axis=1)
        out["dep"][g] = pd.concat(out["seed_dep"][g].values(), axis=1).mean(axis=1)
    return out


def metrics_table(res: dict) -> pd.DataFrame:
    rows = {k: arm_metrics(t, res["daily"][k]) for k, t in res["trades"].items()}
    for g, trades in res["seeds"].items():
        per_seed = [arm_metrics(t, res["seed_daily"][g][s]) for s, t in trades.items()]
        rows[g] = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}  # mean over seeds
        rows[g]["sharpe_seed_sd"] = float(np.std([m["sharpe"] for m in per_seed]))
    for g, trades in res["seeds"].items():
        for s, t in trades.items():
            rows[f"{g} seed {s}"] = arm_metrics(t, res["seed_daily"][g][s])
    return pd.DataFrame(rows).T


SPREAD_COLS = {"sharpe": "Sharpe", "roc_pct": "ROC %", "total_pnl": "total P&L $", "avg_mult": "avg mult"}


def seed_spread(tm: pd.DataFrame) -> pd.DataFrame:
    """Per PPO arm: mean, SD, min and max across seeds of the headline test metrics."""
    rows = {}
    for g in MODEL_ARMS:
        per = tm[tm.index.str.startswith(f"{g} seed ")]
        if per.empty:
            continue
        for c, name in SPREAD_COLS.items():
            v = per[c].astype(float)
            rows[(g, name)] = {"seeds": len(v), "mean": v.mean(), "sd": v.std(ddof=0), "min": v.min(), "max": v.max()}
    return pd.DataFrame(rows).T


def size_by_conviction(res: dict, group: str = "C") -> pd.DataFrame:
    frames = []
    for s, t in res["seeds"][group].items():
        t = t.copy()
        t["quartile"] = pd.qcut(t["conviction"].rank(method="first"), 4, labels=QUARTILES)
        g = t.groupby("quartile", observed=True).agg(
            conviction=("conviction", "mean"), mean_ret_pct=("ret_pct", lambda x: 100 * x.mean()),
            win_rate=("ret_pct", lambda x: (x > 0).mean()), chosen_mult=("mult", "mean"),
            zero_share=("mult", lambda x: (x == 0).mean()), trades=("mult", "size"))
        frames.append(g.assign(seed=s))
    return pd.concat(frames).reset_index()


def conviction_profile(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """What arm B's rule sees: the conviction distribution and how many trades it sizes to 0, per window."""
    rows = {}
    for name, f in frames.items():
        c = f["conviction"].astype(float)
        flag = f["flag_earnings_within_hold"] if "flag_earnings_within_hold" in f else f["earnings_within_hold"]
        rows[name] = {"trades": len(f), **{f"p{q}": float(c.quantile(q / 100)) for q in (10, 25, 50, 75, 90)},
                      "below_cut": float((c < MIN_CONVICTION).mean()), "flagged": float((flag >= 0.5).mean()),
                      "b_zero": float((arm_b(f)["mult"] == 0).mean())}
    return pd.DataFrame(rows).T


def portfolio_features_under_a(train: pd.DataFrame) -> pd.DataFrame:
    """The env-computed portfolio features for each train trade, as seen when trading arm A (1.0x)."""
    t = rl_env.load_feature_table(train) if hasattr(rl_env, "load_feature_table") else train
    obs = collect_baseline_obs(t, FeatureScaler.fit(t))
    port = pd.DataFrame(obs[:, len(env_features()):], columns=port_features())
    return pd.concat([t.reset_index(drop=True), port], axis=1)


# --------------------------------------------------------------------------- plots
def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def _end_labels(ax, ends: dict) -> None:
    """Direct labels at line ends, nudged apart vertically so they don't overlap."""
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    ys = []
    for _, (_, y) in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (arm, (x, _)), y_lab in zip(items, ys):
        ax.text(x, y_lab, " " + arm, color=INK, fontsize=9, va="center", clip_on=False)


def plot_equity(train_res: dict, test_res: dict, path: Path, titles: tuple[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [7, 3]})
    for ax, res, title in [(axes[0], train_res, titles[0]), (axes[1], test_res, titles[1])]:
        _style(ax)
        for s, d in res["seed_daily"].get("C", {}).items():
            if len(res["seed_daily"]["C"]) > 1:
                ax.plot(pd.to_datetime(d.index), d.cumsum().to_numpy(), color=ARM_COLOR["C"], lw=0.8, alpha=0.3)
        ends = {}
        for arm in [a for a in ARM_COLOR if a in res["daily"]]:
            eq = res["daily"][arm].cumsum()
            x = pd.to_datetime(eq.index)
            ax.plot(x, eq.to_numpy(), color=ARM_COLOR[arm], lw=2, ls=ARM_STYLE[arm], label=ARM_LABEL[arm])
            ends[arm] = (x[-1], float(eq.iloc[-1]))
        _end_labels(ax, ends)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_ylabel(r"cumulative P&L, \$ (base \$100 per trade)")
        fig.autofmt_xdate()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Cumulative dollar P&L by arm, booked on exit date (PPO arms = mean of seeds; faint = single "
                 "C seeds)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_size_by_conviction(train_q: pd.DataFrame, test_q: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    x = np.arange(4)
    for ax, col, ylabel, title in [
        (axes[0], "chosen_mult", "average multiplier chosen by PPO", "What PPO chose (arm C, greedy)"),
        (axes[1], "mean_ret_pct", "mean return per trade, %", "What actually happened"),
    ]:
        _style(ax)
        for q, name, ls, mk in [(train_q, "train", "--", "o"), (test_q, "test", "-", "s")]:
            m = q.groupby("quartile", observed=True)[col].mean().reindex(QUARTILES)
            color = ARM_COLOR["C"] if col == "chosen_mult" else INK2
            ax.plot(x, m.to_numpy(), ls=ls, marker=mk, ms=8, lw=2, color=color, label=name,
                    mfc=SURFACE if name == "train" else color)
            if col == "chosen_mult" and q["seed"].nunique() > 1:
                for _, row in q.iterrows():
                    ax.scatter(QUARTILES.index(row["quartile"]) + (0.08 if name == "test" else -0.08),
                               row[col], s=14, color=color, alpha=0.35, lw=0)
        if col == "chosen_mult":
            ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
            ax.annotate("baseline 1.0x", (3.1, 1.0), color=INK2, fontsize=8, va="bottom")
            ax.set_ylim(-0.05, max(SIZE_MULTS) + 0.05)
        else:
            ax.axhline(0.0, color=INK2, lw=0.8)
        ax.set_xticks(x, QUARTILES)
        ax.set_xlabel("context-agent conviction quartile (all filled trades)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- report
INT_COLS = ("trades", "candidates", "days")
DOLLAR_COLS = ("total_pnl", "max_dd_dollars", "peak_open_dollars", "deployed")


def _fmt(c: str, v, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if c in INT_COLS:
        return f"{int(v)}"
    if c in DOLLAR_COLS:
        return f"{v:+,.0f}" if c == "total_pnl" else f"{v:,.0f}"
    if c == "win_rate":
        return f"{100 * v:.1f}%"
    return f"{v:.{digits}f}"


def _fmt_table(df: pd.DataFrame, cols: dict[str, str]) -> str:
    lines = ["| arm | " + " | ".join(cols.values()) + " |", "|---|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append(f"| {idx} | " + " | ".join(_fmt(c, row.get(c, np.nan)) for c in cols) + " |")
    return "\n".join(lines)


METRIC_COLS = {"sharpe": "Sharpe", "roc_pct": "ROC %", "total_pnl": "total P&L $", "max_dd_dollars": "max DD $",
               "win_rate": "win rate", "avg_ret_pct": "avg ret %", "avg_mult": "avg mult",
               "peak_open_dollars": "peak $ open", "deployed": "$ deployed", "trades": "trades taken",
               "days": "days"}
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("Cv", "B"), ("Cv", "A"), ("C_lean", "B"), ("C_lean", "A"),
         ("D_ridge", "B"), ("D_ridge", "A"), ("D_ridge_lean", "B"), ("D_ridge_lean", "A"),
         ("C", "D_ridge"), ("C_lean", "D_ridge_lean")]


def ci_line(name: str, ci: dict, unit: str = "") -> str:
    if not np.isfinite(ci["lo"]):
        return f"| {name} | {ci['diff']:+.2f}{unit} | n/a | |"
    sig = "excludes 0" if ci["lo"] > 0 or ci["hi"] < 0 else "includes 0"
    return f"| {name} | {ci['diff']:+.2f}{unit} | [{ci['lo']:+.2f}, {ci['hi']:+.2f}] | {sig} |"


def verdict(ci: dict) -> str:
    if not np.isfinite(ci["lo"]):
        return "could not be estimated"
    if ci["lo"] > 0:
        return "better at 95%"
    if ci["hi"] < 0:
        return "worse at 95%"
    return "not distinguishable from zero"


FUNDAMENTALS = ("last_eps_surprise_pct", "analyst_net_change")


def cov_note(feature: str, pct: float) -> str:
    if pct >= 50:
        return ""
    if feature in FUNDAMENTALS:
        return " ⚠ mostly missing, effectively unusable (Finnhub free tier: recent periods only)"
    return " ⚠ mostly missing"


def write_report(path: Path, ctx: dict) -> None:
    fc, tm, trm, cis, rcis = ctx["feature_check"], ctx["test_metrics"], ctx["train_metrics"], ctx["cis"], ctx["roc_cis"]
    win, sp = ctx["win_rates"], ctx["split"]
    auc_txt = f"{fc['cv_auc']:.3f}" if np.isfinite(fc["cv_auc"]) else "n/a"
    signal = np.isfinite(fc["cv_auc"]) and fc["perm_p"] < 0.05 and fc["cv_auc"] > 0.55
    n_days = int(tm.loc["A", "days"])

    corr = fc["correlations"].head(10)
    corr_md = "\n".join(
        ["| feature | Spearman ρ with ret_pct | p | Pearson r | single-feature AUC |", "|---|---|---|---|---|"]
        + [f"| {r.feature} | {r.spearman:+.3f} | {r.spearman_p:.3f} | {r.pearson:+.3f} | {r.single_feature_auc:.3f} |"
           for r in corr.itertuples() if np.isfinite(r.spearman)])
    pi = ctx["perm_importance"]
    pi_md = "\n".join(
        ["| feature | Sharpe drop when shuffled | mean abs change in chosen multiplier | P&L drop $ |",
         "|---|---|---|---|"]
        + [f"| {r.feature} | {r.sharpe_drop:+.2f} ± {r.sharpe_drop_sd:.2f} | {r.mean_abs_mult_change:.3f} | "
           f"{r.pnl_drop:+,.0f} |" for r in pi.itertuples()])
    sq = ctx["size_q_test"].groupby("quartile", observed=True)[
        ["conviction", "mean_ret_pct", "win_rate", "chosen_mult", "zero_share", "trades"]].mean()
    sq_md = "\n".join(
        ["| conviction quartile (test, all trades) | mean conviction | mean ret % | win rate | PPO avg mult | "
         "share sized 0x | trades |", "|---|---|---|---|---|---|---|"]
        + [f"| {q} | {r.conviction:.2f} | {r.mean_ret_pct:+.2f} | {100 * r.win_rate:.0f}% | {r.chosen_mult:.2f} | "
           f"{100 * r.zero_share:.0f}% | {r.trades:.0f} |" for q, r in sq.iterrows()])
    funnel = ctx["funnel"]
    skip = ("z_stats", "split_time", "missing_filled_with_train_mean", "coverage_pct", "context_prompt_versions",
            "context_avg_tools_called", "context_avg_llm_calls",
            "context_models", "extra_features")
    funnel_md = (", ".join(f"{k.replace('_', ' ')} {v}" for k, v in funnel.items() if k not in skip)
                 if funnel else "n/a (synthetic run)")
    split_md = (f"posts 1-{sp['train_posts']} train and {sp['train_posts'] + 1}-{sp['posts']} test"
                if isinstance(sp["train_posts"], int) else "oldest days train, newest days test")
    pv = funnel.get("context_prompt_versions") or {}
    pv_md = ", ".join(f"`{k}` {v}" for k, v in pv.items()) or "not recorded"
    conv_md = "\n".join(
        f"| {w} | {int(r.trades)} | {r.p10:.2f} | {r.p25:.2f} | {r.p50:.2f} | {r.p75:.2f} | {r.p90:.2f} | "
        f"{100 * r.below_cut:.0f}% | {100 * r.flagged:.0f}% | {100 * r.b_zero:.0f}% |"
        for w, r in ctx["conviction"].iterrows())
    spread = ctx["spread"]
    spread_md = "\n".join(f"| {g} | {m} | {int(r.seeds)} | {r['mean']:+.2f} | {r.sd:.2f} | {r['min']:+.2f} | {r['max']:+.2f} |"
                           for (g, m), r in spread.iterrows()) if len(spread) else "| n/a | | | | | | |"
    n_seeds_txt = f"{ctx['n_seeds']} times" if ctx["n_seeds"] > 1 else "once"
    seeds_txt = ", ".join(map(str, ctx["seeds"]))
    roc_level_md = "\n".join(
        f"| {k} | {v['roc']:+.2f} | " + (f"[{v['lo']:+.2f}, {v['hi']:+.2f}]" if np.isfinite(v["lo"]) else "n/a") + " |"
        for k, v in ctx["roc_levels"].items())
    obs = set(env_features())
    earn_obs = "an RL input" if "earnings_within_hold" in obs else "computed, but no longer in the RL observation"
    fund_obs = ("both are RL inputs" if {"last_eps_surprise_pct", "analyst_net_change"} <= obs
                else "they are no longer in the RL observation; only step 0 and the coverage table use them")
    al = ctx.get("alphas") or {}
    alpha_note = ("; alpha hit the grid maximum of 1e4, i.e. maximum shrinkage was still best on train, which is "
                  "itself the finding: predictions ≈ constant, so D's quintile sizing ranks trades by near-zero "
                  "differences" if al and max(al.values()) >= 1e4 else "")
    extra_arms_md = (
        f"""- C_lean (requested by the user): the same BC + PPO recipe, seeds and steps as C, but the network sees only
  {len(LEAN_FEATURES)} features chosen by the user a priori (not selected on returns): {', '.join(f'`{c}`' for c in LEAN_FEATURES)},
  plus the 4 portfolio features.
- D_ridge / D_ridge_lean, the supervised baseline ("is RL needed?"): ridge regression of ret_pct on all table
  features (D_ridge) or on the lean list (D_ridge_lean), fit on train with alpha by leave-one-out CV on train
  (chosen alpha: {', '.join(f'{k} {v:g}' for k, v in al.items())}{alpha_note}). Size is set by the train quintile of the
  predicted return: bottom quintile 0x, then 0.5x, 1x, 1.5x, top 2x (mean about 1.0x on train). Deterministic, so one
  entry each.
""" if al else "")
    cm = funnel.get("context_models") or {}
    models_md = ", ".join(f"`{k}` {v}" for k, v in cm.items()) or "not recorded"
    ex = funnel.get("extra_features") or []
    in_obs = [c for c in ex if c in env_features()]
    extra_md = (f"Extras requested by the user (beyond the 18 SPEC section 10 features): {', '.join(f'`{c}`' for c in ex)}. "
                "Fundamentals come from the latest SEC 10-Q/10-K accepted before posted_at (ratios clipped to ±2; no "
                "filing, e.g. ETFs → 0 with has_fundamentals = 0). News sentiment is an LLM read of the same pre-post "
                "headlines, signed so + favours the trade (no headlines → neutral 0). Market extras (`analysis/market_extras.py`) "
                "are known at the fill: premarket relative volume, fill vs 20/50-day SMA, VIX level and 5-day change, "
                "sector-ETF 5/20-day returns and the stock's 20-day return vs its sector. `days_to_earnings_est` is an "
                "**estimate** (last 10-Q/10-K filing + 91 days), not a real earnings calendar. In the RL observation: "
                f"{', '.join(f'`{c}`' for c in in_obs) or 'none'}; all are in step 0 and the coverage table.\n"
                if ex else "")
    extra_md = "- " + extra_md if extra_md else ""
    at = funnel.get("context_avg_tools_called")
    tools_md = f"{at:.1f}" if at is not None else "n/a"
    lc = funnel.get("context_avg_llm_calls")
    calls_md = f"{lc:.1f}" if lc is not None else "n/a"
    multi_md = " Conviction therefore does not come from one fixed model." if len(cm) > 1 else ""
    context_md = (f"""- Context agent: a tool-calling loop in which the model chooses its point-in-time tools (requests can be
  batched), as SPEC section 9 specifies. Prompt versions in this run: {pv_md}. Per setup ({CONTEXT_VERSION} rows): {calls_md}
  LLM calls on average (`data/context_models.jsonl`) and {tools_md} tool calls (`tools_called`). Models used
  (setups per model, a row can use several): {models_md}.{multi_md}
""" if funnel else "")
    cov = funnel.get("coverage_pct") or {}
    cov_md = ("\n".join(["| feature | coverage (share of trades with a real value) |", "|---|---|"]
                         + [f"| {k} | {v:.1f}%{cov_note(k, v)} |" for k, v in cov.items()])
              if cov else "n/a (synthetic run)")

    def arm_sentence(m):
        return ", ".join(f"{k} {m.loc[k, 'sharpe']:.2f}" for k in ARMS if k in m.index)

    def roc_sentence(m):
        return ", ".join(f"{k} {m.loc[k, 'roc_pct']:+.2f}%" for k in ARMS if k in m.index)

    best = max(ARMS, key=lambda k: tm.loc[k, "sharpe"] if k in tm.index else -np.inf)
    any_beat = any(verdict(cis[f"{x}-A"]) == "better at 95%" for x in ARMS if f"{x}-A" in cis)
    summary = [
        f"- **Bottom line.** Every arm lost money out of sample (test ROC from {tm.loc[[k for k in ARMS if k in tm.index], 'roc_pct'].min():+.2f}% "
        f"to {tm.loc[[k for k in ARMS if k in tm.index], 'roc_pct'].max():+.2f}% of capital deployed). "
        + ("No sizing method beat plain 1.0x sizing (A) at 95% confidence"
           if not any_beat else "At least one method beat A at 95% (see below)")
        + f"; the best test Sharpe was {best} ({tm.loc[best, 'sharpe']:.2f})."
        + (" The setups have negative expectancy under the SPEC exits" if tm.loc["A", "roc_pct"] < 0 else "")
        + ("; the features show no detectable win/loss signal (step 0), so there is little for a sizer to exploit"
           if not signal else "")
        + ("; PPO's large in-sample gains do not carry over to test (memorization)."
           if trm.loc["C", "sharpe"] - tm.loc["C", "sharpe"] > trm.loc["A", "sharpe"] - tm.loc["A", "sharpe"] + 0.5
           else "."),
        f"- **Is there signal?** Step 0 on the train window: cross-validated AUC for win/loss = **{auc_txt}** "
        f"(label-permutation p = {fc['perm_p']:.2f}; 95th percentile of the null = {fc['perm_null_95']:.3f}). "
        + ("That beats chance, so a sizer has something to learn." if signal else
           "**That is not meaningfully better than chance: there is little or no signal to learn, so arm C should be "
           "expected to match arm A at best, not beat it.**"),
        f"- **Win rate vs break-even.** The fixed exits (+{100 * settings.tp_pct:.0f}% target / "
        f"−{100 * settings.sl_pct:.0f}% stop) need a win rate above **{100 * BREAKEVEN_WIN_RATE:.1f}%** to break "
        f"even before costs. All filled trades (arm A) won **{100 * win['train']:.1f}%** in train and "
        f"**{100 * win['test']:.1f}%** in test.",
        f"- **Test window (out-of-sample, {n_days} sessions, {int(tm.loc['A', 'candidates'])} filled trades).** "
        f"Sharpe of daily dollar P&L: {arm_sentence(tm)}. Return on capital deployed: {roc_sentence(tm)}. Total P&L "
        f"A ${tm.loc['A', 'total_pnl']:+,.0f}, B ${tm.loc['B', 'total_pnl']:+,.0f}, "
        f"C ${tm.loc['C', 'total_pnl']:+,.0f} (C = mean of {ctx['n_seeds']} seed{'s' * (ctx['n_seeds'] > 1)}).",
        f"- **Is the difference real?** Paired block bootstrap on test Sharpe: the context rule (B − A) is "
        f"{verdict(cis['B-A'])}; PPO vs the rule (C − B) is {verdict(cis['C-B'])}; PPO vs no filtering (C − A) is "
        f"{verdict(cis['C-A'])}. On return on capital: B − A {verdict(rcis['B-A'])}, C − B {verdict(rcis['C-B'])}, "
        f"C − A {verdict(rcis['C-A'])}. With ~{n_days} test sessions these intervals are wide; treat point "
        "estimates as anecdotal.",
        f"- **In-sample vs out-of-sample.** C's Sharpe is {trm.loc['C', 'sharpe']:.2f} on train vs "
        f"{tm.loc['C', 'sharpe']:.2f} on test (A: {trm.loc['A', 'sharpe']:.2f} vs {tm.loc['A', 'sharpe']:.2f}). "
        + ("A train-over-test gap for C much larger than A's is the overfitting signature."
           if trm.loc["C", "sharpe"] - tm.loc["C", "sharpe"] > trm.loc["A", "sharpe"] - tm.loc["A", "sharpe"] + 0.5
           else "No train/test gap beyond what arm A itself shows."),
    ]
    if trm.loc["C", "win_rate"] > trm.loc["A", "win_rate"] + 0.05 and tm.loc["C", "win_rate"] < trm.loc["C", "win_rate"] - 0.05:
        summary.append(
            f"- **Memorization.** In-sample, the trades C chose to take won {100 * trm.loc['C', 'win_rate']:.0f}% vs "
            f"{100 * trm.loc['A', 'win_rate']:.0f}% for all trades; out-of-sample {100 * tm.loc['C', 'win_rate']:.0f}% "
            f"vs {100 * tm.loc['A', 'win_rate']:.0f}%. With the SPEC budget ({ctx['steps']:,} steps on "
            f"{int(trm.loc['A', 'candidates'])} train trades) the policy can learn to recognize individual train "
            "trades by their feature values, which does not transfer.")
    if "D_ridge" in tm.index:
        summary.append(
            f"- **Is RL needed?** Supervised baseline D_ridge (ridge-predicted return → quintile size): test Sharpe "
            f"{tm.loc['D_ridge', 'sharpe']:.2f}, ROC {tm.loc['D_ridge', 'roc_pct']:+.2f}%; D_ridge_lean "
            f"{tm.loc['D_ridge_lean', 'sharpe']:.2f} / {tm.loc['D_ridge_lean', 'roc_pct']:+.2f}%. PPO vs ridge on the same "
            f"inputs: C − D_ridge Sharpe {verdict(cis['C-D_ridge'])}; C_lean − D_ridge_lean "
            f"{verdict(cis['C_lean-D_ridge_lean'])}. C_lean (PPO on user-chosen lean features) test Sharpe "
            f"{tm.loc['C_lean', 'sharpe']:.2f}, ROC {tm.loc['C_lean', 'roc_pct']:+.2f}%.")
    bud = ctx["budget"]
    summary.append(
        f"- **Cv (step budget picked on a train-only validation slice).** Chosen budget: **{bud['budget']:,} steps**"
        + (" (= BC only, i.e. 1.0x everywhere: PPO never beat the baseline on validation)" if bud["budget"] == 0
           else "")
        + f". Test Sharpe {tm.loc['Cv', 'sharpe']:.2f}, ROC {tm.loc['Cv', 'roc_pct']:+.2f}%; Sharpe vs B "
        f"{verdict(cis['Cv-B'])}, vs A {verdict(cis['Cv-A'])}.")

    if ctx.get("exit_study"):
        summary.append(
            "- **Exit parameters.** A separate train-only grid search over take-profit / stop / max-hold (section "
            "below) found no setting that robustly beats the SPEC's +1% / −5% / 5 sessions out of sample, so every "
            "arm keeps the SPEC exits.")

    md = f"""# Results: tweet-driven setups, context rule and PPO sizer

_Generated by `python -m eval.run` on {time.strftime('%Y-%m-%d %H:%M')}. Data: {ctx['data_label']}._

## Summary

{chr(10).join(summary)}

## Pipeline funnel

{funnel_md}.

Split: chronological by post time, {split_md} (the newest {100 * sp['test_frac']:.1f}%). {ctx['purged']} train trades still open when the first test post appeared
were **purged** (their outcomes weren't knowable at the split). Similar-setup stats:
{funnel.get('similar_source', 'synthetic')}.

Feature coverage. Missing values are filled with the train mean, so a mostly-missing feature is close to a constant
and the policy can't learn from it. news_count_48h is missing (not 0) when that Alpaca news window was never cached.

{cov_md}

## Step 0: feature check (train window only, n = {fc['n']}, win rate {100 * fc['win_rate']:.1f}%)

Logistic regression (L2, standardized inside each fold), win vs loss, 5 chronological folds:
pooled out-of-fold AUC **{auc_txt}**, per-fold {', '.join(f'{x:.2f}' for x in fc['fold_aucs']) or 'n/a'};
label-permutation p = {fc['perm_p']:.3f}.

Strongest single-feature associations (sorted by |Spearman ρ|; portfolio features as seen under arm A). Read
Spearman with care: ret_pct is two clusters (target hits all ≈ +1%, stops ≈ −5%), so rank correlation can be large
from tiny cost/fill differences inside the winner cluster (e.g. `bias`: ρ −0.43 but Pearson ≈ 0 and AUC ≈ 0.5).
Pearson and the single-feature AUC are the economically relevant columns.

{corr_md}

## Test window: out-of-sample

{_fmt_table(tm, METRIC_COLS)}

Base position $100 per trade; multiplier in {{{', '.join(f'{m:g}' for m in SIZE_MULTS)}}}. Sharpe = annualized
(√252) Sharpe of daily dollar P&L, booked on the exit date. ROC = total P&L ÷ total dollars put into trades. Win
rate, average return and trade count use trades actually taken (multiplier > 0); average multiplier is over all
filled trades. Returns include costs. C = mean over seeds of each metric (Sharpe seed SD
{tm.loc['C', 'sharpe_seed_sd']:.2f}).

### PPO across seeds (test)

Each PPO arm was trained {n_seeds_txt} on the same train split (seeds {seeds_txt}); each seed's frozen policy was
evaluated once on test (rows "C seed k" above). Spread across seeds:

| arm | metric | seeds | mean | SD | min | max |
|---|---|---|---|---|---|---|
{spread_md}

Fixed-sizing baselines for comparison: A Sharpe {tm.loc['A', 'sharpe']:.2f}, ROC {tm.loc['A', 'roc_pct']:+.2f}%;
B Sharpe {tm.loc['B', 'sharpe']:.2f}, ROC {tm.loc['B', 'roc_pct']:+.2f}%.

### Return on capital deployed, 95% bootstrap CI per method (test, 5-day blocks, 5,000 resamples)

| method | ROC % | 95% CI |
|---|---|---|
{roc_level_md}

### What arm B's rule sees: conviction distribution

| window | trades | p10 | p25 | median | p75 | p90 | conviction < {MIN_CONVICTION} | earnings flag | B sizes to 0x |
|---|---|---|---|---|---|---|---|---|---|
{conv_md}

The 0.4 cutoff is fixed by SPEC, not tuned. If most convictions fall below it, B is mostly "don't trade", and its
Sharpe/ROC rest on the few trades it keeps.

### Block bootstrap, 95% CIs (paired, 5-day blocks, 5,000 resamples, test days)

| difference | point | 95% CI | |
|---|---|---|---|
{chr(10).join(ci_line(f'Sharpe({x}) − Sharpe({y})', cis[f'{x}-{y}']) for x, y in PAIRS if f'{x}-{y}' in cis)}
{chr(10).join(ci_line(f'ROC({x}) − ROC({y}), pct pts', rcis[f'{x}-{y}']) for x, y in PAIRS if f'{x}-{y}' in rcis)}

PPO arms' daily P&L here is the average across seeds.

## Train window: in-sample, for comparison only

{_fmt_table(trm, METRIC_COLS)}

PPO was trained on these trades, so C's train numbers are optimistic by construction.

## What did PPO learn?

![size by conviction](size_by_conviction.png)

{sq_md}

Permutation importance (arm C, test window): shuffle one feature across trades, re-run every seed's frozen policy,
record the Sharpe drop ({ctx['perm_reps']} shuffles per feature). Positive = the policy relied on it profitably.
Features that are mostly missing (coverage table) are near-constant after the train-mean fill, so a ~0 importance
for them is expected and says nothing about whether the underlying quantity matters.

{pi_md}

![equity curves](equity_curves.png)

## How this was run

- Unlimited bankroll, no portfolio caps, nothing skipped: every filled trade is in every arm. Arms share the same
  trades and simulated outcomes and differ only in the multiplier.
- A: 1.0x ($100) on every trade. B: 0x when context conviction < {MIN_CONVICTION} or the context agent's
  `earnings_within_hold` flag is set (the flag, not feature #8; see Limitations), else 1.0x.
- C: BC warm start to 1.0x, then PPO ({ctx['steps']:,} steps, 20-day episodes) on **all train** trades, seeds
  {', '.join(map(str, ctx['seeds']))}. Conviction and flags are inputs, so PPO can choose 0x. The greedy
  (argmax) policy is evaluated. Feature scaling is fit on train only.
{extra_arms_md}- Cv (extra, not in SPEC): identical to C except the PPO step budget. The last 25% of train days
  ({bud['val_trades']} trades) are held out, PPO is fit on the rest ({bud['fit_trades']} trades, purged at the
  boundary), and each budget is scored by total env reward on the held-out slice, averaged over seeds:
  {', '.join(f"{b:,}: {v:+.2f}" for b, v in bud['val_reward'].items())}. Each seed is then retrained on all train
  trades with the winning budget. The test window plays no part.
{context_md}{extra_md}- The test window is touched once, at the end. All selection happens inside train: the B threshold (0.4) and
  flag rule are fixed by SPEC, not tuned; Cv's step budget is picked on a held-out tail of train; every seed is
  reported (no seed picking) and each uses its final checkpoint. PPO hyperparameters are the SPEC defaults,
  validated on CartPole (`reports/cartpole_check.png`). Exits stay at the SPEC's +1% / −5% / 5 sessions in
  every arm.

{ctx['exit_study']}## Limitations (SPEC section 12, plus what this run adds)

- **Small sample.** {funnel.get('posts', 'n/a')} posts, {funnel.get('setups', 'n/a')} setups,
  {int(tm.loc['A', 'candidates'])} filled test trades over {n_days} sessions, so confidence intervals are wide. A
  2×64 MLP trained for {ctx['steps']:,} steps on about a thousand trades can memorize them; RL overfitting is the
  main risk, and the train-vs-test comparison above is the check.
- **LLM look-ahead.** The context agent's model may have seen news from the test period in pre-training, so the
  lift from conviction (B, and C's use of it) may be optimistic. Only live paper trading after the model's
  knowledge cutoff fully tests it.
- **One source, minute resolution.** All setups come from one X account. Fills are simulated on 1-minute bars
  with a trade-through rule and no queue modeling. Regular session only; overnight gaps fill at the next open.
- **Exit asymmetry.** +1% / −5% exits need a win rate above {100 * BREAKEVEN_WIN_RATE:.1f}%; a sizer can only
  reweight trades, not change the payoff.
- **Unlimited bankroll.** No capital constraint, so the arms can deploy very different totals (see $ deployed and
  peak $ open). ROC and Sharpe are scale-free, but a real account would have to fund the peak.
- **Earnings risk is approximate and under-detected.** Two separate signals: feature #8 `earnings_within_hold`
  ({earn_obs}) comes from the simulator's exact earnings-calendar dates and is set on very few trades
  ({ctx['earn']['feature']} of {ctx['earn']['n']} here), since there is no free point-in-time calendar. Arm B's rule
  uses the context agent's `earnings_within_hold` flag ({ctx['earn']['flag']} of {ctx['earn']['n']}), which is broader:
  without a calendar date it estimates the next report as the last report + 91 days and flags ±7 days around the
  hold window. Neither is a true point-in-time schedule.
- **Fundamentals mostly missing.** `last_eps_surprise_pct` and `analyst_net_change` are computed because SPEC
  section 10 lists them ({fund_obs}), but Finnhub's free tier only returns recent quarters and months, and full history is
  premium (ruled out by SPEC section 4). Posts span several years, so most trades have no value (see the
  coverage table). Missing values are filled with the train mean, which makes both features effectively
  constant and unusable. Permutation importance near 0 for them is expected and is **not** evidence that
  fundamentals carry no signal.
- **News source.** `news_count_48h` counts Alpaca (Benzinga) headlines, not Finnhub's as SPEC section 4 says:
  Finnhub's free tier returns no company news before about 2025-11, so a Finnhub count would be zero for most of
  the train window and jump near the test window, a fake regime shift. Alpaca covers 2021-2026 but caps each
  48-hour window at 50 headlines.
- **Feature fallbacks.** Similar-setup stats fall back to same-ticker history when pgvector is unavailable; past
  earnings dates are partly inferred from volume spikes (market.pit); missing values are filled with the train
  mean (counts above).
"""
    path.write_text(md)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", type=Path, default=DATA_DIR / "features.parquet")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--perm-reps", type=int, default=5)
    ap.add_argument("--no-cv", action="store_true", help="skip the Cv budget-selection arm")
    ap.add_argument("--no-extra-arms", action="store_true", help="skip C_lean / D_ridge / D_ridge_lean")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if a.synthetic:
        df, funnel, label = synthetic_features(), {}, "rl.synthetic (planted signal), NOT real data"
        out_dir = a.out or REPORTS_DIR / "synthetic"
    else:
        df = pd.read_parquet(a.features)
        meta = a.features.with_name("features_meta.json")
        funnel = json.loads(meta.read_text()) if meta.exists() else {}
        label = str(a.features)
        out_dir = a.out or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    train = df[df["split"] == "train"].sort_values("entry_time").reset_index(drop=True)
    test = df[df["split"] == "test"].sort_values("entry_time").reset_index(drop=True)
    if train.empty or test.empty:
        raise SystemExit(f"need both train and test trades (train={len(train)}, test={len(test)})")
    print(f"train {len(train)} trades, test {len(test)} trades, purged {int((df['split'] == 'purged').sum())}")
    if "post_rank" in df and funnel:
        split = {"posts": funnel["posts"], "train_posts": funnel["train_posts"],
                 "test_frac": funnel["test_posts"] / max(funnel["posts"], 1)}
    else:
        split = {"posts": "n/a", "train_posts": "n/a", "test_frac": 0.2}

    # Step 0
    extra = [c for c in EXTRA_FEATURES if c in train and c not in env_features()]
    fc_cols = [*dict.fromkeys([*FEATURES, *[c for c in env_features() if c in train], *extra]), *port_features()]
    fc = feature_check(portfolio_features_under_a(train), fc_cols)
    print(f"step 0: CV AUC {fc['cv_auc']:.3f} (perm p {fc['perm_p']:.3f})")

    # PPO on all train trades: C with the SPEC budget, Cv with a budget chosen on train-only validation
    sizers = []
    for s in a.seeds:
        t0 = time.time()
        sizers.append(train_sizer(train, s, a.steps))
        print(f"seed {s}: trained in {time.time() - t0:.0f}s, bc p(1.0x)={sizers[-1].bc['bc_p_target']:.2f}")
    groups = {"C": sizers}
    if a.no_cv:
        budget = {"budget": a.steps, "val_reward": {}, "fit_trades": 0, "val_trades": 0}
        groups["Cv"] = sizers
    else:
        budget = select_budget(train, a.seeds)
        print(f"Cv: validation reward by budget {budget['val_reward']} -> {budget['budget']}")
        groups["Cv"] = [train_sizer(train, s, budget["budget"]) for s in a.seeds]

    if not a.no_extra_arms:
        groups["C_lean"] = []
        for s in a.seeds:
            t0 = time.time()
            groups["C_lean"].append(train_lean_ppo(train, s, a.steps))
            print(f"C_lean seed {s}: trained in {time.time() - t0:.0f}s")
        groups["D_ridge"] = [fit_ridge(train)]
        groups["D_ridge_lean"] = [fit_ridge(train, cols=LEAN_FEATURES)]
        alphas = {g: float(groups[g][0].model.alpha_) for g in ("D_ridge", "D_ridge_lean")}
        print(f"ridge alphas (LOO-CV on train): {alphas}")

    train_res, test_res = run_arms(train, groups), run_arms(test, groups)
    tm, trm = metrics_table(test_res), metrics_table(train_res)
    d, dep = test_res["daily"], test_res["dep"]
    pairs = [(x, y) for x, y in PAIRS if x in d and y in d]
    cis = {f"{x}-{y}": sharpe_diff_ci(d[x], d[y]) for x, y in pairs}
    roc_cis = {f"{x}-{y}": roc_diff_ci(d[x], dep[x], d[y], dep[y]) for x, y in pairs}
    roc_levels = {k: roc_ci(d[k], dep[k]) for k in d}
    for g in test_res["seeds"]:
        for sd in test_res["seeds"][g]:
            roc_levels[f"{g} seed {sd}"] = roc_ci(test_res["seed_daily"][g][sd], test_res["seed_dep"][g][sd])
    start, end = window(test)
    pi = permutation_importance(sizers, test, env_features(), lambda t: daily_pnl(t, start, end), n_rep=a.perm_reps)
    size_q_train, size_q_test = size_by_conviction(train_res), size_by_conviction(test_res)

    both = pd.concat([train, test])
    flag_col = "flag_earnings_within_hold" if "flag_earnings_within_hold" in both else "earnings_within_hold"
    earn = {"n": len(both), "feature": int((both["earnings_within_hold"] >= 0.5).sum()),
            "flag": int((both[flag_col] >= 0.5).sum())}
    win = {"train": float((train["ret_pct"] > 0).mean()), "test": float((test["ret_pct"] > 0).mean())}
    tp = split["train_posts"]
    titles = ((f"Train window, posts 1-{tp} (in-sample)", f"Test window, posts {tp + 1}-{split['posts']} (out-of-sample)")
              if isinstance(tp, int) else ("Train window (in-sample)", "Test window (out-of-sample)"))
    plot_equity(train_res, test_res, out_dir / "equity_curves.png", titles)
    plot_size_by_conviction(size_q_train, size_q_test, out_dir / "size_by_conviction.png")
    ctx = dict(feature_check=fc, test_metrics=tm, train_metrics=trm, cis=cis, roc_cis=roc_cis, perm_importance=pi,
               size_q_test=size_q_test, funnel=funnel, data_label=label, steps=a.steps, seeds=a.seeds,
               n_seeds=len(a.seeds), win_rates=win, purged=int((df["split"] == "purged").sum()), budget=budget,
               split=split, perm_reps=a.perm_reps, earn=earn,
               conviction=conviction_profile({"train": train, "test": test}), roc_levels=roc_levels,
               spread=seed_spread(tm), alphas=alphas if not a.no_extra_arms else {})
    study = REPORTS_DIR / "exit_study.md"  # optional train-only exit-parameter study (another instance's output)
    ctx["exit_study"] = (f"## Exit-parameter study (train only; arms above keep SPEC exits)\n\n"
                         f"_Written by a separate analysis (analysis/), embedded unchanged. Its fill counts were "
                         f"computed independently and may differ slightly from this report's {len(train)} train / "
                         f"{len(test)} test._\n\n{study.read_text().strip()}\n\n"
                         if study.exists() and not a.synthetic else "")
    write_report(out_dir / "results.md", ctx)
    (out_dir / "results.json").write_text(json.dumps({
        "test_metrics": tm.to_dict(orient="index"), "train_metrics": trm.to_dict(orient="index"),
        "bootstrap_sharpe": cis, "bootstrap_roc": roc_cis, "bootstrap_roc_levels": roc_levels,
        "seed_spread": [{"arm": g, "metric": m, **r} for (g, m), r in ctx["spread"].to_dict(orient="index").items()], "cv_budget": budget,
        "step0": {k: v for k, v in fc.items() if k != "correlations"},
        "step0_correlations": fc["correlations"].to_dict(orient="records"),
        "permutation_importance": pi.to_dict(orient="records"), "win_rates": win, "split": split,
        "size_by_conviction_test": size_q_test.to_dict(orient="records"),
        "conviction_profile": ctx["conviction"].to_dict(orient="index"),
    }, indent=2, default=float))
    print(tm[list(METRIC_COLS)].round(3).to_string())
    for k, v in cis.items():
        print(f"Sharpe {k}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    print(f"wrote {out_dir / 'results.md'}")


if __name__ == "__main__":
    main()
