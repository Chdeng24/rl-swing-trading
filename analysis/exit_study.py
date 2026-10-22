"""Exit-parameter study: which take-profit / stop / max-hold would have worked best? (train data only)

Re-simulates every filled trade under a grid of exits with the SAME fill rules as the pipeline
(sim.simulate.simulate_bars: trade-through limit fills, stop-first on the entry bar and on same-bar
conflicts, gap fills at the open, 5 bps slippage each side). The entry never changes, so the set of filled
trades is identical for every grid point; only the exit differs.

Discipline against overfitting:
  - Split by post, chronologically: oldest 80% of posts = train, newest 20% = test (same as eval/).
  - Everything is chosen on train: the grid table, walk-forward validation (expanding window over 5
    chronological folds), and a block bootstrap (5-trading-day blocks) for how stable the winner is.
  - Test is evaluated ONCE at the end, for the SPEC baseline and the single combination picked on train.

Objective is expectancy (average return per trade after costs = return on capital deployed at a flat
$100), not win rate: win rate alone is maximized by a tiny target and a huge stop, which loses money.

    python -m analysis.exit_study [--workers 12] [--boot 1000]

Writes data/exit_grid.parquet, reports/exit_study.md (a section embedded by eval/run.py),
reports/exit_heatmap.png and reports/mfe_mae.png.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.config import BARS_DIR, DATA_DIR, REPORTS_DIR, settings  # noqa: E402
from market.bars import has_minute, load_minute  # noqa: E402
from sim.simulate import MAX_HOLD_SESSIONS, hold_window, simulate_bars  # noqa: E402

log = logging.getLogger(__name__)

TP_GRID = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)
SL_GRID = (0.01, 0.02, 0.03, 0.05, 0.07, 0.10)
HOLD_GRID = (0, 1, 2, 3, 5)  # sessions after the entry day; 0 = exit at the entry day's close
COMBOS = list(itertools.product(TP_GRID, SL_GRID, HOLD_GRID))
BASELINE = (0.01, 0.05, 5)
TEST_FRAC = 0.2
N_FOLDS = 5
BLOCK_DAYS = 5


# --------------------------------------------------------------------------- simulation


def _one(order: dict) -> dict | None:
    """All grid outcomes for one order, plus max favorable / adverse excursion over the full hold."""
    td = date.fromisoformat(order["trade_date"])
    sessions = []
    for d in hold_window(td, MAX_HOLD_SESSIONS):
        if not has_minute(order["ticker"], d, BARS_DIR):
            break
        sessions.append(load_minute(order["ticker"], d, BARS_DIR))
    if not sessions or sessions[0].empty:
        return None
    base = simulate_bars(order["bias"], order["entry_limit"], sessions, *BASELINE[:2], max_hold=BASELINE[2])
    if base is None or not base.filled or len(sessions) < MAX_HOLD_SESSIONS + 1:
        return None  # unfilled, or the full 5-session window isn't on disk yet
    out = {"setup_id": order["setup_id"], "entry_time": base.entry_time}
    for tp, sl, hold in COMBOS:
        f = simulate_bars(order["bias"], order["entry_limit"], sessions, tp, sl, max_hold=hold)
        out[(tp, sl, hold)] = (f.ret_pct, f.exit_time.date().toordinal(), f.exit_reason)

    # Excursions from the fill, in the trade's favor (+) / against it (-), over entry day + 5 sessions.
    sgn = 1.0 if order["bias"] == "long" else -1.0
    hi = np.concatenate([s["high"].to_numpy(float) for s in sessions])
    lo = np.concatenate([s["low"].to_numpy(float) for s in sessions])
    start = base.entry_i  # entry is on sessions[0], so its index in the concatenation is the same
    fav = (hi[start:] if sgn > 0 else lo[start:]) / base.entry_px - 1
    adv = (lo[start:] if sgn > 0 else hi[start:]) / base.entry_px - 1
    out["mfe"], out["mae"] = float(np.max(sgn * fav)), float(np.min(sgn * adv))
    return out


def simulate_grid(orders: list[dict], workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as ex:
        res = [r for r in ex.map(_one, orders, chunksize=8) if r is not None]
    rows = []
    for r in res:
        for c in COMBOS:
            ret, exit_ord, reason = r[c]
            rows.append((r["setup_id"], r["entry_time"], *c, ret, exit_ord, reason, r["mfe"], r["mae"]))
    return pd.DataFrame(rows, columns=["setup_id", "entry_time", "tp", "sl", "hold", "ret", "exit_ord",
                                       "exit_reason", "mfe", "mae"])


# --------------------------------------------------------------------------- metrics


def summarize(g: pd.DataFrame) -> pd.DataFrame:
    """Per combo: trades, win rate, expectancy (mean ret = return on capital at flat $100), Sharpe of daily $."""
    def sharpe(df):
        daily = df.groupby("exit_ord")["ret"].sum() * 100
        span = np.arange(daily.index.min(), daily.index.max() + 1)
        daily = daily.reindex(span, fill_value=0.0)
        daily = daily[[date.fromordinal(int(d)).weekday() < 5 for d in daily.index]]
        return float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0

    out = g.groupby(["tp", "sl", "hold"]).apply(lambda df: pd.Series({
        "trades": len(df), "win_rate": (df["ret"] > 0).mean(), "expectancy": df["ret"].mean(),
        "total_dollars": df["ret"].sum() * 100, "sharpe": sharpe(df),
    }), include_groups=False).reset_index()
    out["breakeven_win_rate"] = out["sl"] / (out["sl"] + out["tp"])  # before costs
    return out


def pick(table: pd.DataFrame) -> tuple:
    best = table.sort_values(["expectancy", "sharpe"], ascending=False).iloc[0]
    return float(best["tp"]), float(best["sl"]), int(best["hold"])


def walk_forward(g: pd.DataFrame, order: pd.Series) -> pd.DataFrame:
    """Expanding window over N_FOLDS chronological folds of the TRAIN trades: pick on folds < k, score fold k."""
    folds = pd.qcut(order.rank(method="first"), N_FOLDS, labels=False)
    fold_of = dict(zip(order.index, folds))
    g = g.assign(fold=g["setup_id"].map(fold_of))
    rows = []
    for k in range(1, N_FOLDS):
        chosen = pick(summarize(g[g["fold"] < k]))
        held = g[g["fold"] == k]
        exp = held.groupby(["tp", "sl", "hold"])["ret"].mean()
        rows.append({"fold": k, "picked": chosen, "picked_expectancy": exp[chosen],
                     "baseline_expectancy": exp[BASELINE], "fold_best_expectancy": exp.max(),
                     "trades": held["setup_id"].nunique()})
    return pd.DataFrame(rows)


def block_bootstrap(g: pd.DataFrame, n_boot: int, seed: int = 0) -> tuple[pd.Series, np.ndarray]:
    """Resample trading days in BLOCK_DAYS blocks (trades on nearby days are correlated). Returns how often
    each combo has the best expectancy, and the per-resample (best - baseline) expectancy difference."""
    rng = np.random.default_rng(seed)
    days = np.sort(g["entry_day"].unique())
    piv = g.pivot_table(index="setup_id", columns=["tp", "sl", "hold"], values="ret")
    day_of = g.drop_duplicates("setup_id").set_index("setup_id")["entry_day"].reindex(piv.index).to_numpy()
    by_day = {d: np.flatnonzero(day_of == d) for d in days}
    n_blocks = int(np.ceil(len(days) / BLOCK_DAYS))
    X = piv.to_numpy()
    base_j = list(piv.columns).index(BASELINE)
    wins, diffs = np.zeros(X.shape[1]), np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max(1, len(days) - BLOCK_DAYS + 1), n_blocks)
        idx = np.concatenate([by_day[d] for s in starts for d in days[s:s + BLOCK_DAYS]])
        m = X[idx].mean(axis=0)
        j = int(np.nanargmax(m))
        wins[j] += 1
        diffs[b] = m[j] - m[base_j]
    return pd.Series(wins / n_boot, index=piv.columns).sort_values(ascending=False), diffs


# --------------------------------------------------------------------------- report


def pct(x, d=2):
    return f"{100 * x:+.{d}f}%"


def heatmap(table: pd.DataFrame, hold: int, path) -> None:
    t = table[table["hold"] == hold].pivot(index="sl", columns="tp", values="expectancy") * 100
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    lim = np.nanmax(np.abs(t.to_numpy()))
    im = ax.imshow(t.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    ax.set_xticks(range(len(t.columns)), [f"{100 * c:g}%" for c in t.columns])
    ax.set_yticks(range(len(t.index)), [f"{100 * r:g}%" for r in t.index])
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.iat[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("take-profit")
    ax.set_ylabel("stop-loss")
    ax.set_title(f"Train expectancy per trade (%, after costs), max hold {hold} sessions")
    fig.colorbar(im, ax=ax, label="% per trade")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def excursion_plot(ex: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(axes[0], "mfe", "Max favorable excursion"), (axes[1], "mae", "Max adverse excursion")]:
        x = np.clip(ex[col] * 100, -15, 15)
        ax.hist(x, bins=60, color="#4C78A8")
        for q in (0.25, 0.5, 0.75):
            ax.axvline(np.quantile(x, q), color="k", lw=0.8, ls="--")
        ax.set_title(f"{title} over 5 sessions (train fills, %)")
        ax.set_xlabel("% from fill (clipped at ±15)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    posts = pd.read_json(DATA_DIR / "raw_posts.jsonl", lines=True, dtype={"post_id": str})
    posts = posts.sort_values("posted_at").reset_index(drop=True)
    n_train = int(round(len(posts) * (1 - TEST_FRAC)))
    train_posts = set(posts["post_id"].iloc[:n_train])
    orders = [json.loads(line) for line in open(DATA_DIR / "orders.jsonl")]

    grid_path = DATA_DIR / "exit_grid.parquet"
    if grid_path.exists():
        g = pd.read_parquet(grid_path)
    else:
        g = simulate_grid(orders, a.workers)
        g.to_parquet(grid_path)
    g["split"] = np.where(g["setup_id"].str.split(":").str[0].isin(train_posts), "train", "test")
    g["entry_day"] = pd.to_datetime(g["entry_time"], utc=True).dt.tz_convert("America/New_York").dt.date

    # Consistency check: the baseline cell must reproduce the pipeline's own simulator output.
    sims = pd.read_parquet(DATA_DIR / "sim_trades.parquet").set_index("setup_id")["ret_pct"]
    b = g.query("tp == @BASELINE[0] and sl == @BASELINE[1] and hold == @BASELINE[2]").set_index("setup_id")["ret"]
    match = np.isclose(b, sims.reindex(b.index), atol=1e-6).mean()
    log.info("baseline cell matches sim_trades.parquet for %.1f%% of %d trades", 100 * match, len(b))

    train, test = g[g["split"] == "train"], g[g["split"] == "test"]
    table = summarize(train)
    chosen = pick(table)
    best_wr = table.sort_values(["win_rate", "expectancy"], ascending=False).iloc[0]
    order = train.drop_duplicates("setup_id").set_index("setup_id")["entry_time"]
    wf = walk_forward(train, order)
    freq, diffs = block_bootstrap(train, a.boot)
    test_table = summarize(test.query("(tp == @chosen[0] and sl == @chosen[1] and hold == @chosen[2]) or "
                                      "(tp == @BASELINE[0] and sl == @BASELINE[1] and hold == @BASELINE[2])"))
    table.to_csv(REPORTS_DIR / "exit_grid_train.csv", index=False)
    heatmap(table, chosen[2], REPORTS_DIR / "exit_heatmap.png")
    ex = train.drop_duplicates("setup_id")
    excursion_plot(ex, REPORTS_DIR / "mfe_mae.png")

    def row(t, c):
        r = t.query("tp == @c[0] and sl == @c[1] and hold == @c[2]").iloc[0]
        return (f"| TP {100 * c[0]:g}% / SL {100 * c[1]:g}% / hold {c[2]} | {int(r.trades)} | {100 * r.win_rate:.1f}% "
                f"| {100 * r.breakeven_win_rate:.1f}% | {pct(r.expectancy, 3)} | ${r.total_dollars:+,.0f} "
                f"| {r.sharpe:+.2f} |")

    hdr = ("| exits | trades | win rate | breakeven win rate (pre-cost) | expectancy / trade | total $ (flat $100) "
           "| Sharpe |\n|---|---|---|---|---|---|---|")
    top = table.sort_values("expectancy", ascending=False).head(8)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    md = [
        f"Train = oldest {100 * (1 - TEST_FRAC):.0f}% of posts ({n_train} posts, {train['setup_id'].nunique()} filled "
        f"trades); test = newest {100 * TEST_FRAC:.0f}% ({test['setup_id'].nunique()} filled trades). Every one of the "
        f"{len(COMBOS)} exit combinations ({len(TP_GRID)} take-profits × {len(SL_GRID)} stops × {len(HOLD_GRID)} max "
        f"holds) was re-simulated with the pipeline's own fill rules; the entry is unchanged, so every combination "
        f"trades exactly the same fills. The baseline cell reproduces `sim_trades.parquet` for "
        f"{100 * match:.1f}% of trades.",
        "",
        "**Objective: expectancy, not win rate.** With a +TP / −SL bracket the break-even win rate is SL ÷ (SL + TP) "
        "before costs. Maximizing win rate alone picks a tiny target and a wide stop "
        f"(TP {100 * best_wr.tp:g}% / SL {100 * best_wr.sl:g}% / hold {int(best_wr.hold)}: win rate "
        f"{100 * best_wr.win_rate:.1f}%, expectancy {pct(best_wr.expectancy, 3)} per trade).",
        "",
        "### Train results (selection data)",
        "",
        hdr,
        row(table, BASELINE) + " ← SPEC",
        *[row(table, (r.tp, r.sl, int(r.hold))) for r in top.itertuples()],
        "",
        f"Full grid: `reports/exit_grid_train.csv`. Heatmap at the picked hold: `reports/exit_heatmap.png`.",
        "",
        "### Validation inside train",
        "",
        f"Walk-forward (expanding window, {N_FOLDS} chronological folds): pick the best combination on the earlier "
        "folds, score it on the next fold.",
        "",
        "| fold | trades | picked on earlier folds | picked, on this fold | SPEC 1/5/5, on this fold "
        "| best possible on this fold |",
        "|---|---|---|---|---|---|",
        *[f"| {r.fold} | {r.trades} | TP {100 * r.picked[0]:g}% / SL {100 * r.picked[1]:g}% / hold {r.picked[2]} "
          f"| {pct(r.picked_expectancy, 3)} | {pct(r.baseline_expectancy, 3)} | {pct(r.fold_best_expectancy, 3)} |"
          for r in wf.itertuples()],
        "",
        f"Block bootstrap ({a.boot} resamples of {BLOCK_DAYS}-trading-day blocks of train): how often each "
        "combination comes out on top, and how much the in-sample winner beats the SPEC exits.",
        "",
        "| combination | share of resamples where it's best |",
        "|---|---|",
        *[f"| TP {100 * c[0]:g}% / SL {100 * c[1]:g}% / hold {c[2]} | {100 * v:.1f}% |" for c, v in freq.head(6).items()],
        "",
        f"Winner minus SPEC expectancy across resamples: median {pct(np.median(diffs), 3)}, 95% interval "
        f"[{pct(lo, 3)}, {pct(hi, 3)}] per trade. This is an in-sample (optimistic) gap: the winner is re-picked in "
        "every resample.",
        "",
        "### Excursions (train fills)",
        "",
        f"Max favorable excursion within 5 sessions: median {pct(ex['mfe'].median())}, "
        f"75th percentile {pct(ex['mfe'].quantile(0.75))}; max adverse excursion: median {pct(ex['mae'].median())}, "
        f"25th percentile {pct(ex['mae'].quantile(0.25))}. See `reports/mfe_mae.png`.",
        "",
        "### Test (touched once)",
        "",
        hdr,
        row(test_table, BASELINE) + " ← SPEC",
        row(test_table, chosen) + " ← picked on train",
        "",
        "Caveats: one grid search over 210 combinations on one tweet source is still a multiple-comparisons exercise; "
        "trust the walk-forward and test rows, not the best train row. Exits are not changed in arms A/B/C.",
    ]
    (REPORTS_DIR / "exit_study.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
