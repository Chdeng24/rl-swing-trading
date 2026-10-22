Train = oldest 80% of posts (483 posts, 1129 filled trades); test = newest 20% (240 filled trades). Every one of the 210 exit combinations (7 take-profits × 6 stops × 5 max holds) was re-simulated with the pipeline's own fill rules; the entry is unchanged, so every combination trades exactly the same fills. The baseline cell reproduces `sim_trades.parquet` for 100.0% of trades.

**Objective: expectancy, not win rate.** With a +TP / −SL bracket the break-even win rate is SL ÷ (SL + TP) before costs. Maximizing win rate alone picks a tiny target and a wide stop (TP 0.5% / SL 10% / hold 5: win rate 92.0%, expectancy -0.081% per trade).

### Train results (selection data)

| exits | trades | win rate | breakeven win rate (pre-cost) | expectancy / trade | total $ (flat $100) | Sharpe |
|---|---|---|---|---|---|---|
| TP 1% / SL 5% / hold 5 | 1129 | 81.7% | 83.3% | -0.057% | $-64 | -0.31 | ← SPEC
| TP 0.75% / SL 10% / hold 3 | 1129 | 87.7% | 93.0% | +0.061% | $+69 | +0.36 |
| TP 0.75% / SL 7% / hold 5 | 1129 | 88.4% | 90.3% | +0.057% | $+65 | +0.35 |
| TP 0.75% / SL 7% / hold 3 | 1129 | 86.6% | 90.3% | +0.049% | $+56 | +0.31 |
| TP 0.75% / SL 10% / hold 5 | 1129 | 89.6% | 93.0% | +0.045% | $+51 | +0.24 |
| TP 0.75% / SL 10% / hold 1 | 1129 | 81.7% | 93.0% | +0.033% | $+37 | +0.23 |
| TP 0.75% / SL 10% / hold 2 | 1129 | 84.9% | 93.0% | +0.026% | $+30 | +0.17 |
| TP 0.75% / SL 5% / hold 5 | 1129 | 86.1% | 87.0% | +0.022% | $+25 | +0.15 |
| TP 0.75% / SL 5% / hold 3 | 1129 | 84.9% | 87.0% | +0.020% | $+23 | +0.15 |

Full grid: `reports/exit_grid_train.csv`. Heatmap at the picked hold: `reports/exit_heatmap.png`.

### Validation inside train

Walk-forward (expanding window, 5 chronological folds): pick the best combination on the earlier folds, score it on the next fold.

| fold | trades | picked on earlier folds | picked, on this fold | SPEC 1/5/5, on this fold | best possible on this fold |
|---|---|---|---|---|---|
| 1 | 226 | TP 5% / SL 10% / hold 5 | -0.065% | -0.290% | +0.250% |
| 2 | 225 | TP 5% / SL 10% / hold 5 | -0.287% | +0.056% | +0.265% |
| 3 | 226 | TP 5% / SL 10% / hold 5 | -0.410% | -0.070% | +0.234% |
| 4 | 226 | TP 0.75% / SL 10% / hold 3 | +0.119% | +0.047% | +0.597% |

Block bootstrap (1000 resamples of 5-trading-day blocks of train): how often each combination comes out on top, and how much the in-sample winner beats the SPEC exits.

| combination | share of resamples where it's best |
|---|---|
| TP 5% / SL 10% / hold 5 | 23.1% |
| TP 5% / SL 10% / hold 3 | 12.3% |
| TP 0.75% / SL 10% / hold 3 | 10.0% |
| TP 0.75% / SL 7% / hold 5 | 9.6% |
| TP 0.75% / SL 10% / hold 1 | 5.5% |
| TP 5% / SL 5% / hold 5 | 5.0% |

Winner minus SPEC expectancy across resamples: median +0.186%, 95% interval [+0.042%, +0.462%] per trade. This is an in-sample (optimistic) gap: the winner is re-picked in every resample.

### Excursions (train fills)

Max favorable excursion within 5 sessions: median +4.18%, 75th percentile +8.41%; max adverse excursion: median -4.35%, 25th percentile -8.30%. See `reports/mfe_mae.png`.

### Test (touched once)

| exits | trades | win rate | breakeven win rate (pre-cost) | expectancy / trade | total $ (flat $100) | Sharpe |
|---|---|---|---|---|---|---|
| TP 1% / SL 5% / hold 5 | 240 | 78.8% | 83.3% | -0.239% | $-57 | -1.60 | ← SPEC
| TP 0.75% / SL 10% / hold 3 | 240 | 84.2% | 93.0% | -0.481% | $-115 | -2.97 | ← picked on train

Caveats: one grid search over 210 combinations on one tweet source is still a multiple-comparisons exercise; trust the walk-forward and test rows, not the best train row. Exits are not changed in arms A/B/C.
