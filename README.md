# rl-swing-trading

Can reinforcement learning size the trades a public trader posts on X (@tradertvshawn's premarket #stickynote)?
**No: none of the sizing methods tested beat flat sizing out of sample, because the setups themselves have no edge.**

## Pipeline

1. **Ingest:** ~2,600 tweets → 604 text sticky notes (2021-10 → 2026-10) → **2,419 setups** parsed by an LLM.
2. **Simulate:** limit-order entries and exits on **7.7M one-minute bars** (Alpaca SIP, incl. premarket), with no
   look-ahead. Exits: +1% target / −5% stop / 5 sessions; 5 bps slippage per side. 1,378 setups filled.
3. **Context agent:** an agentic LLM loop with 5 point-in-time tools (news, earnings, analyst trend, daily context,
   similar past setups via **pgvector**). 4.8 tool calls per setup, run over all 2,419.
4. **Features:** 38 point-in-time features: technicals, financials from 10-Q/10-K filings, news sentiment, VIX,
   sector trend.
5. **Sizing:** **PPO from scratch** (PyTorch, behavior-cloning warm start, drawdown-penalized reward) vs flat
   sizing and ridge-regression baselines. Size = {0, 0.5, 1, 1.5, 2} × $100.
6. **Evaluation:** chronological 80/20 split (1,129 train / 249 test trades). All tuning is on train only, the test
   set is scored once, PPO runs with 5 seeds, and results get 95% block-bootstrap CIs.

## Findings (test set, 249 trades)

| Method | Return on capital | Sharpe |
|---|---|---|
| A: flat $100 | **−0.20%** | −1.37 |
| B: flat, skip context-flagged trades | −0.23% | **−1.15** |
| C: PPO, 38 features (5 seeds) | −0.33% | −1.82 ± 0.45 |
| C-lean: PPO, 27 hand-picked features | −0.35% | −1.91 |
| D: ridge regression | −0.32% | −1.76 |

- **No method beats flat sizing at 95% confidence.** On return on capital, PPO is significantly *worse*.
- **PPO overfits:** train Sharpe ≈ 8 with 98% wins on the trades it sized up, versus a test Sharpe of −1.8.
- **No predictive features:** cross-validated win/loss AUC is 0.494 on train, and ridge picks maximum shrinkage.
  Selecting the single best feature on train gives a test difference vs flat of +0.00% (CI −0.15 to +0.16).
- **Exits can't fix it:** a 210-combination exit grid has 0 of 210 combinations profitable on test, even
  picked in hindsight. A 0.5% target / 10% stop / 10-day hold wins 90% of trades but loses 0.43% per trade, since
  one loss ≈ 18 wins.
- **Why:** after entry, price moves are symmetric (median best +4.2% vs worst −4.4% within 5 days). The
  82% win rate comes from the 1%/5% exit bracket, not from his stock selection.

Full report: [`reports/results.md`](reports/results.md) · exit study: [`reports/exit_study.md`](reports/exit_study.md)

## Run

```sh
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # API keys: Twitter, Alpaca, Finnhub, NVIDIA/OpenRouter
docker compose up -d          # Postgres + pgvector
.venv/bin/pytest -q           # 183 tests
python -m eval.run            # features → arms A/B/C/D → reports/results.md (needs data/ from the stages)
```

For `python -m ingest.fetch` after the TwitterAPI.io shutdown, set
`TWEET_PROVIDER=blipbird` and `BLIPBIRD_API_KEY` in `.env`. Keep the existing
ingest state and tweets. Finished chunks stay skipped. Search is billed per
returned post before deduplication. The estimate tracks old and new rows
separately and excludes unfinished chunks. Unset `TWEET_PROVIDER` to restore
legacy routing. Explicit `TwitterClient(api_key=...)` calls keep that route.

Layout: `ingest/` · `market/` · `sim/` · `agents/` · `rl/` · `eval/` · `analysis/` · design in [`SPEC.md`](SPEC.md).
