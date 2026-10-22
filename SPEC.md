# SPEC — Agentic Tweet-Driven Trading System (v1, backtest)

Read this whole file before writing code. Only edit files inside the directories your prompt assigns you. Make reasonable defaults instead of asking questions.

## 1. What we're building

An account on X posts "#STICKYNOTE" premarket notes, each with ~4 trade setups (longs and shorts). Example block:

```
$INTC — 91–92 LONG AREA
Upgraded at JPMorgan and now roughly 36% off the recent move/highs. Looking to buy the dip today.
SO WHAT'S THE TRADE?
Bias: Long
Trigger: Buyers defend 91–92 and the stock starts reclaiming intraday momentum.
Risk: Clean loss of the zone.
```

Pipeline (backtest only; nothing is ever executed):

1. **Ingest** (Python): fetch the most recent **400 #STICKYNOTE posts** (not 400 days) from twitterapi.io.
2. **Parser** (one LLM call per post; NOT an agent): split each post into structured setups (ticker, long/short, zone, trigger text, risk text, catalysts).
3. **Order builder** (plain Python): entry limit = zone edge; take-profit = +1% gain; stop = −5% loss; max hold 5 sessions.
4. **Simulator** (plain Python): replay 1-minute bars; did the entry limit fill, and which exit hit first? Compute each trade's R-multiple.
5. **Context agent** (the LLM agent: it chooses its own tool calls and when to stop): point-in-time investigation (earnings, news, analyst trend, price context, similar past setups via pgvector) → conviction score 0–1 + flags.
6. **RL sizer** (PPO written from scratch): choose a size multiplier per filled trade from ~20 features, including conviction and portfolio state.
7. **Size rule** (plain Python): unlimited bankroll, $100 base per trade, multiplier clamped to the allowed range; no trade is skipped.
8. **Evaluation**: 3 arms on identical trades, chronological 350/50 split, bootstrap CIs, permutation importance.

Honest component count: 1 LLM extraction call, 1 LLM agent (context), 1 RL agent (PPO), the rest deterministic Python.

Design rule: LLM calls run ONCE per setup and are cached to disk. Simulation and RL training never call an LLM.

Execution model: limit orders evaluated against historical 1-minute bars, **regular session only (09:30–16:00 ET)**. Premarket, after-hours and overnight bars are ignored (too illiquid). Positions may be held across days (max 5 sessions); overnight gaps are handled at the next session's open.

### v1 scope (1.5-hour target)
Ingest, parse, orders, simulate, context agent, PPO, 3-arm evaluation, results report.

### Out of scope for v1
Live/paper trading, Prefect scheduling, MLflow model registry promotion, PSI drift triggers, shadow mode.

## 2. Repo layout and ownership

```
common/      schemas, config, llm client, io helpers           (instance 0, then read-only)
fixtures/    hand-made samples for parallel development        (instance 0)
ingest/      twitterapi client, fetch, parser                  (instance 1)
market/      Alpaca bars, Finnhub client, point-in-time helpers (instance 2)
sim/         order builder, fill simulator, baseline arm A     (instance 2)
rl/          gym env, PPO, BC, CartPole check, training        (instance 3)
agents/      embeddings + pgvector, context agent              (instance 4)
eval/        feature table, split, arms, bootstrap, report     (instance 5)
tests/       shared test dir; each instance adds test_<its_dir>_*.py only
data/        pipeline outputs (gitignored)
reports/     results.md, plots
```

Handoff files: `data/raw_posts.jsonl → data/setups.jsonl → data/orders.jsonl → data/sim_trades.parquet → data/context.jsonl → data/features.parquet → reports/`
Minute bars: `data/bars/{TICKER}/{YYYY-MM-DD}.parquet`. Finnhub responses cached under `data/finnhub/`.
Every script is resumable: skip IDs already present in its output.

## 3. Environment

`.env` (never commit):
```
TWITTERAPI_KEY=
TWEET_QUERY_HANDLE=TraderTVLive        # confirmed/corrected in the discovery step
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
NVIDIA_API_KEY=
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=                          # chosen by instance 0 (must support tool calling)
NVIDIA_EMBED_MODEL=                    # chosen by instance 0
FINNHUB_API_KEY=
DATABASE_URL=postgresql://trader:trader@localhost:5432/trader
TP_PCT=0.01
SL_PCT=0.05
MAX_HOLD_SESSIONS=5
```

`docker-compose.yml`: one service, image `pgvector/pgvector:pg16`, user/password/db `trader`, port 5432.
Python 3.11. Dependencies: httpx, pydantic, python-dotenv, openai, alpaca-py, pandas, pyarrow, numpy, psycopg[binary], pgvector, torch, gymnasium, mlflow, matplotlib, scipy, scikit-learn, tenacity, pytest, pandas-market-calendars.

## 4. External APIs

### twitterapi.io
- `GET https://api.twitterapi.io/twitter/tweet/advanced_search`, header `X-API-Key: $TWITTERAPI_KEY`
- Params: `query`, `queryType=Latest`, `cursor` (omit on first page)
- Response: `{ "tweets": [...], "has_next_page": bool, "next_cursor": str }`, up to 20 per page. Access defensively: `r.get("tweets", r.get("data", {}).get("tweets", []))`.
- Fields used: `id`, `text`, `createdAt`, `url`, `author.userName`. Parse `createdAt` robustly (may look like `Tue Oct 19 12:03:00 +0000 2026`); store UTC ISO.
- Query: `from:{HANDLE} #STICKYNOTE since:YYYY-MM-DD until:YYYY-MM-DD`. Walk backwards from today in 30-day chunks until **400 posts** whose text contains `#STICKYNOTE` are collected (drop replies/retweets). Keep the newest 400.
- Cost: ~$0.15 per 1,000 tweets returned. This project costs cents.
- **Discovery step first:** fetch one week, print raw JSON for 2 tweets, confirm the handle and that `text` holds the FULL post. If truncated, try `GET /twitter/tweets?tweet_ids=`. Write findings to `ingest/NOTES.md`.

### Alpaca (free account; data only)
- `alpaca-py`: `StockHistoricalDataClient`, `StockBarsRequest(timeframe=TimeFrame.Minute, feed=DataFeed.SIP, adjustment=Adjustment.SPLIT)`. If SIP is refused, fall back to IEX and log a warning (note it in the report).
- ~200 requests/min: add a limiter.
- Download per setup: minute bars for trade_date + next 5 sessions; daily bars for the prior 25 sessions. Also SPY daily bars for the whole period.
- Trading calendar: `pandas-market-calendars` (NYSE).
- Tradability: Alpaca assets endpoint; drop non-tradable tickers.

### NVIDIA build (LLM + embeddings, free dev tier)
- OpenAI-compatible: `OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)`.
- `common/llm.py`: asyncio semaphore (4), exponential backoff on 429/5xx, temperature 0, disk cache keyed by hash(model, messages, tools).
- If throughput is too slow, the context agent may run on only the most recent N posts (`--posts N`); note it in the report.

### Finnhub (free tier, 60 calls/min)
Base `https://finnhub.io/api/v1`, query param `token`. Endpoints used (all free):
- `/calendar/earnings?from=&to=&symbol=` → earnings dates
- `/stock/earnings?symbol=` → past quarters' actual vs estimate EPS (surprise %)
- `/company-news?symbol=&from=&to=` → headlines with timestamps (filter to `< as_of`)
- `/stock/recommendation?symbol=` → monthly analyst buy/hold/sell counts (latest month before `as_of`)
- `/stock/profile2?symbol=` → industry (static)
Do NOT use `/stock/metric` or any endpoint that only returns current values: not point-in-time, leaks the future. Premium endpoints are out of scope.

## 5. Data contracts (`common/schemas.py`, pydantic)

```python
class RawPost:  post_id: str; posted_at: datetime; text: str; author: str; url: str

class Setup:    setup_id: str            # f"{post_id}:{ticker}"
                post_id: str; posted_at: datetime
                trade_date: date         # ET session it applies to (posted after 09:30 ET → next session)
                ticker: str; bias: Literal["long","short"]
                zone_low: float; zone_high: float     # equal if a single level
                trigger_text: str; risk_text: str
                catalysts: list[str]; raw_block: str
                setups_in_post: int

class Order:    setup_id: str; ticker: str; bias: Literal["long","short"]; trade_date: date
                entry_limit: float       # long: zone_high; short: zone_low
                take_profit: float       # long: entry*(1+TP_PCT); short: entry*(1-TP_PCT)  (recomputed from actual fill)
                stop: float              # long: entry*(1-SL_PCT); short: entry*(1+SL_PCT)   (recomputed from actual fill)
                tweet_stop_dist_pct: float | None    # distance to the tweet's own risk level, if parseable (feature only)

class SimTrade: setup_id: str; trade_date: date; filled: bool
                entry_time: datetime | None; entry_px: float | None
                stop_px: float | None; target_px: float | None
                exit_time: datetime | None; exit_px: float | None
                exit_reason: Literal["stop","target","max_hold","not_filled"]
                gap_fill: bool
                ret_pct: float | None    # signed return after costs (+ is profit, for longs and shorts)
                r_multiple: float | None # ret_pct / SL_PCT
                hold_minutes: int | None; minutes_open_to_fill: int | None

class ContextAssessment:
                setup_id: str; conviction: float      # 0..1
                flags: list[Literal["earnings_within_hold","gap_extended","stale_catalyst",
                                    "low_liquidity","insufficient_history"]]
                rationale: str           # <= 40 words
                tools_called: list[str]
```

`fixtures/`: the INTC, DRAM, AMZN, SPCX setups (trade_date 2026-10-19) plus one invented SHORT setup, in every format, plus small synthetic minute-bar files.

## 6. Parser (`ingest/parse.py`)
One LLM call per post, JSON only, validated with pydantic, one retry on failure. Regex the `$CASHTAGS` first and pass them as hints. Both longs and shorts appear. Single price "47.50 LONG" → zone_low = zone_high = 47.50.

## 7. Order builder (`sim/orders.py`, plain Python, no LLM)
Entry = zone_high for longs, zone_low for shorts (the edge price reaches first). TP/SL from `.env`. Also try to parse a numeric level from risk_text with regex for `tweet_stop_dist_pct`; else None. Sanity check: drop orders with |entry / prior_close − 1| > 15% (likely parse errors) and log them.

## 8. Simulator (`sim/simulate.py`)

Regular-session 1-minute bars only. Tick = $0.01. Costs: 5 bps slippage on entry and exit.

| | Long | Short |
|---|---|---|
| Entry (live only during trade_date session) | buy limit L; fills when `low ≤ L − tick`; fill = `min(L, open)` | sell limit L; fills when `high ≥ L + tick`; fill = `max(L, open)` |
| Take-profit (+1% gain) | T = fill × 1.01; hit when `high ≥ T + tick`; fill = `max(T, open)` | T = fill × 0.99; hit when `low ≤ T − tick`; fill = `min(T, open)` |
| Stop (−5% loss) | S = fill × 0.95; hit when `low ≤ S`; fill = `min(S, open)` | S = fill × 1.05; hit when `high ≥ S`; fill = `max(S, open)` |
| Max hold | exit at close of the 5th session after entry | same |

Rules:
- Trade-through, not touch, for limit fills (conservative: a touch may not fill because of queue position).
- On the entry bar, only the stop is checked (order of prints inside a minute is unknown).
- Stop and target in the same bar → assume stop.
- Overnight: nothing fills outside regular hours; if the next session opens past the stop or target, fill at that open (`gap_fill=true`).
- Never filled by 16:00 on trade_date → `not_filled`.
- Breakeven note: +1% / −5% needs a win rate above ~83% before costs. The report states the observed win rate against this.

Required unit tests (both long and short): trade-through vs touch; gap past stop fills at open; same-bar stop+target → stop; unfilled order expires; max-hold exit.

`sim/run_baseline.py`: arm A (all filled trades, size 1.0) → print fill rate, win rate vs 83% breakeven, average return, average hold time, exit-reason counts.

## 9. Context agent (`agents/`)

### Embeddings (`agents/embed.py`)
Table `setup_vectors(setup_id PK, ticker, posted_at, text, embedding vector(D), outcome_r float NULL, resolved_at timestamptz NULL)`. Embed `raw_block`. After the simulator runs, backfill `outcome_r` and `resolved_at` (= exit_time; if never filled, 16:00 ET on trade_date).

### Agent (`agents/context.py`)
A real tool-calling loop: the model decides which tools to call, in what order, and when it's done (max 6 tool calls). Every tool takes `as_of` = `posted_at` and returns only data strictly before it:
- `get_earnings(ticker, as_of)` → next earnings date (and whether it falls within 5 sessions), last EPS surprise %
- `get_news(ticker, as_of, lookback_hours=48)` → headline list (Finnhub company-news)
- `get_analyst_trend(ticker, as_of)` → latest monthly buy/hold/sell and change vs prior month
- `get_daily_context(ticker, as_of)` → gap % (if known), 5-day return, ATR %, prior-day relative volume, SPY 1d/5d
- `find_similar_setups(setup_id, as_of)` → pgvector top 10 by cosine distance where `resolved_at < as_of`: count, mean R, win rate (count < 5 → flag `insufficient_history`)
Output: ContextAssessment. Log `tools_called`. Run with asyncio, up to 4 setups at once.

Order of operations: embed all → (simulator done by instance 2) → backfill outcomes → run context agent.
Required test (`tests/test_agents_no_lookahead.py`): for random setups, assert every tool's returned timestamps are < as_of.

## 10. RL (`rl/`)

### Feature table (built in `eval/features.py`; the env just reads it)
One row per filled trade. All values known at or before fill time. Z-score using **train-set** mean/std only.

| # | Feature | Source | Hypothesis |
|---|---|---|---|
| 1 | atr_pct (14-day ATR ÷ price) | Alpaca daily | Volatile stocks reach −5% more easily |
| 2 | gap_pct (trade_date open vs prior close) | Alpaca | Big gaps may have used up the move |
| 3 | ret_5d | Alpaca | Momentum / mean reversion |
| 4 | rel_volume (prior day ÷ 20-day avg) | Alpaca | Unusual interest |
| 5 | minutes_open_to_fill | Simulator | Early vs late fills differ |
| 6 | spy_ret_1d | Alpaca SPY | Market backdrop |
| 7 | spy_ret_5d | Alpaca SPY | Market trend |
| 8 | earnings_within_hold (0/1) | Finnhub | Binary event risk |
| 9 | last_eps_surprise_pct | Finnhub | Fundamental momentum |
| 10 | analyst_net_change | Finnhub | Analyst sentiment shift |
| 11 | news_count_48h | Finnhub | Live catalyst? |
| 12 | bias (+1 / −1) | Parser | Shorts may behave differently |
| 13 | setups_in_post | Parser | Crowded days |
| 14 | tweet_stop_dist_pct (0 if None) | Order builder | Tweeter's own risk distance |
| 15 | similar_mean_r | pgvector | How similar setups resolved |
| 16 | similar_count | pgvector | How much history exists |
| 17 | tweeter_win_rate_last20 | Trades resolved before fill | Tweeter's recent form |
| 18 | conviction | Context agent | Agent's synthesis incl. news text |
Portfolio-state features computed inside the env at each step: open_positions, open_dollars (÷ 1,000), same_industry_open, drawdown_dollars (÷ 1,000).

### Environment (`rl/env.py`, gymnasium)
- One step = one filled trade in fill-time order. Open positions = trades filled earlier and not yet exited at this fill time.
- Observation: the 18 features + 4 portfolio-state features (Box float32).
- **Unlimited bankroll, no trade is ever skipped.** Base position = **$100 per trade**. Every filled trade is taken.
- Action: Discrete(5) → multiplier [0, 0.5, 1.0, 1.5, 2.0] × $100 (configurable `SIZE_MULTS`).
- No portfolio caps (the only hard rule: multiplier within the allowed range). Every trade still exits by the 5-session max hold.
- Reward: dollar P&L of the trade (multiplier × $100 × ret_pct), scaled by 1/100, minus 0.5 × any increase in the running dollar drawdown (also scaled). The environment computes reward from the trade's known outcome; the model never sees the outcome as input.
- Episode: 20 consecutive trading days from a random start in the train set.
- `rl/synthetic.py`: fake trades with a planted signal (higher conviction and lower atr_pct → better outcomes) to test env + PPO before real data.

### PPO from scratch (`rl/ppo.py`, PyTorch, no RL libraries)
Separate MLP actor and critic, each 2×64 tanh. Categorical policy. Rollout 2048 steps, GAE (γ=0.99, λ=0.95), clip 0.2, 10 epochs, minibatch 64, Adam lr 3e-4, entropy coef 0.01, value coef 0.5, grad-norm clip 0.5, advantage normalization. Seedable. Log runs to MLflow (local `./mlruns`). Comment every block of the update (rollouts, GAE, ratio, clipping, value loss, entropy) explaining what and why.
At evaluation the policy acts deterministically (argmax).

### Validation (`rl/cartpole_check.py`)
Our PPO vs CleanRL's `ppo.py` (cloned, unmodified) on CartPole-v1, 200k steps (3 seeds; 1 if short on time). Plot both to `reports/cartpole_check.png`. Pass = both reach mean return ≥ 475.

### BC warm start (`rl/bc.py`)
Before PPO, train the actor with cross-entropy to output the baseline action (1.0×) on train observations. PPO starts from these weights.

### `rl/EXPLAIN.md`
Plain-English walkthrough of PPO in this repo for interview prep.

## 11. Evaluation (`eval/`)

**Split (chronological, by post):** posts sorted by time; posts 1–350 = train, 351–400 = test. Never shuffle. Everything (normalization, PPO, the arm B threshold) uses train only; test is touched once at the end.

**Step 0 — feature check (train only):** correlation of each feature with ret_pct; logistic regression for win/loss with cross-validated AUC. If AUC ≈ 0.5, say plainly that there's little signal to learn.

**Arms** (identical trades and outcomes; only filtering/sizing differ):
- **A:** all filled trades, $100 each (1.0×)
- **B:** A's trades, but size 0 when conviction < 0.4 or flag `earnings_within_hold`; otherwise $100
- **C:** all filled trades, size from PPO (BC-warmed); conviction and flags are inputs, so PPO may choose 0×
Unlimited bankroll for all arms. Because arms deploy different amounts of money, compare on scale-free metrics: Sharpe of daily dollar P&L, and **return on capital deployed** (total P&L ÷ total dollars put into trades). Also report total dollar P&L, average multiplier, and peak dollars open at once.

**Metrics per arm (test set):** annualized Sharpe (daily dollar P&L, √252; P&L booked on exit date), return on capital deployed, max dollar drawdown, win rate (vs 83% breakeven), average return, trade count, total return. Costs included. Also report train-set metrics separately (to show overfitting if any).
**Bootstrap:** block bootstrap on test daily returns (block 5 days, 5,000 resamples): 95% CIs for Sharpe B−A, C−B, C−A.
**Permutation importance** (arm C, test): shuffle one feature at a time, re-run the frozen policy, record the Sharpe drop. Plot average chosen size by conviction quartile.
**Output:** `reports/results.md` (tables, plain-English summary, limitations) and `reports/equity_curves.png`. Report results honestly whatever they are.

## 12. Limitations (must appear in the report)
- Small sample: ~400 posts ≈ ~1,500 setups, fewer fills; test set = 50 posts → wide confidence intervals; RL overfitting risk.
- The LLM may have seen news from the test period in its training data → context-agent lift may be optimistic.
- Single tweet source; minute-resolution fills (trade-through rule, no queue modeling); regular session only.

## 13. Later phases (not v1)
- Live paper loop: parse new post → orders → context → PPO size → Alpaca bracket order (entry limit + stop + take-profit).
- Lifecycle: Prefect flows, PSI drift trigger (retrain if PSI > 0.2), replay gate, shadow mode, MLflow registry stages.
