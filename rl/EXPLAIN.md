# PPO in this repo, in plain English

Interview-prep walkthrough of `rl/`. Read top to bottom once; the "likely questions" section at the end
is the part to rehearse.

## 1. What problem the RL agent solves

Upstream, every tweet setup has already become a simulated trade with a known outcome (`ret_pct`:
about +0.9% if the +1% target hit, about −5.1% if the −5% stop hit, after costs). The agent never picks
trades and never changes prices. It answers one question per filled trade:

> **How big should this trade be: 0x, 0.5x, 1x, 1.5x or 2x the $100 base position?**

The bankroll is unlimited: every filled trade is taken, nothing is ever skipped for lack of money, and 0x is
the only way to "pass".

So it is a *position sizer*. The baseline (arm A) is always 1x. The agent earns its keep only if it
sizes up the trades that tend to win and sizes down the ones that tend to lose.

## 2. The environment (`rl/env.py`)

Think of it as a replay of the trade log, one trade at a time, in fill-time order.

- **Step** = one filled trade. **Episode** = 20 consecutive trading days from a random start in the train
  window (about 50 trades). For evaluation, `episode_days=None` replays the whole table once, in order.
- **Observation** (22 numbers, float32):
  - 18 from the feature table (SPEC section 10): ATR %, gap %, 5-day return, relative volume, minutes from
    open to fill, SPY 1-day and 5-day return, earnings within the hold, last EPS surprise %, analyst net
    change, news count (48h), bias (+1 long / −1 short), setups in the post, tweet stop distance %,
    similar-setup mean R and count, the tweeter's last-20 win rate, and conviction.
  - 4 computed by the env from what it currently holds: open positions, open dollars (÷ 1,000), open
    positions in the same industry, current dollar drawdown (÷ 1,000).
  - Normalization (`FeatureScaler`) is fit on the **train window only** and reused unchanged on test data,
    so test data never influences the scaling.
- **Action**: `Discrete(5)` → multiplier `[0, 0.5, 1.0, 1.5, 2.0]`.
- **No caps**: the only hard rule is that the multiplier is one of the five allowed values. There is no
  portfolio limit; every trade still exits by the 5-session max hold.
- **Reward** = `mult × $100 × ret_pct` (this trade's dollar P&L), **minus 0.5 × the increase in running
  dollar drawdown** it causes if booked now, all scaled by 1/100. In practice a loss costs 1.5x what an
  equal gain earns, which is a mild, explicit form of loss aversion.
- **Why compare arms on return on capital deployed?** With unlimited money, doubling every trade doubles
  total P&L without any skill. Sharpe and return on capital deployed (P&L ÷ dollars put in) don't move when
  everything is scaled up, so they credit *which* trades got sized up, not just betting more.
- **No lookahead**: the reward uses the trade's known outcome, which is the standard backtest trick: we
  already simulated it. But the *observation* only reflects positions that exited **strictly before** the
  current fill (`Portfolio.advance_to`), and P&L is booked on the exit date. A test checks this
  (`test_no_lookahead_exit_not_visible_until_it_happens`).
- **Episode end**: when the 20-day window ends, the env returns `truncated=True` (not `terminated`)
  because trading would have continued. PPO uses that distinction (see bootstrapping below).

**Honest framing:** the agent's action barely changes future observations. It only shifts open risk,
drawdown and the daily stop. So this is close to a *contextual bandit*, and a supervised model of
E[R | features] could do much of the same job. We use PPO because the portfolio-state features and the risk
layer do create some sequential coupling, and because the same machinery extends to richer actions later.
Expect to be asked about this; say it before they do.

## 3. PPO, block by block (`rl/ppo.py`)

Two separate networks, each 2 hidden layers of 64 tanh units:

- **Actor** π(a|s): obs → 5 logits → a categorical distribution over multipliers.
- **Critic** V(s): obs → one number, "how much discounted reward do I expect from here".

`PPO.learn` loops: **collect a rollout → compute advantages → several epochs of minibatch updates**.
The numbered comments in the code match these steps.

### 1. Rollout
Run the current policy for 2048 steps. For each step, store the obs, the sampled action, the
**log-probability of that action under the policy that sampled it** (needed later for the ratio), the
reward, whether the episode ended, and V(s). PPO is *on-policy*: this batch is used for one update, then
discarded, because it describes the old policy's behavior.

*Truncation bootstrap:* if an episode was cut off by the time window, not by a real ending, we add
γ·V(final obs) to the last reward. Otherwise GAE would treat the cut-off as "nothing good ever happens
again", which biases values downward near the end of every window.

### 2. GAE: Generalized Advantage Estimation
The **advantage** answers: "was this action better or worse than what the policy usually gets in this state?"

- TD error: `δ_t = r_t + γ·V(s_{t+1}) − V(s_t)`. One step of "surprise".
- GAE: `A_t = δ_t + (γλ)·δ_{t+1} + (γλ)²·δ_{t+2} + …`, computed backward in one pass.
- λ trades bias for variance. λ = 0 trusts the critic completely (low variance, but biased if the critic is
  wrong); λ = 1 uses the full actual return (unbiased, noisy). We use γ = 0.99 and λ = 0.95.
- The `nonterminal` mask stops the sum at episode boundaries.
- **Returns** (`advantage + old value`) become the critic's regression targets.

### 3. Probability ratio
`ratio = π_new(a|s) / π_old(a|s)`, computed as `exp(new_logp − old_logp)`. It measures how much the update
has changed the probability of the action we actually took. Multiplying the advantage by the ratio is
importance sampling: it scores the *new* policy using data collected by the *old* one, which is what
lets us reuse a batch for 10 epochs.

### 4. Clipping, the core idea of PPO
```
loss_pg = −mean( min( ratio·A , clip(ratio, 0.8, 1.2)·A ) )
```
- If A > 0 (good action), the objective rewards raising its probability, but only until the ratio reaches
  1.2. Past that point the clipped term is flat, so the gradient is zero: *no more credit on this batch*.
- If A < 0, the same applies at 0.8 on the downside.
- The `min` makes it pessimistic: clipping can only remove incentive, never add it. If an update
  accidentally moved in the *wrong* direction, the unclipped term still applies and pulls it back.
- Why it matters: policy-gradient steps are fragile, and one big step can wreck the policy. TRPO
  solved this with a KL constraint and second-order math. PPO gets most of the benefit with a clip and
  plain SGD. We log `approx_kl` and `clipfrac` to check that updates stay small.

**Advantage normalization:** within each minibatch, rescale A to mean 0 and std 1. This keeps the
gradient scale independent of the reward scale (CartPole rewards are ~1 per step, ours ~0.1), so the same
learning rate works for both.

### 5. Value loss
`0.5 · mean((V(s) − return)²)`, weighted by `vf_coef = 0.5`. A better critic means less noisy advantages
next round. The networks are separate ("shared-nothing"), so this term trains only the critic and the
policy term trains only the actor. One Adam optimizer over both is just convenience.

### 6. Entropy bonus
Subtract `0.01 × entropy(π)` from the loss. Entropy is highest for a uniform policy, so this rewards
staying a little random, which keeps exploration going and prevents early collapse onto one multiplier.

### 7. Gradient step
Adam at lr 3e-4, with the global gradient norm clipped to 0.5, a second safety net against a single
outlier minibatch. Each rollout gives 10 epochs × (2048 / 64) = 320 gradient steps.

### Other details worth naming
- **Orthogonal init**, with a tiny (0.01) last actor layer, so the initial policy is near uniform.
- **Seedable**: `PPOConfig.seed` seeds torch, numpy and the env's first reset. A test checks that two runs
  give identical weights.
- **Explained variance** (logged): how much of the return variance the critic explains. 1 is perfect,
  0 is useless.

## 4. Behavior-cloning warm start (`rl/bc.py`)

Before PPO, roll the train window with 1.0x everywhere, record the observations, and train the actor
with cross-entropy to output 1.0x. PPO then starts from "behave like the baseline" instead of from random,
so it only has to learn *deviations* from arm A.

We use **label smoothing 0.5**, so the target is 0.6 on 1.0x and 0.1 on each other action. A fully
confident clone (p ≈ 1) would kill exploration: PPO could only improve by sampling 0x or 2x, and it would
almost never do so. The argmax is still 1.0x on 100% of states, so the warm-started greedy policy *is* arm A.

## 5. Validation results

### CartPole check (`rl/cartpole_check.py` → `reports/cartpole_check.png`)
Our PPO and CleanRL's `ppo.py` (cloned, unmodified, run as a subprocess) on CartPole-v1, seed 1, 200k steps:

| | best rolling-20 mean | first ≥ 475 |
|---|---|---|
| ours (SPEC hyperparameters: 2048-step rollouts, 10 epochs, minibatch 64) | 500.0 | ~30k steps |
| CleanRL at 200k steps | 424.6 | never |
| CleanRL at its default 500k steps (extra run) | 500.0 | ~167k steps |

So the formal check (both ≥ 475 at 200k) **fails on the CleanRL side**. CleanRL anneals its learning rate
linearly to zero over `--total-timesteps` and uses smaller rollouts (4 envs × 128) and 4 epochs, so a
200k budget stops it early. At its own default budget it reaches 500. Our implementation is the one
that passes. Interview point: compare against a reference *at the reference's intended settings* before
concluding anything about either implementation.

### Planted signal (`rl/train.py`, synthetic data)
`rl/synthetic.py` makes 1,000 days of fake trades where P(win) = 0.55 + 0.45·conviction. Trades below
conviction ~0.63 lose money on average. Train on the first 70% of days, test on the last 30%.
Average *chosen* (greedy) multiplier on the **held-out** days:

| conviction quartile | mean R | BC only | BC + PPO |
|---|---|---|---|
| Q1 (low, ~0.21) | −0.24 | 1.00 | 0.09 |
| Q2 | −0.21 | 1.00 | 0.24 |
| Q3 | −0.09 | 1.00 | 0.49 |
| Q4 (high, ~0.79) | +0.08 | 1.00 | 1.19 |

The gradient is monotone, as it should be. Held-out total P&L: PPO about +0.3% vs all-1.0x about −44%.
That comparison is flattering by construction: most synthetic trades lose, so sizing them to zero wins big.
On real data the signal will be much weaker, or absent. Arm C should match arm A if the eval step 0
feature check finds no signal.

## 6. Likely interview questions

- **Why PPO and not DQN?** It's simple and stable with few hyperparameters, and it works directly with a
  stochastic categorical policy. DQN with 5 actions would also work. For a near-bandit problem, a
  supervised model of E[R|x] plus a sizing rule is a strong baseline.
- **What does clipping buy you?** It limits how far one batch can move the policy, so you can safely do
  several epochs on the same data. That gives sample efficiency without TRPO's second-order machinery.
- **Why GAE?** It's a tunable compromise between noisy Monte Carlo returns and biased one-step TD.
- **Truncated vs terminated?** Truncated means the time limit cut the episode off, so we bootstrap with
  V(s'). Terminated means a true end, so the future value is 0. Mixing them up biases the critic.
- **Where could lookahead sneak in?** In features (e.g. a win rate that includes trades not yet exited),
  in scaling (fitting the normalizer on test data), or in the portfolio state (booking P&L before the exit).
  All three are handled and tested.
- **Overfitting risk?** About 2,300 real setups (604 posts) with fewer fills, against a 2×64 MLP and many PPO epochs.
  Mitigations: a chronological train/test split by post, several seeds, BC prior toward the baseline,
  a capped action set (≤ 2x), and an honest arm C vs arm A bootstrap CI.

## 7. How to run

```bash
python -m rl.synthetic                       # write data/synthetic_features.parquet, print R by quartile
python -m rl.train                           # BC + PPO on synthetic data, quartile proof, MLflow run
python -m rl.cartpole_check --cleanrl-python /path/to/venv-with-gymnasium0.29+tyro+tensorboard/bin/python
pytest tests/test_rl_*.py
mlflow ui --backend-store-uri ./mlruns       # browse runs (MLFLOW_ALLOW_FILE_STORE=true is set by rl.ppo)
```

To plug in real data (eval/), call `SizingEnv(table, scaler)` with any DataFrame or file that has the
section 10 columns. `run_policy` in `rl/train.py` replays a trained agent over a test table.
