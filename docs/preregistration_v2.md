# Pre-registration v2: jump-model regime timing with per-window cross-validation

Written and committed **before any v2 run on real data**. The v2 design was approved on 2026-12-04. Any later
change is logged at the bottom with its date and reason, and both versions are reported.

**What has already been seen.** The v1 study ([preregistration.md](preregistration.md),
[results.md](results.md)) chose λ on SPY 2006–2019 and held out 2020 onward. Those holdout results (λ = 25,
50, 100 on SPY, QQQ, IWM, EFA) have been seen. v2 has no holdout: every month is out of sample for the model
traded in it, and the whole history is reported as one stream. The 2020+ part of that stream is **not** a
fresh test and every v2 document says so.

## Question

Same as v1: does a statistical jump model, re-fitted only on trailing data, time equity-index exposure well
enough to beat buy and hold on a risk-adjusted basis, after costs and with limit-order execution, and does its
timing beat random timing with the same exposure? v2 changes how λ is chosen: inside every training window by
cross-validation, rather than once on a development period.

## What stays as in v1

Features (EW mean, log downside deviation and Sortino at half-lives 5, 10, 21; standardised on the training
data; clipped at ±4), 2 states, 10 random starts, "bull" = the state with the higher mean daily return on the
training days, online state = end state of the best path over the trailing 252 sessions, the rule (98% of
equity in the ETF in the bull state, cash in the bear state, 5% rebalance band), limit-order execution and IBKR
costs (1 bp spread, 1 bp slippage), data (Yahoo through the quantcore pipeline, from 1995), the ETFs (SPY
primary; QQQ, IWM, EFA).

## What changes

1. **Training window: 1,260 sessions (5 years)**, plus the 150-session feature warm-up. v1 used 2,520.
2. **Refit monthly**: on the first session of every month; the fitted model trades that month.
3. **λ chosen inside every window** by 5-fold blocked cross-validation:
   - Candidates λ ∈ {10, 25, 50, 100}; **default 50**.
   - The 1,260 training sessions are cut into 5 contiguous one-year blocks (252 sessions). Days are never
     shuffled. For each block in turn, the block is the validation set and the other sessions are training,
     except that every training session within **21 sessions** (the longest feature half-life) of the
     validation block, on either side, is dropped (purge and embargo).
   - The model (standardiser, centroids, bull label) is fitted on the training sessions only. Training data
     can be two pieces with a gap where the validation block was cut out: the pieces share centroids and the
     jump penalty is not charged across the seam (the dynamic programme restarts on each piece).
   - Validation score: the timing strategy run over the validation block. Each day's state is the online
     state from the fitted model using features up to that day's close only (features are causal; the
     trailing 252-session inference path may include training days before the block). Position at the close
     of day t is held over day t+1 close to close: 98% in the ETF if bull, else cash. Cost 2 bp of the traded
     fraction of equity per change (1 bp spread + 1 bp slippage). Cash and the 2% buffer earn the 3-month
     T-bill rate (FRED DTB3) for that day. Score = annualised Sharpe of the daily returns in excess of the
     T-bill rate (mean / std × √252).
   - **Default-unless-clearly-better:** keep λ = 50 unless the candidate with the highest mean CV score beats
     λ = 50 by more than one standard error, where the standard error is that of the five paired fold
     differences (candidate − default): sd / √5. Folds are weighted equally.
   - The chosen λ is then refitted on the whole 1,260-session window and traded for the month through the
     quantcore engine (limit orders, full costs) exactly as in v1.
4. **Cash earns T-bills** (quantcore `backtest.cash_rate_file`, `data_store/rates/DTB3.csv`) in the primary
   run. The 0%-cash run is reported next to it.

## Test period

Each ETF from the first month with 1,260 + 150 sessions of history before it, to the last full month of data.
For SPY that is about 2001. The comparison with v1 is also reported on v1's period (2006 onward, and 2020+
labelled as already seen).

## Tests (all reported, whatever they show)

1. **Performance against buy and hold** through the same engine (same costs, buffer, fills, T-bill cash):
   Sharpe, CAGR, volatility, max drawdown, time invested, switches per year, costs. Full stream; and the
   v1 sub-periods for comparison.
2. **λ choices over time**: how often each λ was chosen; how often the default was overruled; a chart of the
   chosen λ by month.
3. **Random-timing null**, as in v1: 100 runs of the same machinery where each day's state comes from a
   two-state Markov chain with the switching rates the monthly fitted model found in training.
   p = (1 + #null Sharpe ≥ real) / (1 + 100).
4. **Block bootstrap** of the v2 daily returns: 5,000 paths, 21-day mean block; Sharpe 90% interval.
5. **0%-cash** run of the same design.
6. **QQQ, IWM, EFA**: the same design (each with its own per-window CV).
7. **v1 vs v2** side by side on 2006 onward.

## What counts as success (SPY, T-bill cash)

All three must hold:
- full-stream Sharpe above buy and hold's;
- random-timing null p ≤ 0.05;
- bootstrap 90% Sharpe interval above 0.

Anything less is reported as "no reliable edge", with whatever partial evidence there is.

## Not checked by this design

Survivorship of the ETF list is not an issue, but the choice of these four ETFs and of the feature set was made
by the v1 author before v1 and is not cross-validated. The CV score is a simplified, vectorised version of the
strategy (close-to-close, flat cost), not the engine's limit-order fills; the traded month uses the engine.

## Change log

- 2026-12-04: initial version.
