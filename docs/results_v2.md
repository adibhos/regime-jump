# Results v2: λ cross-validated inside every training window

Run on 2026-12-04, exactly as set out in [`preregistration_v2.md`](preregistration_v2.md) (committed before the
run). Walk-forward backtests through the quantcore engine: limit-order fills, IBKR costs, cash earning the
3-month T-bill rate, $1M start. Raw outputs: [`results/v2/`](results/v2/). Script: `scripts/regime_study_v2.py`
(67 minutes on 4 workers).

**Already seen:** 2020 onward was v1's holdout. Below it is one part of a continuous stream, not a fresh test.
"Development" and "2020+" columns split the same stream at 2020-01-01 for comparison with v1.

## Verdict: no reliable edge (2 of 3 criteria)

| Pre-registered criterion (SPY, 2000-09 → 2026-12, T-bill cash) | Result | Met? |
|---|---|---|
| Sharpe above buy and hold | 0.545 vs 0.486 | Yes |
| Random-timing null p ≤ 0.05 (100 runs) | p = 0.42 (null median 0.52) | **No** |
| Bootstrap 90% Sharpe interval above 0 | [0.24, 0.86] | Yes |

v2 beat buy and hold on Sharpe over 26 years, but random timing with the same exposure and switching rate did
about as well: the advantage comes from being in cash about a third of the time, not from *when*. Version 2
also did worse than version 1 on v1's own period.

![SPY v2](results/v2/regime_spy_v2.png)

## 1. SPY against buy and hold

| SPY | v2 (CV λ) | Buy and hold |
|---|---:|---:|
| Sharpe, 2000-09 → 2026-12 | **0.545** | 0.486 |
| Sharpe, 2000-09 → 2019 | 0.601 | 0.368 |
| Sharpe, 2020+ (seen in v1) | 0.388 | 0.786 |
| CAGR | 5.2% | 7.3% |
| Maximum drawdown | −23.1% | −54.4% |
| Time invested | 66% | 99% |
| Switches a year | 3.9 | — |
| Costs | $32.1k | $0.7k |
| Share of fills passive (limit) | 34% | — |

- The model sat out most of both bear markets in the sample (2000–02 and 2008–09); that is where its whole
  Sharpe lead comes from. After 2020 it was in cash for much of the 2020 and 2022–23 rebounds again.
- **0% cash** (v1's setting): Sharpe 0.477 vs 0.481 for buy and hold. With no interest on cash the lead is gone.

## 2. Random timing and bootstrap

| Period | v2 | Null median | p |
|---|---:|---:|---:|
| Full | 0.545 | 0.518 | 0.42 |
| 2000-09 → 2019 | 0.601 | 0.422 | 0.18 |
| 2020+ | 0.388 | 0.751 | 0.95 |

Bootstrap (5,000 paths, 21-day mean block): Sharpe median 0.54, 90% interval [0.24, 0.86].

## 3. What the cross-validation chose

| ETF | Months | λ = 10 | 25 | 50 (default) | 100 | Default overruled |
|---|---:|---:|---:|---:|---:|---:|
| SPY | 316 | 20 | 15 | 176 | 105 | 140 (44%) |
| QQQ | 266 | 29 | 21 | 176 | 40 | 90 (34%) |
| IWM | 251 | 12 | 15 | 124 | 100 | 127 (51%) |
| EFA | 236 | 6 | 19 | 160 | 51 | 76 (32%) |

When CV overruled the default on SPY, IWM and EFA it most often chose *more* persistence (λ = 100; on QQQ, less), the opposite of v1's choice
(λ = 25 on 2006–2019). The choice moves around from month to month (middle panel of the chart), which says
the CV score separates the candidates only weakly.

## 4. Version 1 against version 2 (2006 onward, 0% cash, v1's setting)

| | v1 (λ = 25, 10-year window, 6-monthly refit) | v2 (CV λ, 5-year window, monthly refit) |
|---|---:|---:|
| Sharpe 2006 → 2026 | **0.665** | 0.523 |
| CAGR | 6.1% | 5.1% |
| Maximum drawdown | −14.8% | −25.3% |
| Sharpe 2020+ | 0.503 | 0.317 |

v1's λ was chosen on 2006–2019, so its 2006–2019 part is in-sample and the comparison flatters v1 there; but v2
is also worse on 2020+, which was out of sample for v1.

## 5. Other ETFs (same design, each with its own CV)

| ETF | v2 Sharpe | Hold Sharpe | v2 2020+ | Hold 2020+ | v2 max DD | Hold max DD |
|---|---:|---:|---:|---:|---:|---:|
| QQQ | 0.587 | 0.772 | 0.532 | 0.803 | −25.5% | −50.8% |
| IWM | 0.371 | 0.436 | 0.238 | 0.465 | −31.0% | −58.6% |
| EFA | 0.213 | 0.308 | 0.468 | 0.540 | −39.0% | −61.1% |

Buy and hold has the higher Sharpe on every other ETF; the model roughly halves the maximum drawdown on each.

## 6. Gaussian HMM in the same protocol (addendum A, pre-registered before any HMM run)

A two-state Gaussian hidden Markov model replaces the jump model; everything else is v2 (5-year window,
monthly refit, same features, T-bill cash, limit orders). The daily state is the one with the higher filtered
probability. No λ, so no cross-validation. 30 random-timing runs with the HMM's own switching rates. Raw
outputs: [`results/hmm/`](results/hmm/); script `scripts/hmm_study.py` (107 minutes on 3 workers).

**Verdict: no reliable edge (2 of 3 criteria), and no better than the jump model.**

| SPY 2000-09 → 2026-12 | Gaussian HMM | Jump model v2 | Buy and hold |
|---|---:|---:|---:|
| Sharpe | **0.56** | 0.55 | 0.49 |
| Sharpe 2000–2019 | 0.54 | 0.60 | 0.37 |
| Sharpe 2020+ | 0.60 | 0.39 | 0.79 |
| CAGR | 4.4% | 5.2% | 7.3% |
| Maximum drawdown | −24.7% | −23.1% | −54.4% |
| Time invested | 57% | 66% | 99% |
| Switches a year | 8.2 | 3.9 | — |
| Costs ($1M start) | $55.6k | $32.1k | $0.7k |

![HMM vs jump model](results/hmm/hmm_vs_jump.png)

- **Criteria:** Sharpe above buy and hold (met); random-timing p = 0.39, null median 0.51 (not met, 30 runs);
  bootstrap 90% interval [0.25, 0.86] (met).
- **HMM minus jump model:** Sharpe +0.01, 90% paired-bootstrap interval [−0.20, 0.23]. No detectable
  difference.
- The HMM switches about twice as often (8.2 a year against 3.9) and pays 70% more in costs. It sits in cash
  more (43% of days), which helped after 2020 (0.60 against the jump model's 0.39) and hurt in 2015–19. In
  training each fit found about 36 regime changes in five years; the bull state had a mean annualised return of
  31% at 11% volatility, the bear state −19% at 25% (averages over 316 fits).
- **Other ETFs** (Sharpe):

| ETF | HMM | Jump v2 | Buy and hold |
|---|---:|---:|---:|
| QQQ | 0.71 | 0.59 | 0.77 |
| IWM | 0.32 | 0.37 | 0.44 |
| EFA | 0.12 | 0.21 | 0.31 |

  The HMM beats the jump model on QQQ and loses on IWM and EFA; buy and hold beats both everywhere.

## Not checked

- **Sharpe ratios are on raw daily returns** (the engine's default and the pre-registered statistic); the CV score
  inside each window did use excess returns. With cash earning T-bills, raw Sharpe flatters the strategy that
  holds more cash. **Checked after the run** (`scripts/excess_sharpe.py`, `results/excess_sharpe.csv`, DTB3 known
  the day before, Act/360): on returns in excess of T-bills the v2 jump model's Sharpe is 0.36 against 0.38 for
  buy and hold, so the one criterion v2 met ("Sharpe above buy and hold", 0.55 against 0.49 on raw returns)
  would not be met on excess returns. The HMM falls to 0.33 and v1's chosen run to 0.48. The verdicts stay on
  the pre-registered statistic, but the reading is that the timing models do not beat buy and hold.
- **The 45% drawdown guard applies to buy and hold and to the null runs** (as in v1): the log shows buy-and-hold runs
  hold and many random-timing runs flattened in 2008–09 and re-entering after the reset. This makes buy and
  hold look slightly worse and so favours the model. The model itself never reached the guard.
- 2020+ was seen in v1. The ETFs and the features were chosen before v1 and are not tuned.
- The CV score is a simplified, vectorised version of the strategy (close-to-close, flat 2 bp cost); early
  folds of each window have a shorter inference history than later ones.
- Passive limit fills on daily bars are optimistic (34% of fills); v1 showed market orders change little.
- HMM: 30 null runs (p resolution about 0.03); one covariance ridge (1e-3) and no other HMM variant tried.
