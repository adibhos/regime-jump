# Results: jump-model regime timing

Run on 2026-12-04, exactly as set out in [`preregistration.md`](preregistration.md). Every number here is a
walk-forward backtest through the quantcore engine, after IBKR costs, with limit-order fills unless stated.
Raw outputs: [`results/`](results/) (`summary.json`, `runs.csv`, `null_runs.csv`, `runs_tbill.csv`,
`daily_spy_chosen.csv`, `fits_spy_chosen.csv`, `regime_spy.png`).

## Verdict: no reliable edge

One of the three pre-registered success criteria holds for the chosen model on SPY:

| Criterion | Result | Met? |
|---|---|---|
| Holdout (2020+) Sharpe above buy and hold | 0.50 vs 0.78 | **No** |
| Random-timing null p-value ≤ 0.05, full period | p = 0.16 (100 runs) | **No** |
| Bootstrap 90% Sharpe interval above 0 | [0.34, 0.99] | Yes |

The strategy is a good **drawdown** control (max drawdown −15% vs −55% for buy and hold), but its timing is not
distinguishable from random timing with the same exposure and switching rate, and it fell behind buy and hold
after 2020.

![SPY results](results/regime_spy.png)

## 1. λ selection (SPY, development period 2006–2019)

| λ | Dev Sharpe | Full Sharpe | Holdout Sharpe | Switches / year |
|---|---|---|---|---|
| **25 (chosen)** | **0.739** | 0.665 | 0.503 | 5.6 |
| 50 | 0.643 | 0.582 | 0.455 | 3.4 |
| 100 | 0.600 | 0.534 | 0.395 | 2.1 |
| Buy and hold | 0.559 | 0.638 | 0.781 | — |

The development ranking held on the holdout (25 > 50 > 100), but every λ trails buy and hold after 2020.

## 2. SPY: chosen model against buy and hold (full period 2006–2026)

| | Jump model λ=25 | Buy and hold |
|---|---|---|
| Sharpe | 0.665 | 0.638 |
| CAGR | 6.1% | 10.2% |
| Max drawdown | −14.8% | −54.6% |
| Time invested | 64.5% | 99.2% |
| Costs ($1M start) | $35,548 | $571 |
| Share of fills passive (limit) | 30% | — |

It beat buy and hold by a wide margin in development, almost all of it from sitting out 2008–09. After 2020 it
was repeatedly out of the market for rebounds (2020, 2022–23), and its CAGR is about 60% of buy and hold.

## 3. Random-timing null

100 runs of the same strategy, with each day's state drawn from a two-state Markov chain at the model's own
fitted switching rates.

| Period | Jump model | Null median | p-value |
|---|---|---|---|
| Full | 0.665 | 0.502 | 0.158 |
| Development | 0.739 | 0.439 | 0.079 |
| Holdout | 0.503 | 0.596 | 0.644 |

Development comes close to significance, but the holdout is worse than the median random timer.

## 4. Execution: limit vs next-open market orders

| | Limit (pre-registered) | Next-open market |
|---|---|---|
| Full Sharpe | 0.665 | 0.650 |
| Holdout Sharpe | 0.503 | 0.509 |
| Costs | $35,548 | $44,875 |

Limit orders save about a fifth of costs, but the result does not depend on the fill model.

## 5. Robustness: other ETFs, with λ = 25 from SPY

| ETF | Jump Sharpe | Hold Sharpe | Jump holdout | Hold holdout | Jump max DD | Hold max DD |
|---|---|---|---|---|---|---|
| QQQ | 0.679 | 0.916 | 0.834 | 0.798 | −22% | −34% |
| IWM | 0.268 | 0.525 | 0.300 | 0.468 | −24% | −40% |
| EFA | 0.127 | 0.523 | 0.032 | 0.520 | −30% | −33% |

Buy and hold wins on full-period Sharpe everywhere. On QQQ the model edges ahead in the holdout only.

## 6. Supplement: cash earning T-bills (added after stage 1; see the change log)

The pre-registered runs pay 0% on cash. This re-runs the same λ = 25 model with cash earning the 3-month T-bill
rate (FRED DTB3). Buy and hold earns it on its 2% buffer too.

| ETF | Jump Sharpe (0% → T-bill) | Hold Sharpe | Jump holdout | Hold holdout |
|---|---|---|---|---|
| SPY | 0.665 → **0.734** | 0.641 | 0.617 | 0.786 |
| QQQ | 0.679 → 0.731 | 0.920 | 0.938 | 0.803 |
| IWM | 0.268 → 0.317 | 0.528 | 0.386 | 0.471 |
| EFA | 0.127 → 0.186 | 0.530 | 0.134 | 0.533 |

Interest helps the timing strategy most, as expected, but changes no conclusion: SPY's holdout is still well
below buy and hold. These Sharpe ratios are on raw returns, not excess returns, so the T-bill numbers flatter
a strategy that holds cash; the comparison with buy and hold in the same column is the fair one.

## Caveats

- **Sharpe ratios are on raw returns**, with no risk-free rate subtracted (the quantcore default).
- **The 45% drawdown guard applies to every run, including the benchmark.** SPY buy and hold hit it on
  2008-11-19 (−45.6%), sold near the low, and sat in cash until the simulated resets let it back in on
  2009-01-22. It missed the late-2008 bounce and still fell to −55% in March 2009. Many null runs hit it too;
  the jump model never did. This makes buy and hold look slightly *worse* in development, so it favours the
  timing strategy. Even so, the strategy fails two of three criteria.
- **Passive limit fills are optimistic on daily bars** (no queue position, adverse selection). About 30% of the
  strategy's fills were passive; the market-order run shows this does not matter here.
- **One asset, one model family, about 20 years.** The development period has one dominant bear market
  (2008–09). Most of the in-sample advantage comes from it.

## What this suggests

- As a **risk overlay** the model does what it says. It cut SPY's maximum drawdown by about three quarters and
  kept a similar Sharpe. As a **return** strategy it is not supported.
- Faster switching (λ = 25) was best on every period. That points to the model reacting to recent volatility
  more than finding persistent regimes. It explains the losses after V-shaped rebounds.
- The model comparison suggested in the overnight notes (HMM, HSMM, and a hybrid on the same strategy and the
  same null) is the natural next step. Any new model needs a new pre-registration, since this holdout has now
  been seen.
