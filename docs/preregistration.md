# Pre-registration: jump-model regime timing

Written and committed **before any backtest on real data** was run. Any later change to this protocol is
logged at the bottom with its date and reason, and both versions are reported.

## Question

Does a statistical jump model, re-fitted only on trailing data, time US equity-index exposure well enough to
beat buy and hold on a risk-adjusted basis, after costs and with realistic limit-order execution? And does
its timing beat random timing with the same exposure and switching frequency?

## Data

- **ETFs:** SPY (primary test), QQQ, IWM, EFA (robustness). Daily bars from Yahoo through the quantcore
  pipeline (cleaning, validation, quarantine), total-return adjusted, from 1995.
- **No survivorship issue:** a fixed list of ETFs that exist for the whole test.

## Model (fixed)

- **Features:** from the asset's own daily log returns. For half-lives of 5, 10 and 21 sessions: the
  exponentially weighted mean, the log downside deviation and the Sortino ratio. That is 9 features,
  standardised on the training window and clipped at ±4.
- **Fit:** a 2-state statistical jump model (k-means with a jump penalty λ), 10 random starts. It is fitted
  on the trailing 2,520 sessions (about 10 years) and re-fitted on the first session of January and July.
  Of the two states, "bull" is the one with the higher mean return in the training window.
- **Online state:** the end state of the best path over the trailing 252 sessions. This uses only data up
  to that day's close, never the smoothed full-sample path.
- **Rule:**
  - Bull state: hold 98% of equity in the ETF.
  - Bear state: hold cash (earning 0%; see limitations).
  - Rebalance within a regime only if the holding drifts more than 5% of equity from target.
- **Execution:** quantcore limit orders.
  - Each order is placed at the signal close, and fills only if the next day's range trades through it.
  - If the next open is already past the limit, it fills at the open.
  - Unfilled orders are repriced 10 bp a day, and cross at market after 3 reprices.
  - Costs: IBKR tiered commission and fees, 1 bp spread, 1 bp slippage.

## Selection

λ ∈ {25, 50, 100}. **λ is chosen on SPY 2006–2019 only (development), by Sharpe ratio.**
2020 onward is the **holdout**. It is reported for every λ and used for no decision.

## Tests (all reported, whatever they show)

1. **Performance against buy and hold** through the same engine, with the same costs, cash buffer and fills:
   Sharpe, CAGR, volatility, max drawdown, time invested, switches per year, and costs. Reported for the full
   period, development and holdout.
2. **Random-timing null.** 100 runs of the same strategy, where each day's state is drawn from a two-state
   Markov chain with the switching rates the model found in training. That gives the same exposure and
   turnover profile, at random times. p-value = share of null runs with Sharpe at least the real one
   (+1 correction).
3. **Block bootstrap** of the chosen run's daily returns: 5,000 paths, 21-day mean block. Reports the Sharpe
   90% interval.
4. **Execution:** the same chosen model with next-open market orders instead of limit orders.
5. **Robustness:** QQQ, IWM and EFA with the λ chosen on SPY, each from the first session with 10 years of
   history.
6. **Synthetic markets** (already in the test suite): the pipeline must find planted regimes and must not
   beat buy and hold in a market without regimes.

## What counts as success

All three must hold for the **chosen λ on SPY**:
- holdout Sharpe above buy and hold;
- null p-value ≤ 0.05 over the full period;
- bootstrap 90% Sharpe interval above 0.

Anything less is reported as "no reliable edge", with whatever partial evidence there is.

## Change log

- 2026-12-04: initial version.
- 2026-12-04 (after stage 1 of the pre-registered run had finished and chosen λ, before any stage-2 result
  was seen): **supplementary analysis added**, `scripts/cash_rate_study.py`. It re-runs the chosen λ and buy
  and hold on all four ETFs with cash earning the 3-month T-bill rate (FRED DTB3), using quantcore 0.2.0's
  `backtest.cash_rate_file`. It is reported next to the main results. It changes no choice, test or success
  criterion above: λ is not re-selected, and the verdict is decided on the 0% cash runs as written.

- 2026-12-05 (code review, plan task 13): two bugs in quantcore fixed in v0.4.1 and every study re-run with
  nothing else changed. (1) Daily-loss and per-position loss limits were fractions of starting capital, not of
  equity. (2) The large-move data-quality flag looked at the next day's price (hindsight). Neither touches the
  jump model or the chosen λ; the strategy's equity curves are identical to the last cent. Only results that
  depend on other runs moved: the random-timing null (full-period p 0.158 → 0.168, holdout null median 0.596 →
  0.598) and IWM buy and hold (Sharpe 0.525 → 0.526). No verdict changes.
