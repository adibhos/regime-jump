# Can a statistical jump model time the stock market? Two pre-registered walk-forward tests on US equity ETFs

*Adib Hossain, Independent · research note, December 2026 · code:
[github.com/adibhos/regime-jump](https://github.com/adibhos/regime-jump), built on
[quant-core](https://github.com/adibhos/quant-core)*

## Summary

A statistical jump model sorts days into "bull" and "bear" regimes by clustering return features with a
penalty on every change of regime. I traded it long / cash on SPY, re-fitted only on trailing data, through an
event-driven backtester with limit orders and Interactive Brokers costs, under two protocols written down
before any run:

- **Version 1** fixed the jump penalty λ on 2006–2019 and held out 2020 onward. The model cut SPY's maximum
  drawdown from −55% to −15% at a similar Sharpe ratio (0.67 vs 0.64), but its timing was not
  distinguishable from random timing with the same exposure (p = 0.17), and it trailed buy and hold after 2020
  (Sharpe 0.50 vs 0.78). **One of three success criteria met.**
- **Version 2** chose λ every month by purged, embargoed cross-validation inside a 5-year window, from 2000.
  Over 2000–2026 it beat buy and hold on Sharpe (0.55 vs 0.49) with less than half the drawdown, but random
  timing with the same exposure did as well (p = 0.42), and it did worse than version 1 on version 1's period.
  **Two of three criteria met**, but on returns in excess of T-bills (computed afterwards) its Sharpe is 0.36
  against 0.38 for buy and hold.
- **A Gaussian hidden Markov model** in the same version-2 protocol: Sharpe 0.56, indistinguishable from the jump model (difference +0.01, 90% interval −0.20 to 0.23) and from random timing (p = 0.39), while switching twice as often. **Two of three criteria met.**

The model is a credible drawdown control and not a source of excess return.

## 1. Question

Regime-switching models have a long history in finance (Hamilton 1989), and timing equity exposure by regime
is a popular idea: be invested in calm, rising markets and step aside in turbulent, falling ones. Statistical
jump models (Nystrup, Lindström and Madsen 2020; Aydınhan, Kolm, Mulvey and Shu 2024) are a recent, simple
alternative to hidden Markov models, reported to give more persistent regimes.

The question: **re-fitted only on data available at each date, after costs and with realistic fills, does a
jump model time SPY well enough to beat buy and hold on a risk-adjusted basis, and does its timing beat random
timing with the same exposure?**

## 2. Model and strategy

**Features** (from the ETF's own daily log returns only): exponentially weighted mean return, log downside
deviation and Sortino ratio, each at half-lives of 5, 10 and 21 days; standardised on the training window and
clipped at ±4.

**Jump model.** Find the state sequence s and centroids μ that minimise

  Σ_t ½||x_t − μ_{s_t}||² + λ · Σ_t 1[s_t ≠ s_{t−1}]

by alternating an exact dynamic programme over sequences (Viterbi) with centroid updates, from 10 random
starts. λ = 0 is k-means; larger λ buys persistence, since a switch has to be worth λ of fit. Nothing is
assumed about the distribution of returns within a regime.

**Online use.** Each day, the state is the end state of the best path over the trailing 252 sessions, so no
later data is used. The bull state is the one with the higher mean return in training.

**Strategy.** 98% of equity in the ETF in the bull state, cash in the bear state, a 5% rebalance band.
Decisions at the close; limit orders at the signal close, repriced if unfilled, then a market order. IBKR
commissions, 1 bp spread, 1 bp slippage. $1M starting capital.

**Tests**, the same in both versions:

- **Buy and hold** through the same engine, with the same costs and fills.
- **Random-timing null:** the same machinery, but each day's state is drawn from a two-state Markov chain with
  the switching rates the fitted model found in training, so it holds the ETF about as often and trades about
  as often, at random times. p = share of null runs with a Sharpe ratio at least the model's.
- **Stationary block bootstrap** of daily returns (Politis and Romano 1994): 5,000 paths, 21-day mean block.
- **Success** requires all three: Sharpe above buy and hold's, null p ≤ 0.05, and a bootstrap 90% Sharpe
  interval above zero.

## 3. Version 1: λ chosen once

**Protocol.** 10-year training window, re-fitted every six months; λ in {25, 50, 100} chosen on SPY over
2006–2019 by Sharpe; 2020 onward held out; cash at 0%.

| λ | Sharpe 2006–19 | Sharpe 2020+ | Switches / year |
|---|---:|---:|---:|
| **25 (chosen)** | **0.74** | 0.50 | 5.6 |
| 50 | 0.64 | 0.46 | 3.4 |
| 100 | 0.60 | 0.40 | 2.1 |
| Buy and hold | 0.56 | 0.78 | — |

![Version 1 on SPY](results/regime_spy.png)

| SPY 2006–2026 | Jump model, λ = 25 | Buy and hold |
|---|---:|---:|
| Sharpe | 0.67 | 0.64 |
| CAGR | 6.1% | 10.2% |
| Maximum drawdown | −14.8% | −54.6% |
| Time invested | 65% | 99% |

- **Random timing:** p = 0.17 over the full period, 0.08 in development, 0.64 in the holdout (null median
  Sharpe 0.50, 0.44 and 0.60).
- **Bootstrap:** 90% Sharpe interval [0.34, 0.99], the only criterion met.
- The development lead came almost entirely from sitting out 2008–09. After 2020 the model was repeatedly in
  cash for sharp rebounds (2020, 2022–23).
- On QQQ, IWM and EFA with SPY's λ, buy and hold had the higher full-period Sharpe every time.
- Next-open market orders instead of limit orders changed the Sharpe ratio by 0.014 (0.665 vs 0.650).

## 4. Version 2: λ cross-validated every month

Version 1 chose λ once, on a period with one dominant bear market. Version 2 asks whether choosing λ inside
every training window, with protection against look-ahead, does better. Its protocol was committed before any
run, with one caveat stated up front: the 2020+ data had already been seen in version 1.

**Protocol.**

- 5-year training window (1,260 sessions), re-fitted on the first session of **every month**. The first SPY
  month with enough history is September 2000, so version 2 also covers the 2000–02 bear market.
- λ in {10, 25, 50, 100}, default 50, chosen by **5-fold blocked cross-validation** on the training window.
  Each one-year block is held out in turn; training days within 21 sessions of it on either side are dropped
  (purging and embargo, López de Prado 2018). The training data on either side of the gap share centroids, and
  no jump penalty is charged across the gap.
- Validation score: the Sharpe ratio, in excess of T-bills, of the strategy run on the held-out year with the
  model fitted on the rest, 2 bp per unit traded.
- **Default unless clearly better:** keep λ = 50 unless the best candidate beats it by more than one standard
  error of the five paired fold differences.
- Cash earns the 3-month T-bill rate.

**Results (SPY, September 2000 to November 2026, T-bill cash).**

| SPY | Version 2 | Buy and hold |
|---|---:|---:|
| Sharpe, full period | **0.55** | 0.49 |
| Sharpe, 2000–2019 | 0.60 | 0.37 |
| Sharpe, 2020+ (seen in version 1) | 0.39 | 0.79 |
| CAGR | 5.2% | 7.3% |
| Maximum drawdown | −23.1% | −54.4% |
| Time invested | 66% | 99% |

![Version 2 on SPY: equity, the λ chosen each month, and the random-timing null](results/v2/regime_spy_v2.png)

- **Criteria:** Sharpe above buy and hold (met); random-timing p = 0.42 against a null median of 0.52 (not
  met); bootstrap 90% interval [0.24, 0.86] (met). With cash at 0%, the Sharpe lead disappears (0.48 vs 0.48).
- **Choices:** the default λ = 50 was kept in 176 of 316 months; when overruled, CV mostly chose λ = 100,
  more persistence, the opposite of version 1's λ = 25. The choice flips often from month to month, a sign that
  the cross-validation separates the candidates only weakly.
- **Version 1 vs version 2** on 2006 onward with 0% cash: Sharpe 0.67 vs 0.52, maximum drawdown −15% vs −25%.
  Version 1's λ was chosen on part of that period, but version 2 is also worse after 2020 (0.32 vs 0.50).
- **Other ETFs:** buy and hold has the higher Sharpe on QQQ (0.77 vs 0.59), IWM (0.44 vs 0.37) and EFA (0.31 vs
  0.21); the model roughly halves the maximum drawdown on each.

Adding the 2000–02 bear market and choosing λ inside each window did not create a timing edge. The pattern of
version 1 repeats: the model is out of the market in long bear markets, which protects capital, and out of the
market in sharp rebounds, which gives most of it back.

## 5. A hidden Markov model in the same protocol

A natural question is whether the jump model is the right tool at all. The classic regime model is a Gaussian
hidden Markov model (Hamilton 1989; Rabiner 1989): each regime draws its features from its own multivariate
normal distribution, and regimes follow a Markov chain whose transition probabilities are estimated with
everything else, by EM. Persistence is learned rather than imposed by a penalty, so there is nothing to
cross-validate. The comparison was added to the version-2 protocol and committed before any HMM was fitted.

**Protocol.** Exactly version 2, with the jump model replaced by a two-state Gaussian HMM (full covariances
with a small ridge, 10 starts). The daily state is the one with the higher *filtered* probability, using
features up to that day only. 30 random-timing runs.

| SPY 2000-09 to 2026-12 | Gaussian HMM | Jump model v2 | Buy and hold |
|---|---:|---:|---:|
| Sharpe | **0.56** | 0.55 | 0.49 |
| Sharpe 2000–2019 | 0.54 | 0.60 | 0.37 |
| Sharpe 2020+ | 0.60 | 0.39 | 0.79 |
| CAGR | 4.4% | 5.2% | 7.3% |
| Maximum drawdown | −24.7% | −23.1% | −54.4% |
| Time invested | 57% | 66% | 99% |
| Switches a year | 8.2 | 3.9 | — |
| Costs ($1M start) | $55.6k | $32.1k | $0.7k |

![HMM and jump model on SPY](results/hmm/hmm_vs_jump.png)

- **Criteria:** Sharpe above buy and hold (met); random-timing p = 0.39 (not met); bootstrap 90% interval
  [0.25, 0.86] (met).
- **Against the jump model:** Sharpe difference +0.01, 90% paired-bootstrap interval [−0.20, 0.23]. The HMM
  switches twice as often and pays 70% more in costs. It beats the jump model on QQQ (0.71 vs 0.59) and loses
  on IWM (0.32 vs 0.37) and EFA (0.12 vs 0.21); buy and hold beats both on every other ETF.

The two models reach the same place by different routes: they identify the same long bear markets and
disagree about short episodes. Neither has timing skill that random timing with the same exposure cannot
match.

## 6. Limitations

- **One market, few bear markets.** Two decades of SPY contain two or three bear markets; any timing result
  rests heavily on them.
- **A drawdown guard applies to every run.** The backtester's risk manager flattens a book that falls 45% from
  its peak and lets it back in after a reset. SPY buy and hold hit this in November 2008 and in early 2009, as
  did many random-timing runs; the timing models never did. This makes buy and hold look slightly *worse*, so
  it favours the timing strategy.
- **Sharpe ratios are on raw daily returns**, not excess returns (the backtester's default and the
  pre-registered statistic). With cash earning T-bills that flatters the strategy that holds more cash. On
  returns in excess of T-bills (computed after the runs, `results/excess_sharpe.csv`) the version-2 model's
  Sharpe is 0.36 against 0.38 for buy and hold, so its one met criterion, a higher Sharpe than buy and hold,
  would not hold on excess returns. The HMM's is 0.33.
- **Passive limit fills are optimistic on daily bars** (queue position and adverse selection are not modelled);
  version 1's market-order run shows the conclusions do not depend on them.
- **The features and the ETF list were chosen before version 1** and are not tuned; version 2's 2020+ results
  are not a fresh test.
- **The cross-validation score is a simplified, vectorised version of the strategy** (close-to-close, flat
  costs); the traded month uses the full engine.

## 7. What would change the conclusion

1. **More markets and longer history**: other countries' indices and decades before 2000, to see more bear
   markets.
2. **Live paper trading**, comparing realised fills and costs with the backtest's assumptions.
3. **Using the regime as a risk input** (scaling exposure, not switching it off), which fits what the model
   is good at.

## Reproducing

```
pip install -e ".[dev]"
regimejump run                         # data through the quantcore pipeline
python scripts/regime_study.py         # Section 3 (version 1)
python scripts/regime_study_v2.py      # Section 4 (version 2)
python scripts/hmm_study.py            # Section 5
```

Protocols: [docs/preregistration.md](preregistration.md) (version 1) and `docs/preregistration_v2.md`
(version 2 and the HMM addendum).

## References

- Aydınhan, A. O., Kolm, P. N., Mulvey, J. M., Shu, Y. (2024). Identifying patterns in financial markets: extending the statistical jump model for regime identification. *Annals of Operations Research*.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Nystrup, P., Lindström, E., Madsen, H. (2020). Learning hidden Markov models with persistent states by penalizing jumps. *Expert Systems with Applications*, 150.
- Politis, D., Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2).
