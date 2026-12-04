# Regime timing with a statistical jump model

[![CI](https://github.com/adibhos/regime-jump/actions/workflows/ci.yml/badge.svg)](https://github.com/adibhos/regime-jump/actions/workflows/ci.yml)

Can a **statistical jump model** tell bull markets from bear markets early enough to be worth trading? It is
re-fitted only on trailing data, and the question is whether it pays after costs and with real limit-order
execution.

The strategy holds an equity-index ETF in the model's bull state and cash in its bear state. It is tested
walk-forward on SPY from 2006, against buy and hold and against random timing with the same exposure. The
protocol was fixed in [docs/preregistration.md](docs/preregistration.md) before any real-data run.

Built on the shared [quant-core](https://github.com/adibhos/quant-core) package: the same data pipeline,
backtester, IBKR cost model, risk manager and study runner as the
[pairs-trading project](https://github.com/adibhos/algorithmic-trading). This repository adds only the model,
the strategy and the study.

## Results

See [docs/results.md](docs/results.md).

## The model

A statistical jump model (Nystrup et al. 2020; Aydınhan, Kolm, Mulvey and Shu 2024) is k-means clustering with
a penalty λ on every change of state:

```
minimise   Σ_t ½‖x_t − μ_{s_t}‖²  +  λ · #switches
```

- **Fitting** alternates two steps:
  - an exact dynamic-programming pass for the state sequence;
  - centroid means for each state.
- **λ = 0** gives plain k-means. A larger λ gives fewer, longer regimes.
- **No distribution is assumed** for returns, which is the main advantage over Gaussian HMMs on fat-tailed
  data.
- **Features:** exponentially weighted mean, downside deviation and Sortino ratio of daily returns, at
  half-lives of 5, 10 and 21 days (following Shu, Yu and Mulvey 2024).

**No look-ahead.** Each day's state is the end of the best path through data up to that close: the online
(filtered) state. The smoothed full-sample path is never used for trading. A test checks that changing
future data never changes past states.

## Layout

```
src/regimejump/
  jump_model.py   JumpModel: fit, online_states (tradeable), smoothed_states (description only)
  features.py     causal EWM features, train-window standardisation
  strategy.py     JumpRegimeStrategy (long / cash), RandomRegimeStrategy (null), BuyAndHoldStrategy
  synthetic.py    simulated markets with known regimes (and without any)
  config.py       JumpConfig = quantcore config + the `regime` section
scripts/regime_study.py   the pre-registered study, end to end
config/pipeline.yaml      ETFs, costs, widened single-asset risk limits (documented), limit-order fills
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install "quantcore[dev] @ git+https://github.com/adibhos/quant-core@v0.2.0"
pip install -e ".[dev]"
regimejump run                       # download + clean + validate SPY, QQQ, IWM, EFA since 1995 (core pipeline)
pytest                               # model, no-look-ahead, synthetic regimes, null; no network
python scripts/regime_study.py       # the whole pre-registered study (~25 min on 10 cores)
```

## References

- Aydınhan, A. O., Kolm, P. N., Mulvey, J. M., Shu, Y. (2024). Identifying patterns in financial markets: extending the statistical jump model for regime identification. *Annals of Operations Research*.
- Nystrup, P., Lindström, E., Madsen, H. (2020). Learning hidden Markov models with persistent states by penalizing jumps. *Expert Systems with Applications*, 150.
- Shu, Y., Yu, C., Mulvey, J. M. (2024). Downside risk reduction using regime-switching signals: a statistical jump model approach. arXiv:2402.05272.
- Politis, D., Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).
