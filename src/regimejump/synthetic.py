"""Simulated markets with known regimes, to test whether the pipeline finds them.

A two-state Markov chain switches between a calm, rising "bull" regime and a volatile, falling
"bear" regime with mean durations ``bull_days`` / ``bear_days``. ``bear_mean = bull_mean`` and
``bear_vol = bull_vol`` gives a market with no regimes at all (the no-edge control).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from quantcore.data.calendar import trading_sessions
from quantcore.data.panel import PricePanel


@dataclass(frozen=True)
class RegimeSpec:
    years: float = 20.0
    bull_days: float = 500.0
    bear_days: float = 120.0
    bull_mean: float = 0.0006          # daily
    bull_vol: float = 0.008
    bear_mean: float = -0.0008
    bear_vol: float = 0.020
    symbol: str = "SPY"


def regime_market(spec: RegimeSpec, seed: int, start: str = "2000-01-03"):
    """(panel, groups, {"bull": true daily regime}) for a single simulated asset."""
    rng = np.random.default_rng(seed)
    end = (pd.Timestamp(start) + pd.DateOffset(days=int(365.25 * spec.years))).date()
    dates = trading_sessions(start, str(end))
    n = len(dates)
    bull = np.empty(n, dtype=bool)
    bull[0] = True
    for t in range(1, n):
        leave = 1.0 / (spec.bull_days if bull[t - 1] else spec.bear_days)
        bull[t] = (not bull[t - 1]) if rng.random() < leave else bull[t - 1]
    mu = np.where(bull, spec.bull_mean, spec.bear_mean)
    sd = np.where(bull, spec.bull_vol, spec.bear_vol)
    r = rng.normal(mu, sd)
    close = pd.DataFrame({spec.symbol: 100.0 * np.exp(np.cumsum(r))}, index=dates)
    open_ = close.shift(1).bfill() * np.exp(rng.normal(0, 0.3, (n, 1)) * sd[:, None])
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.5, (n, 1))) * sd[:, None])
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.5, (n, 1))) * sd[:, None])
    true = pd.DataFrame(True, index=dates, columns=close.columns)
    panel = PricePanel(adj_close=close, close=close, adj_high=hi, adj_low=lo, log_returns=np.log(close).diff(),
                       dollar_volume=close * 0 + 5e10, genuine=true, eligible=true, large_move=~true,
                       open=open_, dividend=close * 0.0)
    return panel, pd.Series({spec.symbol: "Index"}), {"bull": pd.Series(bull, index=dates)}
