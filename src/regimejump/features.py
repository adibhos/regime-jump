"""Features the jump model clusters on, computed from one asset's daily returns.

Following Shu, Yu and Mulvey (2024): exponentially weighted statistics of daily returns at
several half-lives, so each day is described by its recent short-, medium- and longer-run
behaviour. Per half-life h:

    mean      EWM mean of daily log returns
    downside  log of the EWM downside deviation (root mean square of negative returns)
    sortino   mean / downside deviation

Every statistic at day t uses returns up to and including t only (``ewm`` is causal).
Standardisation uses the training window's mean and standard deviation, then is clipped,
so a crash day cannot dominate the distance on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def regime_features(returns: pd.Series, halflives: tuple[int, ...]) -> pd.DataFrame:
    r = returns.astype(float)
    neg = r.clip(upper=0.0) ** 2
    cols = {}
    for h in halflives:
        mean = r.ewm(halflife=h, min_periods=h).mean()
        dd = np.sqrt(neg.ewm(halflife=h, min_periods=h).mean())
        cols[f"mean_{h}"] = mean
        cols[f"downside_{h}"] = np.log(dd.clip(lower=1e-6))
        cols[f"sortino_{h}"] = mean / dd.clip(lower=1e-6)
    return pd.DataFrame(cols, index=r.index)


@dataclass
class Standardiser:
    mean: pd.Series
    std: pd.Series
    clip: float = 4.0

    @classmethod
    def fit(cls, features: pd.DataFrame, clip: float = 4.0) -> Standardiser:
        return cls(features.mean(), features.std().replace(0.0, 1.0), clip)

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        z = (features[self.mean.index] - self.mean) / self.std
        return z.clip(-self.clip, self.clip).to_numpy()
