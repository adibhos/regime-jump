"""Sharpe ratios on returns in excess of T-bills for every stored run (plan task 14; secondary statistic).

The pre-registered statistic in this repo is the Sharpe ratio of raw daily returns (zero risk-free rate,
quantcore's ``summary``). The replication repo reports Sharpe on returns in excess of the 3-month T-bill rate.
This script adds the excess-return version next to the raw one for every run whose daily equity curve is
stored, so the two repos can be compared. No verdict changes: verdicts stay on the pre-registered statistic.

Excess return on session t = equity return from close t-1 to close t minus DTB3 (FRED, annual %, value known
at t-1, carried forward) x calendar days / 360, the same convention as the engine's cash interest.
Random-timing null runs store summaries only, so null p-values are not recomputed on this statistic.

Usage:  python scripts/excess_sharpe.py   (writes docs/results/excess_sharpe.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RATES = Path("data_store/rates/DTB3.csv")
OUT = Path("docs/results/excess_sharpe.csv")
RUNS = {  # label -> daily equity file
    "v1 chosen (SPY, jump)": "docs/results/daily_spy_chosen.csv",
    "v2 SPY jump (CV lambda)": "docs/results/v2/daily_SPY_v2.csv",
    "v2 SPY jump, cash at 0%": "docs/results/v2/daily_SPY_v2_cash0.csv",
    "v2 SPY buy and hold": "docs/results/v2/daily_SPY_hold.csv",
    "v2 QQQ jump": "docs/results/v2/daily_QQQ_v2.csv",
    "v2 IWM jump": "docs/results/v2/daily_IWM_v2.csv",
    "v2 EFA jump": "docs/results/v2/daily_EFA_v2.csv",
    "HMM SPY": "docs/results/hmm/daily_SPY_hmm.csv",
    "HMM QQQ": "docs/results/hmm/daily_QQQ_hmm.csv",
    "HMM IWM": "docs/results/hmm/daily_IWM_hmm.csv",
    "HMM EFA": "docs/results/hmm/daily_EFA_hmm.csv",
}


def daily_rf(dates: pd.DatetimeIndex) -> pd.Series:
    """T-bill return from close t-1 to close t (DTB3 at t-1, carried forward, Act/360)."""
    raw = pd.read_csv(RATES)
    raw.columns = ["date", "rate"]
    s = pd.Series(pd.to_numeric(raw["rate"], errors="coerce").to_numpy(), index=pd.to_datetime(raw["date"]))
    s = s.dropna().sort_index()
    s = s.reindex(s.index.union(dates)).ffill().loc[dates]
    days = pd.Series(dates, index=dates).diff().dt.days
    return (s.shift(1) / 100.0 * days / 360.0).fillna(0.0)


def sharpe(x: pd.Series) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan")


def main() -> int:
    rows = []
    for label, path in RUNS.items():
        if not Path(path).exists():
            print(f"missing {path}, skipped")
            continue
        eq = pd.read_csv(path, index_col=0, parse_dates=True)["equity"].dropna()
        r = eq.pct_change().dropna()
        rf = daily_rf(r.index)
        rows.append({"run": label, "start": r.index[0].date(), "end": r.index[-1].date(),
                     "sharpe_raw": sharpe(r), "sharpe_excess_tbill": sharpe(r - rf),
                     "mean_tbill_ann": float(rf.mean() * 252)})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
