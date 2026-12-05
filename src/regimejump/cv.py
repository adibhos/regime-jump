"""v2: choose the jump penalty inside every training window by purged blocked cross-validation.

See docs/preregistration_v2.md. For each candidate lambda and each of the k one-year folds of the window:

1. Fit the standardiser, the jump model and the bull label on the training sessions only (the window
   minus the validation block minus ``embargo`` sessions on each side). Training data in two pieces is
   fitted with shared centroids and no jump cost across the seam.
2. Infer each validation day's state online: the end state of the best path over the trailing
   ``inference_sessions`` feature rows up to that day (rows before the window are used only as this
   inference context, never for fitting).
3. Score the timing strategy on the validation block, close to close: ``bull_weight * (1 - cash_buffer)``
   in the asset when bull, else cash; cash earns the T-bill rate; ``cost_bps`` per unit of equity traded.
   Score = annualised Sharpe of returns in excess of the T-bill rate. Only day pairs (t, t+1) inside the
   block are used, so nothing after the block (or the window) is seen.

The default lambda is kept unless another beats it by more than one paired standard error
(:func:`quantcore.analysis.cv.default_unless_better`).
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from quantcore.analysis.cv import Choice, blocked_kfold, default_unless_better

from .config import RegimeConfig
from .features import Standardiser
from .jump_model import JumpModel

TRADING_DAYS = 252


def daily_cash_return(rate_annual: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Interest from close t to close t+1 at the rate known at t (actual/360, as the engine credits it)."""
    rate = rate_annual.reindex(rate_annual.index.union(dates)).ffill().loc[dates].fillna(0.0).to_numpy(float)
    days = np.diff(dates.values).astype("timedelta64[D]").astype(float)
    return np.append(rate[:-1] * days / 360.0, np.nan)          # aligned to t; the last has no t+1


def score_fold(r_log: np.ndarray, cash: np.ndarray, train: np.ndarray, segments: list[np.ndarray],
               val: np.ndarray, penalty: float, rc: RegimeConfig, offset: int, feats: pd.DataFrame) -> float:
    """Validation Sharpe for one lambda on one fold. Positions are relative to the window; ``offset``
    rows of inference context come first in ``feats`` / ``r_log`` / ``cash``."""
    rows = offset + train
    scaler = Standardiser.fit(feats.iloc[rows])
    x = scaler.transform(feats)
    seg_pos, start = [], 0
    for seg in segments:
        seg_pos.append(np.arange(start, start + len(seg)))
        start += len(seg)
    model = JumpModel(2, penalty, rc.n_init, seed=rc.seed).fit(x[rows], segments=seg_pos)
    rr = r_log[rows]
    means = [rr[model.train_states == k].mean() if (model.train_states == k).any() else -np.inf for k in (0, 1)]
    bull = int(np.argmax(means))
    v0, v1 = offset + int(val[0]), offset + int(val[-1])
    lo = max(v0 - rc.inference_sessions + 1, 0)
    states = model.online_states_windowed(x[lo:v1 + 1], rc.inference_sessions)[v0 - lo:]
    weight = np.where(states == bull, rc.bull_weight * (1.0 - rc.cash_buffer), 0.0)
    asset = np.expm1(r_log[v0 + 1:v1 + 1])                        # return from t to t+1, t in block[:-1]
    rf = cash[v0:v1]
    w = weight[:-1]
    turnover = np.abs(np.diff(weight[:-1], prepend=weight[0]))
    excess = w * asset + (1.0 - w) * rf - rc.cv_cost_bps / 1e4 * turnover - rf
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def load_rate(path: str | None) -> pd.Series | None:
    """Annual T-bill rate (decimal) by publication date, from a FRED-style CSV; None if no file."""
    if not path or not Path(path).exists():
        return None
    raw = pd.read_csv(path, index_col=0, parse_dates=True, na_values=["."])
    return (pd.to_numeric(raw.iloc[:, 0], errors="coerce").dropna() / 100.0).sort_index()


def choose_penalty_cached(feats: pd.DataFrame, r_log: pd.Series, rate_annual: pd.Series | None, rc: RegimeConfig,
                          n_window: int, as_of: pd.Timestamp) -> Choice:
    """:func:`choose_penalty` with an optional disk cache (``rc.cv_cache_dir``), keyed on every input."""
    if not rc.cv_cache_dir:
        return choose_penalty(feats, r_log, rate_annual, rc, n_window)
    parts = (rc.symbol, str(pd.Timestamp(as_of).date()), n_window, repr(rc), len(feats),
             round(float(np.nansum(feats.to_numpy())), 6), round(float(np.nansum(r_log.to_numpy())), 10),
             None if rate_annual is None else round(float(rate_annual.loc[:as_of].sum()), 6))
    key = hashlib.sha1(repr(parts).encode()).hexdigest()[:16]
    path = Path(rc.cv_cache_dir) / f"{rc.symbol}_{pd.Timestamp(as_of).date()}_{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    choice = choose_penalty(feats, r_log, rate_annual, rc, n_window)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")         # atomic: parallel runs may share the cache
    tmp.write_bytes(pickle.dumps(choice))
    os.replace(tmp, path)
    return choice


def choose_penalty(feats: pd.DataFrame, r_log: pd.Series, rate_annual: pd.Series | None, rc: RegimeConfig,
                   n_window: int) -> Choice:
    """Cross-validate lambda on the last ``n_window`` rows; earlier rows are inference context only."""
    offset = len(feats) - n_window
    if offset < 0:
        raise ValueError("not enough feature rows for the window")
    dates = feats.index
    cash = (daily_cash_return(rate_annual, dates) if rate_annual is not None else np.zeros(len(dates)))
    r = r_log.reindex(dates).to_numpy(float)
    scores: dict[float, list[float]] = {lam: [] for lam in rc.cv_penalties}
    for fold in blocked_kfold(n_window, rc.cv_folds, rc.cv_embargo):
        segs = fold.train_segments
        for lam in rc.cv_penalties:
            scores[lam].append(score_fold(r, cash, fold.train, segs, fold.validation, lam, rc, offset, feats))
    return default_unless_better(scores, float(rc.jump_penalty))
