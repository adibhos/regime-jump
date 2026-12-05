"""Long / cash regime timing with a statistical jump model, on the quantcore engine.

Every ``refit_months`` the model is re-fitted on the trailing ``train_sessions`` of the asset's
own returns. The state with the higher average daily return in that training window is "bull".
Every day the online (filtered) state decides the target: ``bull_weight`` of equity in the asset
in the bull state, ``bear_weight`` (default 0 = cash) in the bear state. Signals use the close;
the core backtester fills them the next session (limit orders by default, see config).

``RandomRegimeStrategy`` is the null: identical fits, sizing and costs, but each day's state is
drawn from a two-state Markov chain with the switching rates the model itself found in training.
It holds the asset about as often and switches about as often, at random times. If the real
strategy cannot beat that, the model's *timing* is worth nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from quantcore.strategies.base import BookView, MarketSnapshot, PositionTarget, Strategy, StrategyOutput

from .config import JumpConfig
from .cv import choose_penalty_cached, load_rate
from .features import Standardiser, regime_features
from .hmm import GaussianHMM
from .jump_model import JumpModel


class JumpRegimeStrategy(Strategy):
    name = "jump_regime"

    def __init__(self, cfg: JumpConfig):
        self.cfg, self.rc = cfg, cfg.regime
        self.model: JumpModel | None = None
        self.scaler: Standardiser | None = None
        self.bull_state: int | None = None
        self.fit_month: tuple[int, int] | None = None
        self.fits: list[dict] = []
        self._rate: pd.Series | None = None
        self._rate_loaded = False

    # -- model -------------------------------------------------------------------------------------
    def _returns(self, snapshot: MarketSnapshot, sessions: int) -> pd.Series:
        px = snapshot.history(sessions + 1).adj_close[self.rc.symbol]
        return np.log(px).diff().dropna()

    def _features(self, snapshot: MarketSnapshot, sessions: int) -> tuple[pd.Series, pd.DataFrame]:
        r = self._returns(snapshot, sessions + self.rc.feature_warmup)
        f = regime_features(r, self.rc.halflives).iloc[self.rc.feature_warmup:].dropna()
        return r, f

    def _due(self, as_of: pd.Timestamp) -> bool:
        if self.model is None:
            return True
        return as_of.month in self.rc.refit_months and self.fit_month != (as_of.year, as_of.month)

    def fit(self, snapshot: MarketSnapshot) -> bool:
        rc = self.rc
        r, f = self._features(snapshot, rc.train_sessions)
        if len(f) < 0.9 * rc.train_sessions:
            return False
        penalty, cv_info = rc.jump_penalty, {}
        if rc.cv:
            penalty, cv_info = self._cross_validate(snapshot)
        scaler = Standardiser.fit(f)
        model = self._make_model(penalty).fit(scaler.transform(f))
        rr = r.reindex(f.index).to_numpy()
        means = [rr[model.train_states == k].mean() if (model.train_states == k).any() else -np.inf
                 for k in range(rc.n_states)]
        self.model, self.scaler, self.bull_state = model, scaler, int(np.argmax(means))
        self.fit_month = (snapshot.as_of.year, snapshot.as_of.month)
        bull = model.train_states == self.bull_state
        self.fits.append({
            "as_of": snapshot.as_of, "train_start": f.index[0], "train_end": f.index[-1],
            "bull_share": float(bull.mean()), "switches": int(np.count_nonzero(np.diff(model.train_states))),
            "bull_mean_ann": float(rr[bull].mean() * 252) if bull.any() else np.nan,
            "bear_mean_ann": float(rr[~bull].mean() * 252) if (~bull).any() else np.nan,
            "bull_vol_ann": float(rr[bull].std() * np.sqrt(252)) if bull.sum() > 1 else np.nan,
            "bear_vol_ann": float(rr[~bull].std() * np.sqrt(252)) if (~bull).sum() > 1 else np.nan,
            "objective": model.objective, "penalty": penalty, **cv_info})
        self._on_fit()
        return True

    def _cross_validate(self, snapshot: MarketSnapshot) -> tuple[float, dict]:
        """v2: lambda by purged blocked CV on the training window (docs/preregistration_v2.md)."""
        rc = self.rc
        if not self._rate_loaded:
            self._rate, self._rate_loaded = load_rate(rc.cv_rate_file), True
        r, f = self._features(snapshot, rc.train_sessions + rc.inference_sessions - 1)
        n = min(rc.train_sessions, len(f))
        choice = choose_penalty_cached(f, r, self._rate, rc, n, snapshot.as_of)
        means = choice.mean_scores
        info = {"cv_best": choice.best, "cv_overruled": choice.overruled, "cv_margin": choice.margin,
                "cv_se": choice.se, **{f"cv_score_{lam:g}": means[lam] for lam in rc.cv_penalties}}
        return float(choice.chosen), info

    def _make_model(self, penalty: float):
        return JumpModel(self.rc.n_states, penalty, self.rc.n_init, seed=self.rc.seed)

    def _on_fit(self) -> None:
        """Hook for subclasses (the null uses it to learn the switching rates)."""

    def is_bull(self, snapshot: MarketSnapshot) -> bool:
        _, f = self._features(snapshot, self.rc.inference_sessions)
        states = self.model.online_states(self.scaler.transform(f))
        return bool(states[-1] == self.bull_state)

    # -- Strategy contract -------------------------------------------------------------------------
    def on_bar(self, snapshot: MarketSnapshot, book: BookView) -> StrategyOutput:
        sym, rc = self.rc.symbol, self.rc
        close = snapshot.close([sym]).get(sym, np.nan)
        if not np.isfinite(close) or close <= 0:
            return StrategyOutput(snapshot.as_of, [])
        if self._due(snapshot.as_of) and not self.fit(snapshot) and self.model is None:
            return StrategyOutput(snapshot.as_of, [])
        bull = self.is_bull(snapshot)
        weight = rc.bull_weight if bull else rc.bear_weight
        target = float(np.trunc(weight * (1.0 - rc.cash_buffer) * book.capital / close))
        held = book.positions.get(sym, {}).get(sym, 0.0)
        diag = pd.DataFrame([{"symbol": sym, "bull": bull, "target": target, "held": held}])
        if target == held:
            return StrategyOutput(snapshot.as_of, [], diag)
        if target != 0 and held != 0 and np.sign(target) == np.sign(held) \
                and abs(target - held) * close < rc.rebalance_band * book.capital:
            return StrategyOutput(snapshot.as_of, [], diag)      # same regime, small drift: leave it
        event = "rebalance" if held and np.sign(held) == np.sign(target) else ("bull" if bull else "bear")
        if not snapshot.allow_new_entries and abs(target) > abs(held):
            return StrategyOutput(snapshot.as_of, [], diag)
        return StrategyOutput(snapshot.as_of, [PositionTarget(sym, {sym: target}, f"regime_{event}")], diag)

    def on_risk(self, closed: set[str], rejected: set[str]) -> None:
        pass                                                  # targets are re-derived from the book daily

    def formation_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.fits)

    def state(self) -> dict:
        return {"fits": len(self.fits), "bull_state": self.bull_state}


class RandomRegimeStrategy(JumpRegimeStrategy):
    """Null: same fits and sizing, regime drawn at random with the fitted switching rates."""

    name = "random_regime"

    def __init__(self, cfg: JumpConfig, seed: int = 0):
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)
        self.p_leave = {True: 0.0, False: 0.0}
        self.current: bool | None = None

    def _on_fit(self) -> None:
        s = self.model.train_states == self.bull_state
        for regime in (True, False):
            here = s[:-1] == regime
            n = int(here.sum())
            leave = int((here & (s[1:] != regime)).sum())
            self.p_leave[regime] = (leave + 1) / (n + 2)          # +1/+2 keeps both rates off 0 and 1
        if self.current is None:
            self.current = bool(self.rng.random() < s.mean())

    def is_bull(self, snapshot: MarketSnapshot) -> bool:
        if self.rng.random() < self.p_leave[self.current]:
            self.current = not self.current
        return self.current


class BuyAndHoldStrategy(JumpRegimeStrategy):
    """Benchmark through the same engine: always in the bull state (same costs, buffer and fills)."""

    name = "buy_and_hold"

    def _due(self, as_of: pd.Timestamp) -> bool:
        return False

    def is_bull(self, snapshot: MarketSnapshot) -> bool:
        return True

    def on_bar(self, snapshot: MarketSnapshot, book: BookView) -> StrategyOutput:
        self.model = self.model or JumpModel()                # never fitted: just satisfies the guard
        return super().on_bar(snapshot, book)


class HMMRegimeStrategy(JumpRegimeStrategy):
    """Task 8 comparison: the same strategy with a two-state Gaussian HMM in place of the jump model.

    Bull = the state with the higher mean training return; the daily state is the one with the higher
    filtered probability over the trailing ``inference_sessions``. The HMM has no penalty, so ``cv`` must be
    off (``jump_penalty`` is ignored).
    """

    name = "hmm_regime"

    def __init__(self, cfg: JumpConfig):
        if cfg.regime.cv:
            raise ValueError("the HMM has no penalty to cross-validate: set regime.cv to false")
        super().__init__(cfg)

    def _make_model(self, penalty: float):
        return GaussianHMM(self.rc.n_states, self.rc.n_init, seed=self.rc.seed)


class RandomHMMStrategy(RandomRegimeStrategy):
    """Null for the HMM: the HMM's own fitted switching rates, random timing."""

    name = "random_hmm"

    def _make_model(self, penalty: float):
        return GaussianHMM(self.rc.n_states, self.rc.n_init, seed=self.rc.seed)
