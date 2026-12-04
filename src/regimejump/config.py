"""Regime-strategy configuration: the core config plus a ``regime`` section."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from quantcore.config import PipelineConfig
from quantcore.config import load_config as _load_config


@dataclass(frozen=True)
class RegimeConfig:
    """Statistical jump model and the long / cash rule built on it (docs/preregistration.md)."""

    symbol: str = "SPY"                   # the asset traded and the source of the features
    n_states: int = 2
    jump_penalty: float = 50.0            # lambda: cost of a regime switch in standardised feature units
    halflives: tuple[int, ...] = (5, 10, 21)
    train_sessions: int = 2520            # ~10 years of trailing history per fit
    refit_months: tuple[int, ...] = (1, 7)  # re-fit on the first session of these months
    inference_sessions: int = 252         # online state = best path over this trailing window
    feature_warmup: int = 150             # extra history so the EWM statistics have converged
    n_init: int = 10
    bull_weight: float = 1.0              # fraction of equity held in the asset in the bull state
    bear_weight: float = 0.0              # ... and in the bear state (0 = cash, negative = short)
    cash_buffer: float = 0.02             # keep this much equity in cash so costs never cause leverage
    rebalance_band: float = 0.05          # trade only if the holding is this far (of equity) from target
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_states != 2:
            raise ValueError("the long / cash rule needs exactly two states (bull, bear)")
        if self.train_sessions < 504:
            raise ValueError("train_sessions must cover at least two years")


@dataclass(frozen=True)
class JumpConfig(PipelineConfig):
    regime: RegimeConfig = field(default_factory=RegimeConfig)


def load_config(path: str | Path | None = None) -> JumpConfig:
    return _load_config(path, cls=JumpConfig)
