"""Jump model, regime strategy, null and synthetic markets, all run through the core backtester."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from quantcore.engine.backtest import Backtester, with_backtest
from quantcore.engine.study import Job, run_job

from regimejump.config import JumpConfig, RegimeConfig, load_config
from regimejump.features import Standardiser, regime_features
from regimejump.jump_model import JumpModel, viterbi
from regimejump.strategy import BuyAndHoldStrategy, JumpRegimeStrategy, RandomRegimeStrategy
from regimejump.synthetic import RegimeSpec, regime_market

SPEC = RegimeSpec(years=16)
PANEL, GROUPS, TRUTH = regime_market(SPEC, seed=3)
RC = RegimeConfig(train_sessions=1260, n_init=3, refit_months=(1,))
CFG = load_config("config/pipeline.yaml")
# The drawdown guards are a live-trading catastrophe stop; here they would stop buy and hold in the
# simulated bear markets and blur the comparison of the models, so they are switched off.
CFG = replace(CFG, regime=RC, backtest=replace(CFG.backtest, benchmark="none"),
              risk=replace(CFG.risk, drawdown_flatten_pct=0.99, drawdown_reduce_pct=0.99, daily_loss_reduce_pct=0.99))
START = PANEL.close.index[RC.train_sessions + RC.feature_warmup + 5]
CFG = with_backtest(CFG, start=str(START.date()))


# -- the model --------------------------------------------------------------------------------------
def test_viterbi_trades_fit_against_switches():
    cost = np.array([[0, 1], [0, 1], [1, 0], [0, 1], [0, 1]], dtype=float)  # one day prefers state 1
    assert viterbi(cost, 0.0).tolist() == [0, 0, 1, 0, 0]
    assert viterbi(cost, 5.0).tolist() == [0, 0, 0, 0, 0]                    # not worth two switches


def test_penalty_zero_is_kmeans_and_penalty_buys_persistence():
    rng = np.random.default_rng(0)
    states = np.repeat([0, 1, 0, 1], 200)
    x = rng.normal(states[:, None] * 1.5, 1.0, (len(states), 3))
    loose = JumpModel(2, penalty=0.0, n_init=3).fit(x)
    tight = JumpModel(2, penalty=20.0, n_init=3).fit(x)
    assert np.count_nonzero(np.diff(tight.train_states)) < np.count_nonzero(np.diff(loose.train_states))
    agree = (tight.train_states == states).mean()
    assert max(agree, 1 - agree) > 0.95                                    # label order is arbitrary


def test_online_states_never_use_future_data():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (300, 3))
    m = JumpModel(2, penalty=5.0, n_init=2).fit(x)
    full = m.online_states(x)
    for t in (50, 150, 299):
        assert m.online_states(x[: t + 1])[-1] == full[t]
    changed = x.copy()
    changed[200:] += 10.0                                                  # a wild future
    assert (m.online_states(changed)[:200] == full[:200]).all()


def test_features_are_causal_and_standardised():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 600))
    f = regime_features(r, (5, 21))
    g = regime_features(r.iloc[:400], (5, 21))
    pd.testing.assert_frame_equal(f.iloc[:400], g)
    z = Standardiser.fit(f.dropna()).transform(f.dropna())
    assert np.abs(z).max() <= 4.0 and abs(z.mean()) < 0.1


def test_config_rejects_more_than_two_states():
    with pytest.raises(ValueError):
        RegimeConfig(n_states=3)


# -- the strategy on a market with known regimes ---------------------------------------------------
@pytest.fixture(scope="module")
def runs():
    out = {}
    for name, factory in (("jump", JumpRegimeStrategy), ("hold", BuyAndHoldStrategy)):
        out[name] = Backtester(CFG, PANEL, GROUPS, strategy_factory=factory).run()
    return out


def test_strategy_is_out_in_bear_regimes_and_beats_holding(runs):
    d = runs["jump"].daily
    invested = d["gross"] > 0.5 * d["equity"]
    truth = TRUTH["bull"].reindex(d.index)
    # held mostly in true bull regimes, mostly out in true bear regimes (detection lags a little)
    assert invested[truth].mean() > 0.6
    assert invested[~truth].mean() < 0.3
    sharpe = {k: r.daily["equity"].pct_change().mean() / r.daily["equity"].pct_change().std() for k, r in runs.items()}
    assert sharpe["jump"] > sharpe["hold"]


def test_refits_are_logged_and_limit_orders_used(runs):
    log = runs["jump"].formations
    assert len(log) >= 5 and {"bull_share", "switches", "bull_mean_ann"} <= set(log.columns)
    assert (log["bull_mean_ann"] > log["bear_mean_ann"]).all()
    kinds = set(runs["jump"].fills["kind"])
    assert kinds & {"limit_passive", "limit_marketable"}


def test_never_levered(runs):
    d = runs["jump"].daily
    assert (d["gross"] <= d["equity"] * 1.0001).all()


def test_null_switches_at_random_with_similar_exposure(runs):
    r = Backtester(CFG, PANEL, GROUPS, strategy_factory=lambda c: RandomRegimeStrategy(c, seed=4)).run()
    exposure = (r.daily["gross"] > 0).mean()
    assert 0.3 < exposure < 0.98
    assert len(r.round_trips) > 2


def _market(seed):
    return regime_market(RegimeSpec(years=12), seed)


def test_runs_through_the_core_study_runner():
    row = run_job(Job("synthetic", CFG, JumpRegimeStrategy, seed=5, market=_market,
                      warmup=RC.train_sessions + RC.feature_warmup + 5))
    assert np.isfinite(row["full_sharpe"]) and row["full_round_trips"] >= 1


def test_no_regime_market_gives_no_free_lunch():
    flat = RegimeSpec(years=16, bear_mean=SPEC.bull_mean, bear_vol=SPEC.bull_vol)
    panel, groups, _ = regime_market(flat, seed=6)
    cfg = with_backtest(CFG, start=str(panel.close.index[RC.train_sessions + RC.feature_warmup + 5].date()))
    jump = Backtester(cfg, panel, groups, strategy_factory=JumpRegimeStrategy).run()
    hold = Backtester(cfg, panel, groups, strategy_factory=BuyAndHoldStrategy).run()
    assert jump.daily["equity"].iloc[-1] <= hold.daily["equity"].iloc[-1] * 1.05


def test_strategy_config_round_trip(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("regime:\n  jump_penalty: 25\n  halflives: [5, 21]\n")
    c = load_config(f)
    assert isinstance(c, JumpConfig) and c.regime.jump_penalty == 25 and c.regime.halflives == (5, 21)
