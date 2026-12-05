"""v2: fast two-state paths, segment fits, per-window CV of lambda, and the strategy hook."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from quantcore.analysis.cv import blocked_kfold
from quantcore.engine.backtest import Backtester, with_backtest

from regimejump.config import RegimeConfig, load_config
from regimejump.cv import choose_penalty, daily_cash_return, score_fold
from regimejump.features import regime_features
from regimejump.jump_model import JumpModel, _forward, viterbi
from regimejump.strategy import JumpRegimeStrategy
from regimejump.synthetic import RegimeSpec, regime_market


def _general_viterbi(cost, penalty):
    value, back = _forward(cost, penalty)
    s = np.empty(len(cost), dtype=np.int64)
    s[-1] = int(value[-1].argmin())
    for t in range(len(cost) - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


@pytest.mark.parametrize("seed", range(8))
def test_two_state_viterbi_equals_the_general_one(seed):
    rng = np.random.default_rng(seed)
    cost = rng.exponential(1.0, (400, 2))
    cost[rng.random(400) < 0.05] = 1.0                                   # exact ties
    for penalty in (0.0, 0.5, 2.0, 10.0):
        assert np.array_equal(viterbi(cost, penalty), _general_viterbi(cost, penalty))


@pytest.mark.parametrize("seed", range(4))
def test_windowed_online_states_equal_day_by_day_inference(seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0, 1, (150, 3)), rng.normal(1.5, 1, (100, 3)), rng.normal(0, 1, (150, 3))])
    m = JumpModel(2, penalty=4.0, n_init=2).fit(x)
    fast = m.online_states_windowed(x, 60)
    slow = np.array([m.online_states(x[max(0, t - 59): t + 1])[-1] for t in range(len(x))])
    assert np.array_equal(fast, slow)


def test_segment_fit_charges_no_jump_across_the_seam():
    rng = np.random.default_rng(0)
    a, b = rng.normal(-2, 0.3, (100, 2)), rng.normal(2, 0.3, (100, 2))
    x = np.vstack([a, b])                                    # a hard switch exactly at the seam
    seg = [np.arange(100), np.arange(100, 200)]
    one = JumpModel(2, penalty=1e6, n_init=3).fit(x)                  # one path: cannot afford the switch
    two = JumpModel(2, penalty=1e6, n_init=3).fit(x, segments=seg)    # two pieces: free to differ
    assert len(set(one.train_states)) == 1
    assert len(set(two.train_states[:100])) == 1 and len(set(two.train_states[100:])) == 1
    assert two.train_states[0] != two.train_states[-1]
    with pytest.raises(ValueError):
        JumpModel(2).fit(x, segments=[np.arange(100)])


def test_cash_return_uses_the_rate_known_at_t():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    rate = pd.Series([0.036, 0.072], index=pd.DatetimeIndex(["2020-01-01", "2020-01-06"]))
    cash = daily_cash_return(rate, dates)
    assert cash[0] == pytest.approx(0.036 / 360) and cash[1] == pytest.approx(0.036 * 3 / 360)
    assert np.isnan(cash[2])


SPEC = RegimeSpec(years=12)
PANEL, GROUPS, TRUTH = regime_market(SPEC, seed=3)
RC = RegimeConfig(train_sessions=1260, n_init=2, refit_months=tuple(range(1, 13)), cv=True, cv_rate_file=None)


def _window(rc, end):
    px = PANEL.adj_close[rc.symbol].iloc[: end + 1]
    r = np.log(px).diff().dropna()
    f = regime_features(r, rc.halflives).iloc[rc.feature_warmup:].dropna()
    return r, f


def test_fold_score_ignores_data_outside_training_and_the_block():
    rc = RC
    r, f = _window(rc, 1800)
    f = f.iloc[-(rc.train_sessions + rc.inference_sessions - 1):]
    offset = len(f) - rc.train_sessions
    rr = r.reindex(f.index).to_numpy(float)
    cash = np.zeros(len(f))
    fold = blocked_kfold(rc.train_sessions, 5, 21)[2]
    base = score_fold(rr, cash, fold.train, fold.train_segments, fold.validation, 50.0, rc, offset, f)
    # features and returns in the embargo zone after the block are never used
    after = offset + int(fold.validation[-1]) + 1
    emb = np.arange(after, after + 21)
    f3 = f.copy()
    f3.iloc[emb] = f3.iloc[emb] * 5.0
    rr3 = rr.copy()
    rr3[emb] = 0.05
    assert score_fold(rr3, cash, fold.train, fold.train_segments, fold.validation, 50.0, rc, offset, f3) \
        == pytest.approx(base)


def test_choose_penalty_returns_a_candidate_with_a_full_table():
    r, f = _window(RC, 1800)
    f = f.iloc[-(RC.train_sessions + RC.inference_sessions - 1):]
    c = choose_penalty(f, r, None, RC, RC.train_sessions)
    assert c.chosen in RC.cv_penalties and c.scores.shape == (5, 4)
    assert c.default == 50.0


def test_config_requires_the_default_in_the_grid():
    with pytest.raises(ValueError):
        RegimeConfig(cv=True, jump_penalty=30.0)


def test_strategy_logs_the_monthly_choice():
    cfg = load_config("config/pipeline.yaml")
    cfg = replace(cfg, regime=RC, backtest=replace(cfg.backtest, benchmark="none"))
    start = PANEL.close.index[RC.train_sessions + RC.inference_sessions + RC.feature_warmup + 5]
    end = PANEL.close.index[RC.train_sessions + RC.inference_sessions + RC.feature_warmup + 70]
    cfg = with_backtest(cfg, start=str(start.date()), end=str(end.date()))
    r = Backtester(cfg, PANEL, GROUPS, strategy_factory=JumpRegimeStrategy).run()
    fits = r.formations
    assert len(fits) >= 3                                                 # monthly refits
    assert fits["penalty"].isin(RC.cv_penalties).all()
    assert {"cv_best", "cv_overruled", "cv_score_50"} <= set(fits.columns)
