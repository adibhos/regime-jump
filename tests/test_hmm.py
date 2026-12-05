"""The Gaussian HMM used in the task-8 comparison (synthetic data only)."""

import numpy as np
import pytest

from regimejump.hmm import GaussianHMM, _stationary


def planted(n=1500, seed=0, d=3):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() > 0.02 else 1 - s[t - 1]
    mu = np.array([[1.0] * d, [-1.0] * d])
    x = mu[s] + rng.normal(0, 0.8, (n, d))
    return x, s


def test_recovers_planted_states_and_persistence():
    x, s = planted()
    m = GaussianHMM(n_init=3, seed=1).fit(x)
    agree = (m.train_states == s).mean()
    assert max(agree, 1 - agree) > 0.95
    assert np.diag(m.trans).min() > 0.9
    assert np.isfinite(m.objective)


def test_filtered_probabilities_are_causal_and_normalised():
    x, _ = planted(800, seed=2)
    m = GaussianHMM(n_init=2, seed=0).fit(x)
    p = m.filtered_probs(x)
    assert np.allclose(p.sum(axis=1), 1.0)
    cut = 500
    y = x.copy()
    y[cut + 1:] += 5.0
    assert np.allclose(m.filtered_probs(y)[: cut + 1], p[: cut + 1])
    assert np.array_equal(m.online_states(x), p.argmax(axis=1))


def test_stationary_distribution():
    a = np.array([[0.9, 0.1], [0.3, 0.7]])
    pi = _stationary(a)
    assert np.allclose(pi @ a, pi) and pi[0] == pytest.approx(0.75)


def test_hmm_strategy_refuses_cv():
    from dataclasses import replace

    from regimejump.config import load_config
    from regimejump.strategy import HMMRegimeStrategy

    cfg = load_config("config/pipeline.yaml")
    with pytest.raises(ValueError):
        HMMRegimeStrategy(replace(cfg, regime=replace(cfg.regime, cv=True, jump_penalty=50.0)))
    assert HMMRegimeStrategy(replace(cfg, regime=replace(cfg.regime, cv=False))).name == "hmm_regime"
