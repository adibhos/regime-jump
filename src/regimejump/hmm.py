"""Two-state Gaussian hidden Markov model, the classic alternative to the jump model (task 8 comparison).

x_t | s_t = k  ~  N(mu_k, Sigma_k), two states,   P(s_t = j | s_{t-1} = i) = A_ij,   fitted by EM (Baum-Welch) in log
space from several k-means++ starts; the fit with the highest log-likelihood is kept. Each covariance gets a
small ridge (``reg`` x identity) so it stays invertible on the highly correlated regime features.

The interface matches :class:`regimejump.jump_model.JumpModel` (``fit``, ``train_states``, ``objective``,
``online_states``), so the strategy can use either:

* ``train_states``: the Viterbi (most likely) path on the training data;
* ``online_states(x)``: for each t, the state with the higher **filtered** probability
  P(s_t | x_1..x_t), from the forward pass started at the stationary distribution. Nothing after t is used.

The HMM has no penalty to tune: persistence comes from the fitted transition matrix. ``objective`` is the
negative log-likelihood (lower is better, as for the jump model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .jump_model import _kmeanspp


def _log_gauss(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x_t; mu_k, cov_k): (T, K)."""
    t_n, d = x.shape
    out = np.empty((t_n, len(mu)))
    for k in range(len(mu)):
        chol = np.linalg.cholesky(cov[k])
        z = np.linalg.solve(chol, (x - mu[k]).T)
        out[:, k] = -0.5 * (z * z).sum(axis=0) - np.log(np.diag(chol)).sum() - 0.5 * d * np.log(2 * np.pi)
    return out


def _scaled(logb: np.ndarray, a: np.ndarray, pi: np.ndarray):
    """Scaled forward-backward (Rabiner): alpha_hat, beta_hat, scale factors and the log-likelihood.

    Two states in plain Python floats (the hot loop of every EM step); gamma = alpha_hat * beta_hat.
    """
    shift = logb.max(axis=1)
    b = np.exp(logb - shift[:, None])
    t_n = len(b)
    b0, b1 = b[:, 0].tolist(), b[:, 1].tolist()
    a00, a01, a10, a11 = float(a[0, 0]), float(a[0, 1]), float(a[1, 0]), float(a[1, 1])
    f0, f1, sc = [0.0] * t_n, [0.0] * t_n, [0.0] * t_n
    x0, x1 = pi[0] * b0[0], pi[1] * b1[0]
    c = x0 + x1
    f0[0], f1[0], sc[0] = x0 / c, x1 / c, c
    for t in range(1, t_n):
        p0, p1 = f0[t - 1], f1[t - 1]
        x0 = (p0 * a00 + p1 * a10) * b0[t]
        x1 = (p0 * a01 + p1 * a11) * b1[t]
        c = x0 + x1
        f0[t], f1[t], sc[t] = x0 / c, x1 / c, c
    g0, g1 = [1.0] * t_n, [1.0] * t_n
    for t in range(t_n - 2, -1, -1):
        y0, y1 = b0[t + 1] * g0[t + 1], b1[t + 1] * g1[t + 1]
        c = sc[t + 1]
        g0[t], g1[t] = (a00 * y0 + a01 * y1) / c, (a10 * y0 + a11 * y1) / c
    alpha = np.column_stack([f0, f1])
    beta = np.column_stack([g0, g1])
    scale = np.asarray(sc)
    ll = float(np.log(scale).sum() + shift.sum())
    return alpha, beta, scale, b, ll


def _viterbi(logb: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    t_n, k = logb.shape
    v = log_pi + logb[0]
    back = np.zeros((t_n, k), dtype=np.int64)
    for t in range(1, t_n):
        s = v[:, None] + log_a
        back[t] = s.argmax(axis=0)
        v = s[back[t], np.arange(k)] + logb[t]
    path = np.empty(t_n, dtype=np.int64)
    path[-1] = int(v.argmax())
    for t in range(t_n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _stationary(a: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(a.T)
    p = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    p = np.abs(p) / np.abs(p).sum()
    return p


@dataclass
class GaussianHMM:
    n_states: int = 2
    n_init: int = 10
    seed: int = 0
    max_iter: int = 200
    tol: float = 1e-6
    reg: float = 1e-3
    means: np.ndarray | None = None
    covs: np.ndarray | None = None
    trans: np.ndarray | None = None
    start: np.ndarray | None = None
    train_states: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    objective: float = np.inf
    n_iter: int = 0

    def _em(self, x: np.ndarray, mu: np.ndarray, rng: np.random.Generator):
        t_n, d = x.shape
        k = self.n_states
        eye = np.eye(d)
        labels = np.argmin(((x[:, None, :] - mu[None]) ** 2).sum(axis=2), axis=1)
        cov = np.stack([np.cov(x[labels == j].T) + self.reg * eye if (labels == j).sum() > d
                        else np.cov(x.T) + self.reg * eye for j in range(k)])
        a = np.full((k, k), 0.05 / (k - 1))
        np.fill_diagonal(a, 0.95)
        pi = np.full(k, 1.0 / k)
        prev, it = -np.inf, 0
        while it < self.max_iter:
            it += 1
            logb = _log_gauss(x, mu, cov)
            alpha, beta, scale, b, ll = _scaled(logb, a, pi)
            gamma = alpha * beta
            nb = b[1:] * beta[1:] / scale[1:, None]
            xi = a * (alpha[:-1].T @ nb)
            w = gamma.sum(axis=0)
            if (w < 1e-8).any():
                break                                       # a state died: keep the last good fit
            mu = (gamma.T @ x) / w[:, None]
            cov = np.stack([((x - mu[j]).T * gamma[:, j]) @ (x - mu[j]) / w[j] + self.reg * eye for j in range(k)])
            a = xi / xi.sum(axis=1, keepdims=True)
            a = np.clip(a, 1e-10, None)
            a /= a.sum(axis=1, keepdims=True)
            pi = np.clip(gamma[0], 1e-10, None)
            pi /= pi.sum()
            if ll - prev < self.tol * abs(ll):
                break
            prev = ll
        return mu, cov, a, pi, ll, it

    def fit(self, x: np.ndarray) -> GaussianHMM:
        if self.n_states != 2:
            raise ValueError("this implementation is two-state only")
        x = np.asarray(x, dtype=float)
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            mu0 = _kmeanspp(x, self.n_states, rng)
            try:
                res = self._em(x, mu0, rng)
            except np.linalg.LinAlgError:
                continue
            if best is None or res[4] > best[4]:
                best = res
        if best is None:
            raise RuntimeError("every EM start failed")
        self.means, self.covs, self.trans, self.start, ll, self.n_iter = best
        self.objective = -ll
        self.train_states = _viterbi(_log_gauss(x, self.means, self.covs), np.log(self.trans), np.log(self.start))
        return self

    def filtered_probs(self, x: np.ndarray) -> np.ndarray:
        """P(s_t = k | x_1..x_t) for every t, started from the stationary distribution."""
        logb = _log_gauss(np.asarray(x, dtype=float), self.means, self.covs)
        return _scaled(logb, self.trans, _stationary(self.trans))[0]

    def online_states(self, x: np.ndarray) -> np.ndarray:
        return self.filtered_probs(x).argmax(axis=1)
