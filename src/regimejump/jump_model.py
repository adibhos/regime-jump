"""Statistical jump model: k-means clustering of feature vectors with a penalty on switching state.

Fit (Nystrup, Lindström and Madsen 2020; Aydınhan, Kolm, Mulvey and Shu 2024):

    minimise  sum_t  0.5 * || x_t - mu_{s_t} ||^2   +   lambda * sum_t 1[s_t != s_{t-1}]
    over the state sequence s_1..s_T and the centroids mu_1..mu_K

by coordinate descent: with the centroids fixed, the best sequence is found exactly by dynamic
programming (a Viterbi pass whose transition cost is lambda for any switch); with the sequence
fixed, each centroid is the mean of its days. Each step can only lower the objective, so it
converges; several random starts (k-means++) guard against a poor local minimum.

``lambda = 0`` is plain k-means. Larger ``lambda`` buys persistence: a switch has to be worth
``lambda`` of fit, so one odd day no longer flips the regime. Unlike an HMM nothing is assumed
about the distribution of returns inside a regime.

Online use never looks ahead: :meth:`JumpModel.online_states` runs the same dynamic programme
forward and reports, for each day t, the end state of the best path through days <= t only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _sq_dist(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """0.5 * squared distance of every row of x to every centroid: (T, K)."""
    return 0.5 * ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)


def _forward(cost: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
    """Value of the best path ending in each state at each t, and the argmin predecessor."""
    t_n, k = cost.shape
    value = np.empty((t_n, k))
    back = np.zeros((t_n, k), dtype=np.int64)
    value[0] = cost[0]
    switch = penalty * (1.0 - np.eye(k))                    # [from, to]
    for t in range(1, t_n):
        total = value[t - 1][:, None] + switch               # (from, to)
        back[t] = total.argmin(axis=0)
        value[t] = cost[t] + total[back[t], np.arange(k)]
    return value, back


def _viterbi2(cost: np.ndarray, penalty: float) -> np.ndarray:
    """Two-state Viterbi on plain floats (the hot loop of every fit), identical to the general one.

    With d = value(1) - value(0), the forward pass is d_t = gap_t + clip(d_{t-1}, -penalty, penalty),
    and the best predecessor of state 0 is 1 iff d_{t-1} < -penalty, of state 1 is 0 iff d_{t-1} >= penalty
    (ties resolved toward state 0, as ``argmin`` does).
    """
    gap = (cost[:, 1] - cost[:, 0]).tolist()
    n = len(gap)
    lo, hi = -penalty, penalty
    from0 = [False] * n          # state 0 at t came from state 1
    from1 = [False] * n          # state 1 at t came from state 0
    d = gap[0]
    for t in range(1, n):
        from0[t] = d < lo
        from1[t] = d >= hi
        d = gap[t] + (lo if d < lo else hi if d > hi else d)
    states = np.empty(n, dtype=np.int64)
    s = 1 if d < 0 else 0
    states[-1] = s
    for t in range(n - 1, 0, -1):
        if s == 0:
            s = 1 if from0[t] else 0
        else:
            s = 0 if from1[t] else 1
        states[t - 1] = s
    return states


def viterbi(cost: np.ndarray, penalty: float) -> np.ndarray:
    """Exact minimiser of sum cost[t, s_t] + penalty * #switches (smoothed: uses the whole sample)."""
    if cost.shape[1] == 2 and len(cost):
        return _viterbi2(cost, penalty)
    value, back = _forward(cost, penalty)
    states = np.empty(len(cost), dtype=np.int64)
    states[-1] = int(value[-1].argmin())
    for t in range(len(cost) - 1, 0, -1):
        states[t - 1] = back[t, states[t]]
    return states


def _kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centroids = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = _sq_dist(x, np.array(centroids)).min(axis=1)
        p = d / d.sum() if d.sum() > 0 else None
        centroids.append(x[rng.choice(len(x), p=p)])
    return np.array(centroids)


@dataclass
class JumpModel:
    n_states: int = 2
    penalty: float = 50.0
    n_init: int = 10
    max_iter: int = 50
    seed: int = 0
    centroids: np.ndarray | None = field(default=None, repr=False)
    objective: float = np.inf
    train_states: np.ndarray | None = field(default=None, repr=False)

    def fit(self, x: np.ndarray, segments: list[np.ndarray] | None = None) -> JumpModel:
        """Fit on the rows of ``x``. ``segments`` (row-position arrays, each contiguous in time) splits
        the sample where days were removed, e.g. a cross-validation block: the pieces share centroids,
        each gets its own best path, and no jump penalty is charged across a seam."""
        x = np.asarray(x, dtype=float)
        if len(x) < 2 * self.n_states:
            raise ValueError("not enough observations to fit")
        if segments is None:
            segments = [np.arange(len(x))]
        order = np.concatenate(segments)
        if len(order) != len(x) or not np.array_equal(np.sort(order), np.arange(len(x))):
            raise ValueError("segments must cover every row of x exactly once")
        rng = np.random.default_rng(self.seed)
        best = (np.inf, None, None)
        for _ in range(self.n_init):
            mu = _kmeanspp(x, self.n_states, rng)
            states = None
            for _ in range(self.max_iter):
                cost = _sq_dist(x, mu)
                new = np.empty(len(x), dtype=np.int64)
                for seg in segments:
                    new[seg] = viterbi(cost[seg], self.penalty)
                if states is not None and np.array_equal(new, states):
                    break
                states = new
                for j in range(self.n_states):
                    if (states == j).any():
                        mu[j] = x[states == j].mean(axis=0)
            switches = sum(np.count_nonzero(np.diff(states[seg])) for seg in segments)
            obj = float(_sq_dist(x, mu)[np.arange(len(x)), states].sum() + self.penalty * switches)
            if obj < best[0]:
                best = (obj, mu.copy(), states.copy())
        self.objective, self.centroids, self.train_states = best
        return self

    def online_states(self, x: np.ndarray) -> np.ndarray:
        """State at each t using only x[:t+1]: the end state of the best path so far (filtered)."""
        if self.centroids is None:
            raise RuntimeError("fit the model first")
        value, _ = _forward(_sq_dist(np.asarray(x, dtype=float), self.centroids), self.penalty)
        return value.argmin(axis=1)

    def smoothed_states(self, x: np.ndarray) -> np.ndarray:
        """Best full-sample path. Uses future data: for describing history only, never for trading."""
        return viterbi(_sq_dist(np.asarray(x, dtype=float), self.centroids), self.penalty)

    def online_states_windowed(self, x: np.ndarray, window: int) -> np.ndarray:
        """For every t, the online state from a path that starts ``window`` rows back (at most).

        Equal to ``online_states(x[t - window + 1 : t + 1])[-1]`` for each t, which is how the strategy
        infers the state day by day, but computed for all t at once. Two states only: the forward
        recursion reduces to the cost gap d_t = (c1 - c0)_t + clip(d_{t-1}, -lambda, lambda), state 1 iff
        d_t < 0 (ties go to state 0, as ``argmin`` does).
        """
        if self.centroids is None:
            raise RuntimeError("fit the model first")
        if self.n_states != 2:
            raise ValueError("the windowed fast path needs exactly two states")
        cost = _sq_dist(np.asarray(x, dtype=float), self.centroids)
        gap = cost[:, 1] - cost[:, 0]
        n = len(gap)
        t = np.arange(n)
        start = np.maximum(t - window + 1, 0)
        d = gap[start].copy()
        for step in range(1, window):
            pos = start + step
            live = pos <= t
            d = np.where(live, gap[np.minimum(pos, n - 1)] + np.clip(d, -self.penalty, self.penalty), d)
        return (d < 0).astype(np.int64)
