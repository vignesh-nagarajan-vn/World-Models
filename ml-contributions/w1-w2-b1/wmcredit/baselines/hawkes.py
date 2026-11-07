"""Marked Hawkes process for liquidation events (B1 aggregate tail model).

Events are the steps with at least one liquidation, marked by their volume.
Intensity lambda(t) = mu + sum_{t_i < t} alpha exp(-beta (t - t_i)), fitted by
maximum likelihood (exact exponential-kernel recursion), simulated by Ogata's
thinning. Marks are resampled from the empirical distribution, with a fitted
mark-excitation that scales alpha by (1 + gamma * mark / mean mark), so bigger
liquidations excite more (the aggregate analogue of a cascade). Cascade sizes
come from clustering simulated events with the same quiet gap as the data.
The model never sees positions, so it fits past tails and cannot say how they
shift with the liquidation map (M1 Proposition 4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class HawkesFit:
    mu: float
    alpha: float
    beta: float
    gamma: float
    branching_ratio: float


class HawkesBaseline:
    name = "hawkes"

    def __init__(self):
        self.fit_: HawkesFit | None = None
        self.marks: np.ndarray | None = None

    @staticmethod
    def _loglik(theta, t, m, T):
        mu, alpha, beta, gamma = np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2]), np.exp(theta[3]) - 1
        w = 1.0 + gamma * m
        A = 0.0; ll = 0.0; prev = -np.inf
        for i in range(len(t)):
            A = (A + (w[i - 1] if i > 0 else 0.0)) * math.exp(-beta * (t[i] - prev)) if i > 0 else 0.0
            lam = mu + alpha * A
            ll += math.log(max(lam, 1e-300))
            prev = t[i]
        comp = mu * T + alpha / beta * np.sum(w * (1 - np.exp(-beta * (T - t))))
        return ll - comp

    def fit(self, events: np.ndarray, T: float):
        """events: [m, 2] (time, volume) sorted by time."""
        ev = events[np.argsort(events[:, 0])]
        t = ev[:, 0].astype(float)
        t = t + np.linspace(0, 1e-3, len(t))        # break ties within a step
        self.marks = ev[:, 1]
        m = self.marks / max(self.marks.mean(), 1e-12)
        best = None
        for a0 in (0.1, 0.5):
            for b0 in (0.2, 1.0):
                x0 = np.array([math.log(max(len(t) / T, 1e-4)), math.log(a0), math.log(b0), math.log(1.0)])
                res = minimize(lambda th: -self._loglik(th, t, m, T), x0, method="L-BFGS-B",
                               bounds=[(-15, 5), (-8, 3), (-6, 3), (0.0, 3)])
                if best is None or res.fun < best.fun:
                    best = res
        mu, alpha, beta, gamma = np.exp(best.x[0]), np.exp(best.x[1]), np.exp(best.x[2]), np.exp(best.x[3]) - 1
        n = alpha / beta * (1 + gamma * m.mean())
        self.fit_ = HawkesFit(mu, alpha, beta, gamma, n)
        return self

    def simulate(self, T: float, rng: np.random.Generator, max_events: int = 100_000) -> np.ndarray:
        f = self.fit_
        mean_mark = self.marks.mean()
        events = []; A = 0.0; t = 0.0; last = -np.inf; lam_bar = f.mu
        # Ogata thinning with the exponential-kernel state A
        while t < T and len(events) < max_events:
            lam_max = f.mu + f.alpha * A
            t_new = t + rng.exponential(1.0 / max(lam_max, 1e-12))
            if t_new > T:
                break
            A = A * math.exp(-f.beta * (t_new - t))
            lam = f.mu + f.alpha * A
            t = t_new
            if rng.random() < lam / max(lam_max, 1e-12):
                mark = float(rng.choice(self.marks))
                events.append((t, mark))
                A += 1.0 + f.gamma * mark / mean_mark
        return np.array(events).reshape(-1, 2)

    def sample_outcomes(self, T: float, n_samples: int, seed: int = 0) -> np.ndarray:
        """[n_samples, 2]: total liquidated volume and number of events over T."""
        out = []
        for s in range(n_samples):
            ev = self.simulate(T, np.random.default_rng(seed + 1000 * s))
            out.append([ev[:, 1].sum() if len(ev) else 0.0, len(ev)])
        return np.array(out)
