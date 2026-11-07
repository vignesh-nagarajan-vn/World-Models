"""GARCH(1,1)-t price model with an aggregate liquidation response (B1).

Returns: r_t = mu + sigma_t eps_t, eps ~ t_nu, sigma_t^2 = omega + a r_{t-1}^2 + b sigma_{t-1}^2,
fitted by maximum likelihood. Liquidated volume per step is modelled as an
aggregate response to the price move, v_t = debt_t * k * max(-r_t - c, 0)^q,
with (k, c, q) fitted by least squares on the training window (a Kesten-type
multiplicative aggregate). Tails of simulated cascades then come from the
GARCH volatility clustering, with no agent structure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


@dataclass
class GARCHFit:
    mu: float
    omega: float
    a: float
    b: float
    nu: float
    k: float
    c: float
    q: float


class GARCHBaseline:
    name = "garch"

    def __init__(self):
        self.fit_: GARCHFit | None = None

    @staticmethod
    def _nll(theta, r):
        mu, omega, a, b, nu = theta[0], math.exp(theta[1]), 1 / (1 + math.exp(-theta[2])), 1 / (1 + math.exp(-theta[3])), 2.1 + math.exp(theta[4])
        if a + b >= 0.999:
            return 1e10
        e = r - mu
        s2 = np.empty_like(r); s2[0] = e.var()
        for t in range(1, len(r)):
            s2[t] = omega + a * e[t - 1] ** 2 + b * s2[t - 1]
        z = e / np.sqrt(s2)
        ll = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2)) - 0.5 * np.log(s2) \
            - (nu + 1) / 2 * np.log1p(z * z / (nu - 2))
        return -ll.sum()

    def fit(self, ret: np.ndarray, liq_volume: np.ndarray, debt: np.ndarray):
        r = np.asarray(ret, float)
        x0 = np.array([r.mean(), math.log(0.1 * r.var() + 1e-12), math.log(0.1 / 0.9), math.log(0.8 / 0.2), math.log(4.0)])
        res = minimize(lambda th: self._nll(th, r), x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        th = res.x
        mu, omega, a, b, nu = th[0], math.exp(th[1]), 1 / (1 + math.exp(-th[2])), 1 / (1 + math.exp(-th[3])), 2.1 + math.exp(th[4])
        # aggregate liquidation response: v = debt * k * max(-r - c, 0)^q
        best = None
        for c in np.linspace(0.0, 0.03, 7):
            for q in (1.0, 1.5, 2.0):
                f = np.maximum(-r - c, 0) ** q * debt
                k = float((f * liq_volume).sum() / max((f * f).sum(), 1e-12))
                err = ((liq_volume - k * f) ** 2).sum()
                if best is None or err < best[0]:
                    best = (err, k, c, q)
        self.fit_ = GARCHFit(mu, omega, a, b, nu, best[1], best[2], best[3])
        self.s2_last = float(omega / max(1 - a - b, 1e-3))
        # event definition matched to the data: a step counts as a liquidation
        # step when the response reaches the smallest realised per-step volume
        pos = liq_volume[liq_volume > 0]
        self.v_event = float(pos.min()) if len(pos) else 0.0
        return self

    def simulate(self, T: int, debt0: float, rng: np.random.Generator, s2_0: float | None = None):
        f = self.fit_
        s2 = self.s2_last if s2_0 is None else s2_0
        e_prev = 0.0
        r = np.empty(T); v = np.empty(T)
        for t in range(T):
            s2 = f.omega + f.a * e_prev ** 2 + f.b * s2
            eps = rng.standard_t(f.nu) * math.sqrt((f.nu - 2) / f.nu)
            e_prev = math.sqrt(s2) * eps
            r[t] = f.mu + e_prev
            v[t] = debt0 * f.k * max(-r[t] - f.c, 0.0) ** f.q
        return r, v

    def sample_outcomes(self, T: int, debt0: float, n_samples: int, seed: int = 0) -> np.ndarray:
        """[n_samples, 3]: total liquidated volume, number of liquidation steps, max drawdown."""
        out = []
        for s in range(n_samples):
            r, v = self.simulate(T, debt0, np.random.default_rng(seed + 1000 * s))
            px = np.exp(np.cumsum(r))
            out.append([v.sum(), (v >= self.v_event).sum(), float(np.max(1 - px / np.maximum.accumulate(px)))])
        return np.array(out)

    def sample_series(self, T: int, debt0: float, n_samples: int, seed: int = 0):
        return [self.simulate(T, debt0, np.random.default_rng(seed + 1000 * s)) for s in range(n_samples)]
