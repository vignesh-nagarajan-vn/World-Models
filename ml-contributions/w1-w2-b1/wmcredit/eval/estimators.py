"""Estimators with confidence intervals for the inputs M1 takes as given:
the price-impact slope L_phi, the impact matrix K, and the local branching
ratio lambda-hat (math-derivations/README.md, "Not derivations").

  estimate_psi(ret, flow)              permanent-impact coefficient, robust SE
  estimate_L_phi(psi, se, X, X0, f)    transmitted slope of M3 Proposition P2
  estimate_L_phi_direct(sold, ret)     the same slope from returns after sales
  estimate_K(assets)                   impact matrix: diagonal from P2 per asset
  lambda_hat_ci(map, L_phi, ...)       lambda-hat = L_phi x sup of the smoothed
                                       map density, with a bootstrap interval

Inputs are the arrays of the data schema (docs/data_schema.md, SeriesDataset
and the liquidation map from the replayed state), so the same calls run on
real data. All formulas are M3's; the intervals are standard (sandwich
standard errors, the delta method through a monotone map, a bootstrap).
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import numpy as np

from .cascades import lambda_hat, smoothed_density
from .tails import _z


def _ols_robust(X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None):
    """Least squares with HC1 sandwich standard errors. Returns (beta, se)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if w is not None:
        sw = np.sqrt(np.asarray(w, float))
        X, y = X * sw[:, None], y * sw
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = (X * (e ** 2)[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv * (n / max(n - k, 1))
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0))


def estimate_psi(ret: np.ndarray, flow: np.ndarray, log_sigma: Optional[np.ndarray] = None, level: float = 0.95) -> dict:
    """psi in r_t = mu + psi flow_t + sigma_t eps_t (agents/price_process.py):
    the exchange log return per unit of arbitrage flow, flow being collateral
    sold at the exchange over the reference reserve X0. `log_sigma`, if given,
    weights the regression by 1 / sigma_t^2. Standard errors are HC1, so they
    stay valid when the volatility model is wrong."""
    ret, flow = np.asarray(ret, float), np.asarray(flow, float)
    X = np.stack([np.ones_like(flow), flow], 1)
    w = np.exp(-2.0 * np.asarray(log_sigma, float)) if log_sigma is not None else None
    beta, se = _ols_robust(X, ret, w)
    z = _z(level)
    n_active = int((flow != 0).sum())
    return {"psi": float(beta[1]), "se": float(se[1]), "ci": (float(beta[1] - z * se[1]), float(beta[1] + z * se[1])),
            "mu": float(beta[0]), "n": int(len(ret)), "n_nonzero_flow": n_active, "level": level}


def _L_of_psi(psi_abs: float, X: float, X0: float, f: float) -> float:
    k = psi_abs * (1.0 - f) * X / ((2.0 - f) * X0)
    return psi_abs * (1.0 - f) / (X0 * (1.0 + k))


def estimate_L_phi(psi: float, psi_se: float, X: float, X0: float, f: float, level: float = 0.95) -> dict:
    """M3 Proposition P2: L_phi = |psi| (1 - f) / (X0 (1 + k)), k = |psi| (1 - f) X / ((2 - f) X0),
    with X the current pool reserve of the collateral, X0 the reserve the
    price process was fitted against and f the pool fee. L_phi is increasing
    in |psi|, so the interval is the image of the interval for |psi| (clipped
    at 0). `se` is the delta-method standard error."""
    a = abs(float(psi))
    z = _z(level)
    lo, hi = max(a - z * psi_se, 0.0), a + z * psi_se
    k = a * (1.0 - f) * X / ((2.0 - f) * X0)
    dL = (1.0 - f) / (X0 * (1.0 + k) ** 2)
    return {"L_phi": _L_of_psi(a, X, X0, f), "ci": (_L_of_psi(lo, X, X0, f), _L_of_psi(hi, X, X0, f)), "se": float(dL * psi_se),
            "k": float(k), "psi_abs": a, "level": level}


def estimate_L_phi_direct(sold: np.ndarray, ret: np.ndarray, horizon: int = 6, level: float = 0.95) -> dict:
    """The check M3 names for P2: regress the exchange log return over the
    `horizon` steps after a step on the collateral force-sold in that step.
    The slope estimates -L_phi per unit of collateral, because arbitrage needs
    a few rounds to carry the pool move to the exchange. Overlapping windows
    are handled with a Newey-West (Bartlett) correction of width `horizon`.
    This is noisier than the formula route and is meant as a cross-check."""
    sold, ret = np.asarray(sold, float), np.asarray(ret, float)
    T = len(ret)
    if T <= horizon + 2:
        return {"L_phi": float("nan"), "ci": (float("nan"), float("nan")), "se": float("nan"), "n_sales": 0, "level": level}
    c = np.concatenate([[0.0], np.cumsum(ret)])
    fwd = c[horizon + 1: T + 1] - c[1: T - horizon + 1]          # sum of ret over (t, t + horizon]
    s = sold[: T - horizon]
    X = np.stack([np.ones_like(s), s], 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ fwd
    e = fwd - X @ beta
    g = X * e[:, None]
    S = g.T @ g
    for lag in range(1, horizon + 1):
        wgt = 1.0 - lag / (horizon + 1.0)
        G = g[lag:].T @ g[:-lag]
        S += wgt * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = float(math.sqrt(max(cov[1, 1], 0.0)))
    z = _z(level)
    L = float(-beta[1])
    return {"L_phi": L, "ci": (L - z * se, L + z * se), "se": se, "n_sales": int((s > 0).sum()), "horizon": horizon, "level": level}


def estimate_K(assets: Sequence[dict], level: float = 0.95) -> dict:
    """Impact matrix K of M1 Theorem 8. Each entry of `assets` is
    {name, psi, psi_se, X, X0, f}. The diagonal is P2's L_phi for that asset
    with its own pool and price process. Off-diagonal entries (pools sharing a
    numeraire) are not derived in M3, so they are returned as nan and listed
    in `not_estimated` instead of being set to zero silently."""
    n = len(assets)
    K = np.full((n, n), np.nan); lo = np.full((n, n), np.nan); hi = np.full((n, n), np.nan)
    for i, a in enumerate(assets):
        e = estimate_L_phi(a["psi"], a.get("psi_se", 0.0), a["X"], a["X0"], a["f"], level)
        K[i, i], lo[i, i], hi[i, i] = e["L_phi"], e["ci"][0], e["ci"][1]
    names = [a.get("name", str(i)) for i, a in enumerate(assets)]
    return {"K": K, "lo": lo, "hi": hi, "names": names, "level": level,
            "not_estimated": [(names[i], names[j]) for i in range(n) for j in range(n) if i != j]}


def lambda_hat_ci(m: np.ndarray, L_phi: float, lo: float, hi: float, h: float = 0.01, L_phi_se: float = 0.0,
                  L_phi_sampler: Optional[Callable[[np.random.Generator], float]] = None, B: int = 400,
                  level: float = 0.95, seed: int = 0) -> dict:
    """lambda-hat = L_phi x max over [lo, hi] of the Gaussian-smoothed density
    of the liquidation map m ([n, 2] of drop, mass), with a percentile
    bootstrap interval. Each replicate resamples positions with replacement
    and redraws L_phi (normal with `L_phi_se`, or from `L_phi_sampler`).

    Two cautions go with the number. The book on chain is a census, so the
    position bootstrap measures how much the estimate depends on individual
    positions, not sampling error in the usual sense. And the maximum of a
    kernel density is biased upward at small h, so the estimate is reported
    at h / 2, h and 2 h; if the three disagree, the smoothing matters more
    than the interval."""
    m = np.asarray(m, float).reshape(-1, 2)
    if len(m) == 0:
        return {"lambda_hat": 0.0, "ci": (0.0, 0.0), "by_bandwidth": {}, "n_positions": 0, "level": level, "h": h}
    point = lambda_hat(m, L_phi, lo, hi, h)
    rng = np.random.default_rng(seed)
    grid = np.linspace(lo, hi, max(int((hi - lo) / (h / 2)) + 2, 10))
    reps = np.empty(B)
    for b in range(B):
        mb = m[rng.integers(0, len(m), len(m))]
        Lb = L_phi_sampler(rng) if L_phi_sampler is not None else (L_phi + L_phi_se * rng.standard_normal() if L_phi_se > 0 else L_phi)
        reps[b] = max(Lb, 0.0) * smoothed_density(mb, grid, h).max()
    a = (1.0 - level) / 2.0
    ci = (float(np.quantile(reps, a)), float(np.quantile(reps, 1.0 - a)))
    return {"lambda_hat": float(point), "ci": ci, "boot_sd": float(reps.std(ddof=1)),
            "by_bandwidth": {"h/2": lambda_hat(m, L_phi, lo, hi, h / 2), "h": float(point), "2h": lambda_hat(m, L_phi, lo, hi, 2 * h)},
            "subcritical_share": float((reps < 1.0).mean()), "n_positions": int(len(m)), "level": level, "h": h}


def estimate_m1_inputs(series, state, cfg_reserve: float, lo: float, hi: float, h: float = 0.01, level: float = 0.95,
                       B: int = 400, seed: int = 0) -> dict:
    """All three from schema objects: a SeriesDataset (ret, flow_in) for psi,
    and a replayed WorldState (book, pool) for the map and the reserve."""
    from .cascades import liquidation_map
    ps = estimate_psi(series.ret, series.flow_in, level=level)
    Lp = estimate_L_phi(ps["psi"], ps["se"], state.dex.x, cfg_reserve, state.dex.fee, level)
    m = liquidation_map(state.collateral, state.debt, state.price, state.params)
    lam = lambda_hat_ci(m, Lp["L_phi"], lo, hi, h, Lp["se"], None, B, level, seed)
    K = estimate_K([{"name": "ETH", "psi": ps["psi"], "psi_se": ps["se"], "X": state.dex.x, "X0": cfg_reserve, "f": state.dex.fee}], level)
    return {"psi": ps, "L_phi": Lp, "K": K, "lambda": lam}
