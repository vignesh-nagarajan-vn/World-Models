"""Evaluation metrics shared by every model and baseline.

  crps(samples, y)        continuous ranked probability score from samples
  nll_kde / nll_gauss     negative log-likelihood of y under the sample cloud
  hill(x, k)              Hill tail-index estimator on the k largest values
  cvar(x, beta)           conditional value at risk (mean above the beta-quantile)
  ks_upper(a, b, q)       Kolmogorov-Smirnov distance restricted to the upper tail
  jump_frequency(x, thr)  share of values above a threshold
"""
from __future__ import annotations

import math

import numpy as np


def crps(samples: np.ndarray, y: float) -> float:
    s = np.sort(np.asarray(samples, float))
    n = len(s)
    if n == 0:
        return float("nan")
    term1 = np.abs(s - y).mean()
    # E|X - X'| via the sorted-sample identity
    i = np.arange(1, n + 1)
    term2 = 2.0 * np.sum((2 * i - n - 1) * s) / (n * n)
    return float(term1 - 0.5 * term2)


def crps_vector(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([crps(samples[:, j], y[j]) for j in range(samples.shape[1])])


def nll_gauss(samples: np.ndarray, y: float, floor: float = 1e-8) -> float:
    m, s = float(np.mean(samples)), float(np.std(samples)) + floor
    return 0.5 * ((y - m) / s) ** 2 + math.log(s) + 0.5 * math.log(2 * math.pi)


def nll_kde(samples: np.ndarray, y: float) -> float:
    s = np.asarray(samples, float)
    n = len(s)
    h = 1.06 * (s.std() + 1e-8) * n ** (-0.2)
    dens = np.exp(-0.5 * ((y - s) / h) ** 2).sum() / (n * h * math.sqrt(2 * math.pi))
    return float(-math.log(max(dens, 1e-300)))


def hill(x: np.ndarray, k: int | None = None) -> float:
    """Hill estimator of the tail index alpha on the k largest positive values."""
    x = np.sort(np.asarray(x, float)[np.asarray(x, float) > 0])[::-1]
    if len(x) < 5:
        return float("nan")
    k = k or max(5, int(0.1 * len(x)))
    k = min(k, len(x) - 1)
    logs = np.log(x[:k]) - np.log(x[k])
    return float(1.0 / max(logs.mean(), 1e-12))


def cvar(x: np.ndarray, beta: float = 0.99) -> float:
    x = np.sort(np.asarray(x, float))
    if len(x) == 0:
        return float("nan")
    q = np.quantile(x, beta)
    tail = x[x >= q]
    return float(tail.mean()) if len(tail) else float(q)


def ks_upper(a: np.ndarray, b: np.ndarray, q: float = 0.9) -> float:
    """KS distance between the conditional upper tails above the pooled q-quantile."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    thr = np.quantile(np.concatenate([a, b]), q)
    ta, tb = a[a >= thr], b[b >= thr]
    if len(ta) < 2 or len(tb) < 2:
        return float("nan")
    grid = np.sort(np.concatenate([ta, tb]))
    Fa = np.searchsorted(np.sort(ta), grid, side="right") / len(ta)
    Fb = np.searchsorted(np.sort(tb), grid, side="right") / len(tb)
    return float(np.max(np.abs(Fa - Fb)))


def jump_frequency(x: np.ndarray, thr: float) -> float:
    x = np.asarray(x, float)
    return float((x > thr).mean()) if len(x) else float("nan")


def boot_ci(f, x, B: int = 400, seed: int = 0):
    """Percentile bootstrap 95% interval of a statistic of a sample."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    v = np.array([f(x[i]) for i in idx])
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return (float(lo), float(hi))


def tail_table(sim: np.ndarray, real: np.ndarray, jump_thr: float | None = None) -> dict:
    """Compare a model's cascade-size sample with the realised one. CVaR is
    reported at the highest level the realised sample supports (at least ten
    points in the tail), with bootstrap intervals on the Hill index and CVaR."""
    real = np.asarray(real, float)
    jump_thr = jump_thr if jump_thr is not None else float(np.quantile(real, 0.95)) if len(real) else 0.0
    beta = 1.0 - max(0.01, 10.0 / max(len(real), 1))
    sim = np.asarray(sim, float)
    base = {"cvar_level": beta, "hill_real": hill(real), "cvar_real": cvar(real, beta),
            "hill_real_ci": boot_ci(hill, real), "cvar_real_ci": boot_ci(lambda z: cvar(z, beta), real),
            "jump_freq_real": jump_frequency(real, jump_thr), "n_real": int(len(real))}
    if len(sim) == 0:
        base.update({"n_model": 0, "hill_model": float("nan"), "cvar_model": 0.0, "ks_upper": float("nan"), "jump_freq_model": 0.0,
                     "hill_model_ci": (float("nan"), float("nan")), "cvar_model_ci": (float("nan"), float("nan"))})
        return base
    base.update({"n_model": int(len(sim)), "hill_model": hill(sim), "cvar_model": cvar(sim, beta),
                 "hill_model_ci": boot_ci(hill, sim), "cvar_model_ci": boot_ci(lambda z: cvar(z, beta), sim),
                 "ks_upper": ks_upper(sim, real), "jump_freq_model": jump_frequency(sim, jump_thr)})
    return base
