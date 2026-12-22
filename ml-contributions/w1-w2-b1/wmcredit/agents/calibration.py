"""Action rates by position size (protocol v6).

The borrower policy is fitted per borrower-day, so a few large positions weigh little in its likelihood, and on its own
training rows it repays and withdraws too often for them. A rollout sums over dollars, where those positions are most of
the book. `fit_offsets` adds one constant per action and debt size to the logits, chosen so that the expected number of
each action equals the number recorded on the training rows of that size. Nothing else in the policy changes.
"""
from __future__ import annotations

import numpy as np

from .flow_sizes import DEBT_EDGES, N_DEBT

PRIOR = 5.0                                        # pseudo-actions: a size with few recorded actions stays near no correction


def debt_from_z(z: np.ndarray) -> np.ndarray:
    """Debt in USD from the observed quantities: collateral value times threshold over health factor."""
    return np.exp(z[:, 7].astype(float)) * z[:, 4] / np.exp(z[:, 0].astype(float))


def size_group(z: np.ndarray) -> np.ndarray:
    return np.digitize(debt_from_z(z), DEBT_EDGES)


def fit_offsets(logits: np.ndarray, resp: np.ndarray, action: np.ndarray, group: np.ndarray, iterations: int = 100) -> np.ndarray:
    """[N_DEBT, 5] offsets. logits [N, K, 5], resp [N, K] type probabilities of each row's address."""
    out = np.zeros((N_DEBT, 5))
    for g in range(N_DEBT):
        m = group == g
        if not m.any():
            continue
        lg, r, seen = logits[m].astype(float), resp[m], np.bincount(action[m], minlength=5)[1:]
        for _ in range(iterations):
            e = lg + out[g]
            p = np.exp(e - e.max(2, keepdims=True)); p /= p.sum(2, keepdims=True)
            step = np.log((seen + PRIOR) / ((p * r[:, :, None]).sum((0, 1))[1:] + PRIOR))
            out[g, 1:] += step
            if np.abs(step).max() < 1e-6:
                break
    return out
