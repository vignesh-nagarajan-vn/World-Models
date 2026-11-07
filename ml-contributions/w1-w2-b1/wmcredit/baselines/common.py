"""Shared pieces for the aggregate baselines: the aggregate state vector, the
conditioning inputs (exogenous inputs plus protocol parameters), the symlog
transform (DreamerV3) and the outcome mapping from aggregate trajectories.

Aggregate state y_t (10 dims):
  log1p liq_volume, log1p n_liq, ret, utilization, log total_debt,
  log total_collateral_value, hf_q05, hf_q25, hf_q50, dex_gap, log1p bad-debt increment
Conditioning u_t (9 dims): the 6 exogenous inputs and (lt, ltv, bonus).
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch

from ..sim.simulator import StepLog, aggregates
from ..protocol import fast

Y_DIM, U_DIM = 11, 9


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x)) if isinstance(x, torch.Tensor) else np.sign(x) * np.log1p(np.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x)) if isinstance(x, torch.Tensor) else np.sign(x) * np.expm1(np.abs(x))


def aggregate_series(logs: List[StepLog], params: fast.MarketParams) -> tuple:
    a = aggregates(logs)
    bad_inc = np.diff(np.concatenate([[0.0], a[:, 8]]))
    y = np.stack([np.log1p(a[:, 0]), np.log1p(a[:, 1]), a[:, 2], a[:, 4], np.log(np.maximum(a[:, 6], 1.0)),
                  np.log(np.maximum(a[:, 7], 1.0)), a[:, 9], a[:, 10], a[:, 11], a[:, 3], np.log1p(np.maximum(bad_inc, 0))], 1)
    x = np.array([l.x for l in logs])
    u = np.concatenate([x, np.tile([params.lt[0], params.ltv[0], params.bonus[0]], (len(logs), 1))], 1)
    return y.astype(np.float32), u.astype(np.float32)


def outcomes_from_y(y: np.ndarray, debt0: float) -> np.ndarray:
    """Map an aggregate trajectory [T, Y_DIM] to the six outcomes of world_model.OUTCOMES."""
    liq = np.expm1(np.maximum(y[:, 0], 0)).sum()
    n_liq = np.expm1(np.maximum(y[:, 1], 0)).sum()
    util = y[:, 3].mean()
    borrow = np.exp(y[-1, 4]) - debt0
    bad = np.expm1(np.maximum(y[:, 10], 0)).sum()
    cum = np.cumsum(y[:, 2])
    px = np.exp(cum)
    dd = float(np.max(1 - px / np.maximum.accumulate(px)))
    return np.array([liq, bad, util, borrow, n_liq, dd])


HURDLE_DIMS = [0, 1, 10]      # zero-inflated: liquidated volume, number of liquidations, bad-debt increment


def hurdle_nll(mean, log_sigma, logit_pos, target, is_zero):
    """Gaussian NLL on the non-hurdle dims, and for hurdle dims a Bernoulli
    'any activity' term plus a Gaussian term applied only when active.
    mean, log_sigma, target: [..., Y_DIM]; logit_pos: [..., len(HURDLE_DIMS)];
    is_zero: [..., len(HURDLE_DIMS)] bool (target was exactly zero before standardisation)."""
    import math as _m
    g = 0.5 * ((target - mean) / torch.exp(log_sigma)) ** 2 + log_sigma + 0.5 * _m.log(2 * _m.pi)
    active = (~is_zero).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logit_pos, active, reduction="none")
    hd = torch.tensor(HURDLE_DIMS)
    g_h = g[..., hd] * active
    mask = torch.ones(g.shape[-1], dtype=torch.bool); mask[hd] = False
    return g[..., mask].sum(-1) + g_h.sum(-1) + bce.sum(-1)


def hurdle_sample(mean, log_sigma, logit_pos, zero_level, gen):
    """Sample y: Gaussian everywhere, and on hurdle dims Bernoulli(active) times the Gaussian,
    else the standardised zero level."""
    y = mean + torch.exp(log_sigma) * torch.randn(mean.shape, generator=gen)
    hd = torch.tensor(HURDLE_DIMS)
    active = (torch.rand(logit_pos.shape, generator=gen) < torch.sigmoid(logit_pos)).float()
    y_h = active * torch.maximum(y[..., hd], zero_level) + (1 - active) * zero_level
    y = y.clone(); y[..., hd] = y_h
    return y


class Standardizer:
    def __init__(self, y: np.ndarray, u: np.ndarray):
        # columns that are constant in training (the protocol parameters before
        # any governance change) get scale 1, so a later change enters as a
        # moderate perturbation rather than a value of ten thousand
        ys, us = y.std(0), u.std(0)
        self.ym, self.ys = y.mean(0), np.where(ys < 1e-3, 1.0, ys)
        self.um, self.us = u.mean(0), np.where(us < 1e-3, 1.0, us)
        # sampling range: the training range, in standardised units (no extrapolation)
        self.lo = (y.min(0) - self.ym) / self.ys
        self.hi = (y.max(0) - self.ym) / self.ys
        self.zero_level = torch.tensor((0.0 - self.ym[HURDLE_DIMS]) / self.ys[HURDLE_DIMS], dtype=torch.float32)

    def clip(self, yn):
        return np.clip(yn, self.lo, self.hi)

    def is_zero(self, yn):
        """Hurdle-dim indicator of an exactly-zero original value, from standardised values."""
        z = self.zero_level.numpy()
        return np.abs(np.asarray(yn)[..., HURDLE_DIMS] - z) < 1e-6

    def y(self, y):
        return (y - self.ym) / self.ys

    def u(self, u):
        return (u - self.um) / self.us

    def y_inv(self, yn):
        return yn * self.ys + self.ym


def make_windows(y: np.ndarray, u: np.ndarray, L: int, stride: int = 8):
    ys, us = [], []
    for s in range(0, len(y) - L - 1, stride):
        ys.append(y[s: s + L + 1]); us.append(u[s: s + L + 1])
    return np.array(ys), np.array(us)
