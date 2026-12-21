"""Exchange (CEX) price process: the exogenous part of the world.

log return r_t = mu + psi * flow_t + sigma(x_t) eps_t,  eps ~ N(0, 1),
    sigma(x) = exp(s0 + w . x_gated),  flow_t = arbitrage ETH sold at the CEX / DEX reserve.
psi is the permanent-impact coefficient (how forced sales reach the oracle
through arbitrage); with it the simulator's price-impact map phi has
L_phi = psi * a * (2 - f) / X per step of arbitrage, which is the quantity
M1 takes as given. Fitted by Gaussian maximum likelihood; the gate decides
which x the volatility can read.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class PriceProcess(nn.Module):
    def __init__(self, x_dim: int = 6, sigma0: float = 0.012):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.psi = nn.Parameter(torch.tensor(0.0))
        self.s0 = nn.Parameter(torch.tensor(math.log(sigma0)))
        self.w = nn.Parameter(torch.zeros(x_dim))

    def log_sigma(self, x: torch.Tensor) -> torch.Tensor:
        return self.s0 + x @ self.w

    def log_prob(self, ret: torch.Tensor, flow: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ls = self.log_sigma(x)
        m = self.mu + self.psi * flow
        return -0.5 * ((ret - m) / torch.exp(ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi)

    @torch.no_grad()
    def sample(self, x: np.ndarray, flow: float, rng: np.random.Generator) -> float:
        xt = torch.tensor(x if x.size else np.zeros(self.w.shape[0]), dtype=torch.float32)
        s = float(torch.exp(self.log_sigma(xt)))
        return float(self.mu) + float(self.psi) * flow + s * rng.standard_normal()

    @property
    def fitted(self):
        return {"mu": float(self.mu), "psi": float(self.psi), "sigma0": float(torch.exp(self.s0)), "w": self.w.detach().numpy().round(4).tolist()}


class ReplayPriceProcess:
    """Replays a realised path of exogenous innovations eps_t and keeps the
    model's own permanent-impact term: r_t = psi * flow_t + eps_t. This is M2's
    conditioning on the realised exogenous path x_{1:H} (common random
    numbers): every counterfactual faces the same external shocks while the
    endogenous feedback through forced sales and arbitrage stays live.
    `reset()` restarts the path and calls `on_reset` (the borrower's own reset). With psi = 0 it replays the total return."""

    def __init__(self, eps, psi: float = 0.0, on_reset=None):
        self.eps = np.asarray(eps, float)
        self.psi = float(psi)
        self.on_reset = on_reset
        self.t = 0

    def reset(self):
        self.t = 0
        if self.on_reset is not None:
            self.on_reset()

    def sample(self, x, flow, rng):
        e = self.eps[min(self.t, len(self.eps) - 1)]
        self.t += 1
        return float(self.psi * flow + e)

    @property
    def fitted(self):
        return {"replay": True, "psi": self.psi}


def innovations(ret: np.ndarray, flow_in: np.ndarray, psi: float) -> np.ndarray:
    """Recover eps_t = r_t - psi * flow_t from a logged series."""
    return np.asarray(ret, float) - psi * np.asarray(flow_in, float)


@dataclass
class TruePriceProcess:
    sigma0: float = 0.012
    psi: float = -0.5              # log CEX move per unit (arb ETH sold / DEX reserve)
    drift: float = 0.0

    def sample(self, x, flow, rng):
        # x here is the raw input vector; vol_index is input 2
        s = self.sigma0 * math.exp(x[2]) if x.size else self.sigma0
        return self.drift + self.psi * flow + s * rng.standard_normal()

    @property
    def fitted(self):
        return {"mu": self.drift, "psi": self.psi, "sigma0": self.sigma0}
