"""Borrower policy with latent agent types (W2).

Each position belongs to one of K latent types. Given the protocol quantities
z and the gated exogenous inputs x, a type-k policy puts a categorical
distribution over {nothing, top up, repay, borrow, withdraw} and, for an
action with a size, a Beta distribution over the fraction of the relevant
balance. Types are latent per address and are learned by EM: the E-step
computes each address's posterior over types from all its recorded actions,
the M-step fits the policies by weighted maximum likelihood. Training uses
only per-address action likelihoods, never aggregate outcomes (RQ3's design).

`TrueBorrower` is the synthetic ground truth: linear logits per type in the
same family, so recovery can be tested exactly (tests/test_agents.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import Z_DIM
from ..sim.exogenous import INPUT_NAMES

N_ACTIONS = 5
EPS = 1e-3


def _beta_logpdf(frac: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    f = frac.clamp(EPS, 1 - EPS)
    return (a - 1) * torch.log(f) + (b - 1) * torch.log1p(-f) + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)


class BorrowerPolicy(nn.Module):
    """K type-specific policies sharing a trunk. hidden=0 gives linear logits."""

    def __init__(self, z_dim: int = Z_DIM, x_dim: int = len(INPUT_NAMES), K: int = 3, hidden: int = 32):
        super().__init__()
        self.K, self.z_dim, self.x_dim, self.hidden = K, z_dim, x_dim, hidden
        d_in = z_dim + x_dim
        if hidden > 0:
            self.trunk = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
            d_out = hidden
        else:
            self.trunk = nn.Identity()
            d_out = d_in
        self.heads = nn.Linear(d_out, K * N_ACTIONS)
        self.frac_ab = nn.Parameter(torch.zeros(K, N_ACTIONS, 2))      # softplus -> Beta(a, b)
        self.log_mix = nn.Parameter(torch.zeros(K))
        self.register_buffer("z_mean", torch.zeros(z_dim))
        self.register_buffer("z_std", torch.ones(z_dim))

    def set_normalisation(self, z: np.ndarray) -> None:
        """Standardise z. Features that are constant in training (the
        liquidation threshold before any governance change) get a scale of a
        tenth of their level, so a later parameter change enters as a moderate
        perturbation instead of a huge one."""
        mean, std = z.mean(0), z.std(0)
        std = np.maximum(std, np.maximum(0.1 * np.abs(mean), 1e-4))
        self.z_mean = torch.tensor(mean, dtype=torch.float32)
        self.z_std = torch.tensor(std, dtype=torch.float32)

    def logits(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """[N, K, 5] action logits per type."""
        h = self.trunk(torch.cat([(z - self.z_mean) / self.z_std, x], -1))
        return self.heads(h).view(-1, self.K, N_ACTIONS)

    def log_prob(self, z: torch.Tensor, x: torch.Tensor, action: torch.Tensor, frac: torch.Tensor) -> torch.Tensor:
        """[N, K] log-likelihood of each (action, fraction) under each type."""
        lg = F.log_softmax(self.logits(z, x), -1)
        lp_act = lg.gather(2, action.view(-1, 1, 1).expand(-1, self.K, 1)).squeeze(2)
        ab = F.softplus(self.frac_ab) + 0.5
        a = ab[:, :, 0][:, action].T          # [N, K]
        b = ab[:, :, 1][:, action].T
        lp_frac = _beta_logpdf(frac.view(-1, 1), a, b)
        has_size = (action != 0).view(-1, 1).float()
        return lp_act + has_size * lp_frac

    @torch.no_grad()
    def act(self, z: np.ndarray, x: np.ndarray, rng: np.random.Generator, types: Optional[np.ndarray] = None,
            offset: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """offset [n, 5] is added to every type's logits (the size calibration of agents/calibration.py)."""
        n = z.shape[0]
        zt = torch.tensor(z, dtype=torch.float32)
        xt = torch.tensor(np.broadcast_to(x, (n, self.x_dim)) if x.size else np.zeros((n, self.x_dim)), dtype=torch.float32)
        lg = self.logits(zt, xt)
        if offset is not None:
            lg = lg + torch.tensor(offset, dtype=torch.float32)[:, None, :]
        probs = F.softmax(lg, -1).numpy()           # [n, K, 5]
        if types is None:
            mix = F.softmax(self.log_mix, 0).numpy()
            types = rng.choice(self.K, size=n, p=mix)
        pr = probs[np.arange(n), types]
        u = rng.random(n)
        action = (u[:, None] > pr.cumsum(1)).sum(1).clip(0, N_ACTIONS - 1)
        ab = (F.softplus(self.frac_ab) + 0.5).numpy()
        a, b = ab[types, action, 0], ab[types, action, 1]
        frac = np.clip(rng.beta(a, b), EPS, 1 - EPS)
        frac[action == 0] = 0.5
        return action, frac


class GatedX:
    """Helper so the policy sees x only through the gate mask (x * mask)."""
    pass


@dataclass
class TrueBorrower:
    """Synthetic ground truth: per-type linear logits in (z, x) and fixed Beta sizes."""
    W: np.ndarray          # [K, 5, Z_DIM + 6]
    b: np.ndarray          # [K, 5]
    ab: np.ndarray         # [K, 5, 2]
    types: np.ndarray      # [n] type per address
    mix: np.ndarray        # [K]
    x_dim: int = 6

    def act(self, z: np.ndarray, x: np.ndarray, rng: np.random.Generator, types: Optional[np.ndarray] = None):
        n = z.shape[0]
        types = self.types if types is None else types
        xx = np.broadcast_to(x, (n, self.x_dim)) if x.size else np.zeros((n, self.x_dim))
        inp = np.concatenate([z, xx], 1)
        logits = np.einsum("kaj,nj->nka", self.W, inp) + self.b[None]
        logits = logits[np.arange(n), types]
        logits -= logits.max(1, keepdims=True)
        pr = np.exp(logits); pr /= pr.sum(1, keepdims=True)
        u = rng.random(n)
        action = (u[:, None] > pr.cumsum(1)).sum(1).clip(0, N_ACTIONS - 1)
        a, b = self.ab[types, action, 0], self.ab[types, action, 1]
        frac = np.clip(rng.beta(a, b), EPS, 1 - EPS)
        frac[action == 0] = 0.5
        return action, frac

    def action_probs(self, z: np.ndarray, x: np.ndarray, types: np.ndarray) -> np.ndarray:
        n = z.shape[0]
        xx = np.broadcast_to(x, (n, self.x_dim)) if x.size else np.zeros((n, self.x_dim))
        inp = np.concatenate([z, xx], 1)
        logits = np.einsum("kaj,nj->nka", self.W, inp) + self.b[None]
        logits = logits[np.arange(n), types]
        logits -= logits.max(1, keepdims=True)
        pr = np.exp(logits); return pr / pr.sum(1, keepdims=True)


def default_true_borrower(n: int, rng: np.random.Generator, K: int = 3, mix=(0.5, 0.3, 0.2)) -> TrueBorrower:
    """Three behavioural types. Feature order: see features.Z_NAMES then INPUT_NAMES.
    log_hf index 0, borrow_rate 1, ltv_headroom 5; gas is x index 0 (z_dim + 0)."""
    W = np.zeros((K, N_ACTIONS, Z_DIM + 6)); b = np.zeros((K, N_ACTIONS))
    g = Z_DIM + 0
    # type 0: cautious. Tops up or repays when log HF is low; top-ups cost gas.
    W[0, 1, 0] = -9.0; b[0, 1] = 1.0; W[0, 1, g] = -0.6
    W[0, 2, 0] = -7.0; b[0, 2] = 0.2
    W[0, 3, 0] = 1.5;  b[0, 3] = -5.5; W[0, 3, 1] = -20.0
    b[0, 4] = -6.0
    # type 1: passive. Rarely acts; occasional repay.
    b[1, 1] = -5.0; W[1, 1, 0] = -2.0
    b[1, 2] = -4.0; W[1, 2, 0] = -1.0
    b[1, 3] = -6.0; b[1, 4] = -6.0
    # type 2: leverage seeker. Borrows more when safe and rates are low, withdraws, tops up only when very close.
    W[2, 1, 0] = -12.0; b[2, 1] = -1.5; W[2, 1, g] = -0.6
    b[2, 2] = -5.0
    W[2, 3, 0] = 2.5; b[2, 3] = -3.0; W[2, 3, 1] = -25.0
    W[2, 4, 0] = 1.5; b[2, 4] = -4.5
    ab = np.ones((K, N_ACTIONS, 2)) * 2.0
    ab[:, 1] = (2.0, 5.0); ab[:, 2] = (2.0, 6.0); ab[:, 3] = (3.0, 3.0); ab[:, 4] = (2.0, 8.0)
    ab[0, 1] = (4.0, 4.0); ab[2, 3] = (5.0, 2.0)
    types = rng.choice(K, size=n, p=np.array(mix))
    return TrueBorrower(W, b, ab, types, np.array(mix))
