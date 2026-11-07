"""Sparse exogenous interface (W2): a learned gate deciding which external
inputs each consumer (borrower policy, liquidator, arbitrageur, price process)
can read.

gate_c = 1[sigmoid(logits_c) > 0.5] per consumer c (straight-through gradient
through the sigmoid); the consumer sees x * gate_c. Training minimises the summed negative log-likelihood of the
consumers over several pre-crisis regimes (environments) plus
    lambda_sparse * sum_c sum_j gate_cj             (L1 on the open gates)
    lambda_inv    * sum_c Var_e [NLL_c(e)]          (V-REx, Krueger et al. 2021)
The invariance term penalises consumers whose fit quality differs across
environments, which is what a spurious input produces when its relation to
the target changes between regimes. At evaluation the gate is hard-thresholded
at 0.5. Arms: "none" (all closed), "dense" (all open, no penalties), "sparse".
The theory for why this should help under shift is cited, not claimed
(Peters et al. 2016; Rojas-Carulla et al. 2018; Christiansen et al. 2022).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

CONSUMERS = ["borrower", "liquidator", "arbitrageur", "price"]


class SparseGate(nn.Module):
    def __init__(self, x_dim: int = 6, mode: str = "sparse", init_logit: float = 0.0):
        super().__init__()
        self.mode = mode
        self.x_dim = x_dim
        self.logits = nn.ParameterDict({c: nn.Parameter(torch.full((x_dim,), init_logit)) for c in CONSUMERS})
        self.hard = False

    def gate(self, consumer: str) -> torch.Tensor:
        """Hard 0/1 mask in the forward pass with the sigmoid's gradient in the
        backward pass (straight-through estimator), so training and evaluation
        see the same mask and a consumer's weights cannot compensate for a
        gate that is closing."""
        if self.mode == "none":
            return torch.zeros(self.x_dim)
        if self.mode == "dense":
            return torch.ones(self.x_dim)
        g = torch.sigmoid(self.logits[consumer])
        g_hard = (g > 0.5).float()
        if self.hard:
            return g_hard
        return g_hard + g - g.detach()

    def mask(self, x: torch.Tensor, consumer: str) -> torch.Tensor:
        return x * self.gate(consumer)

    @torch.no_grad()
    def apply(self, x: np.ndarray, consumer: str) -> np.ndarray:
        return (torch.tensor(x, dtype=torch.float32) * self.gate(consumer)).numpy()

    def l1(self) -> torch.Tensor:
        if self.mode != "sparse":
            return torch.tensor(0.0)
        return sum(torch.sigmoid(self.logits[c]).sum() for c in CONSUMERS)

    def selection(self) -> Dict[str, List[int]]:
        with torch.no_grad():
            return {c: [j for j in range(self.x_dim) if float(self.gate(c)[j]) > 0.5] for c in CONSUMERS}
