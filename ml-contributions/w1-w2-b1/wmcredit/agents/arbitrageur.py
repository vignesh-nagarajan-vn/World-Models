"""Arbitrageur linking the DEX price to the exchange (CEX) price (W2).

Observing the log gap g = log(p_dex / p_cex) and the gas price, the
arbitrageur closes a fraction a(gas) of the gap when the gap exceeds the
round-trip cost (DEX fee plus gas per unit notional). The closing trade on the
DEX is mirrored on the CEX, where it becomes the next step's permanent price
impact. Learned parameters: the base closing fraction, its gas sensitivity and
the activation threshold, fitted by least squares on the recorded
(gap, gas, trade) series.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def _trade_for_fraction(state, gap: float, frac: float) -> float:
    """ETH bought (+) or sold (-) on the DEX to close `frac` of the log gap."""
    dex = state.dex
    target = dex.price * math.exp(-frac * gap)
    if gap > 0:       # DEX price above CEX: sell ETH on the DEX
        v = dex.sale_to_reach_price(target)
        dex.sell(v)
        return -v
    q = dex.purchase_to_reach_price(target)
    return dex.buy_with(q)


class ArbitrageurPolicy(nn.Module):
    """closed fraction = sigmoid(b0 + b1 * gas) if |gap| > threshold else 0."""

    def __init__(self, x_dim: int = 6):
        super().__init__()
        self.b0 = nn.Parameter(torch.tensor(1.0))
        self.b1 = nn.Parameter(torch.tensor(0.0))
        self.log_threshold = nn.Parameter(torch.tensor(math.log(0.004)))
        self.wx = nn.Parameter(torch.zeros(x_dim))
        self.log_noise = nn.Parameter(torch.tensor(math.log(0.1)))

    def fraction(self, gas: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.b0 + self.b1 * gas + x @ self.wx)

    @torch.no_grad()
    def act(self, gap: float, state, gas_price_gwei: float, x: np.ndarray, rng: np.random.Generator) -> float:
        if abs(gap) <= float(torch.exp(self.log_threshold)):
            return 0.0
        xt = torch.tensor(x if x.size else np.zeros(self.wx.shape[0]), dtype=torch.float32)
        f = float(self.fraction(torch.tensor(math.log(gas_price_gwei)), xt))
        f = float(np.clip(f + rng.normal(0, float(torch.exp(self.log_noise))), 0.0, 1.0))
        return _trade_for_fraction(state, gap, f)

    @property
    def fitted(self):
        with torch.no_grad():
            return {"b0": float(self.b0), "b1": float(self.b1), "threshold": float(torch.exp(self.log_threshold)),
                    "noise": float(torch.exp(self.log_noise))}


@dataclass
class TrueArbitrageur:
    base: float = 0.8              # closing fraction at log gas = 4
    gas_sens: float = -0.25        # per unit log gas
    threshold: float = 0.004       # fee 0.3% + ~0.1%
    noise: float = 0.05

    def fraction(self, log_gas: float) -> float:
        return 1.0 / (1.0 + math.exp(-(math.log(self.base / (1 - self.base)) + self.gas_sens * (log_gas - 4.0))))

    def act(self, gap, state, gas_price_gwei, x, rng):
        if abs(gap) <= self.threshold:
            return 0.0
        f = float(np.clip(self.fraction(math.log(gas_price_gwei)) + rng.normal(0, self.noise), 0.0, 1.0))
        return _trade_for_fraction(state, gap, f)
