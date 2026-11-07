"""Profit-gated liquidator with fitted costs (W2).

A liquidator repays debt d of an eligible position, receives collateral
d (1 + bonus) / p_oracle, and sells it on the DEX. Its profit is
    proceeds_DEX(c) - d - g * gas_usd_per_unit - margin,
with the optimal size c* where the DEX marginal price equals the oracle price
divided by (1 + bonus), capped by the close factor (capacity limited by DEX
liquidity, Lehar and Parlour #10). The liquidation happens with probability
sigmoid(alpha * profit). The only fitted parameters are the costs: gas units
g, the minimum margin, the slope alpha, and (through the gate) exogenous
inputs. Fitting is logistic regression on eligible position-steps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from ..protocol import fast

ETH, USDC = 0, 1


def optimal_sale(dex, p_oracle: float, bonus: float, c_max: float) -> float:
    """Collateral c* maximising proceeds(c) - c p_oracle / (1 + bonus) on a
    constant-product pool, capped at c_max."""
    X, Y, f = dex.x, dex.y, dex.fee
    k = Y * X * (1 - f) * (1 + bonus) / p_oracle
    if k <= X * X:
        return 0.0
    c_star = (math.sqrt(k) - X) / (1 - f)
    return float(min(max(c_star, 0.0), c_max))


def profit_inputs_for(i: int, state, gas_usd_per_unit: float, bonus: float, close_factor: float) -> Tuple[float, float]:
    """(net bonus value after slippage in USD, debt to cover in USDC units)."""
    d_max = close_factor * state.debt[i, USDC]
    p_o = state.price[ETH]
    c_max = min(d_max * state.price[USDC] * (1 + bonus) / p_o, state.collateral[i, ETH])
    c = optimal_sale(state.dex, p_o, bonus, c_max)
    if c <= 0:
        return 0.0, 0.0
    d = c * p_o / ((1 + bonus) * state.price[USDC])
    proceeds = state.dex.quote_sell(c)
    return float(proceeds - d * state.price[USDC]), float(d)


class LiquidatorPolicy(nn.Module):
    """logit P(liquidate) = alpha * (net - g * gas_unit - margin) + w . x_gated"""

    def __init__(self, x_dim: int = 6, alpha: float = 0.05, gas_units: float = 3e5, margin: float = 10.0):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha)))
        self.log_gas_units = nn.Parameter(torch.tensor(math.log(gas_units)))
        self.margin = nn.Parameter(torch.tensor(float(margin)))
        self.wx = nn.Parameter(torch.zeros(x_dim))
        self.bonus = 0.05
        self.close_factor = 0.5

    def logit(self, net: torch.Tensor, gas_unit: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha)
        return alpha * (net - torch.exp(self.log_gas_units) * gas_unit - self.margin) + x @ self.wx

    def profit_inputs(self, i: int, state, gas_usd_per_unit: float) -> Tuple[float, float]:
        return profit_inputs_for(i, state, gas_usd_per_unit, float(state.params.bonus[ETH]), state.params.close_factor)

    @torch.no_grad()
    def decide(self, net: float, gas_unit: float, x: np.ndarray, rng: np.random.Generator) -> bool:
        xt = torch.tensor(x if x.size else np.zeros(self.wx.shape[0]), dtype=torch.float32)
        p = torch.sigmoid(self.logit(torch.tensor(net), torch.tensor(gas_unit), xt)).item()
        return rng.random() < p

    @property
    def fitted(self) -> dict:
        return {"alpha": float(torch.exp(self.log_alpha)), "gas_units": float(torch.exp(self.log_gas_units)),
                "margin": float(self.margin), "wx": self.wx.detach().numpy().round(4).tolist()}


@dataclass
class TrueLiquidator:
    alpha: float = 0.08
    gas_units: float = 450_000.0
    margin: float = 15.0
    gas_extra_w: float = 0.0        # extra dependence on log gas through x (0 = only via cost)

    def profit_inputs(self, i, state, gas_usd_per_unit):
        return profit_inputs_for(i, state, gas_usd_per_unit, float(state.params.bonus[ETH]), state.params.close_factor)

    def decide(self, net, gas_unit, x, rng):
        p = 1.0 / (1.0 + math.exp(-self.alpha * (net - self.gas_units * gas_unit - self.margin)))
        return rng.random() < p

    @property
    def fitted(self):
        return {"alpha": self.alpha, "gas_units": self.gas_units, "margin": self.margin}
