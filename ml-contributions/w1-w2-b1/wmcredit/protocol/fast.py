"""Float, vectorised protocol rules for simulation at scale.

The exact engines in `aave_v2.py` and `compound_v2.py` are the ground truth.
This module evaluates the same rules on arrays of positions with floats, for
the learned layers, the baselines and rollouts, and `tests/test_fast.py`
checks it against the exact engines to a relative tolerance of 1e-9 on the
quantities that decide eligibility and amounts.

Common representation (one lending market with A assets):
  collateral[n, A]   units of each asset held as collateral by position n
  debt[n, A]         units of each asset owed by position n
  price[A]           base-currency price per unit
  ltv[A], lt[A]      loan-to-value and liquidation threshold (fractions)
  bonus[A]           liquidation bonus as a fraction (0.05 for 5%)
For Compound v2 set ltv = lt = collateral factor and bonus = incentive - 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MarketParams:
    names: list
    ltv: np.ndarray
    lt: np.ndarray
    bonus: np.ndarray
    close_factor: float = 0.5
    # interest curves (Aave-style, fractions per year)
    optimal_u: np.ndarray = field(default_factory=lambda: np.array([0.8]))
    base_rate: np.ndarray = field(default_factory=lambda: np.array([0.0]))
    slope1: np.ndarray = field(default_factory=lambda: np.array([0.04]))
    slope2: np.ndarray = field(default_factory=lambda: np.array([0.75]))
    reserve_factor: np.ndarray = field(default_factory=lambda: np.array([0.1]))

    def copy(self) -> "MarketParams":
        return MarketParams(list(self.names), self.ltv.copy(), self.lt.copy(), self.bonus.copy(), self.close_factor,
                            self.optimal_u.copy(), self.base_rate.copy(), self.slope1.copy(), self.slope2.copy(),
                            self.reserve_factor.copy())


def collateral_value(collateral: np.ndarray, price: np.ndarray) -> np.ndarray:
    return collateral @ price


def debt_value(debt: np.ndarray, price: np.ndarray) -> np.ndarray:
    return debt @ price


def health_factor(collateral: np.ndarray, debt: np.ndarray, price: np.ndarray, lt: np.ndarray) -> np.ndarray:
    """Aave v2 GenericLogic: sum_a C_a p_a LT_a / sum_a B_a p_a; inf with no debt."""
    num = (collateral * price * lt).sum(1)
    den = debt_value(debt, price)
    with np.errstate(divide="ignore", invalid="ignore"):
        hf = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.inf)
    return hf


def avg_liquidation_threshold(collateral: np.ndarray, price: np.ndarray, lt: np.ndarray) -> np.ndarray:
    cv = collateral * price
    tot = cv.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, (cv * lt).sum(1) / np.where(tot > 0, tot, 1.0), 0.0)


def log_health_factor(collateral, debt, price, lt) -> np.ndarray:
    hf = health_factor(collateral, debt, price, lt)
    with np.errstate(divide="ignore"):
        return np.log(hf)


def liquidation_drop(collateral, debt, price, lt, asset: int = 0) -> np.ndarray:
    """Log price drop of `asset` at which HF reaches 1, holding other prices
    fixed; equals log HF when `asset` is the only collateral and debt is in
    other assets (M1 Proposition 7). Returns +inf for positions without debt
    and -inf for positions already liquidatable."""
    cv = collateral * price * lt
    dv = debt * price
    a_num, a_den = cv[:, asset], dv[:, asset]
    rest_num = cv.sum(1) - a_num
    rest_den = dv.sum(1) - a_den
    # solve rest_num + a_num e^{-x} = rest_den + a_den e^{-x}
    with np.errstate(divide="ignore", invalid="ignore"):
        coef = a_num - a_den
        rhs = rest_den - rest_num
        x = np.where(coef > 0, -np.log(np.maximum(rhs / np.where(coef > 0, coef, 1.0), 1e-300)), np.nan)
    x = np.where(dv.sum(1) <= 0, np.inf, x)
    x = np.where((coef > 0) & (rhs <= 0), np.inf, x)       # never liquidatable through this asset
    x = np.where((coef <= 0) & (dv.sum(1) > 0), np.where(cv.sum(1) < dv.sum(1), -np.inf, np.inf), x)
    return x


def max_liquidatable_debt(debt: np.ndarray, price: np.ndarray, close_factor: float, asset: int) -> np.ndarray:
    return close_factor * debt[:, asset]


def collateral_seized(debt_to_cover: np.ndarray, price_debt: float, price_coll: float, bonus: float) -> np.ndarray:
    """Aave v2: debtPrice * debtToCover * (1 + bonus) / collateralPrice."""
    return debt_to_cover * price_debt * (1.0 + bonus) / price_coll


def apply_liquidation(collateral: np.ndarray, debt: np.ndarray, price: np.ndarray, bonus: np.ndarray,
                      idx: np.ndarray, debt_asset: int, coll_asset: int, debt_to_cover: np.ndarray):
    """Aave v2 liquidationCall for several positions at once (float). Caps the
    collateral at the user's balance and reduces the debt covered as the
    contract does. Returns (debt_repaid, collateral_taken)."""
    seized = collateral_seized(debt_to_cover, price[debt_asset], price[coll_asset], bonus[coll_asset])
    have = collateral[idx, coll_asset]
    over = seized > have
    seized = np.where(over, have, seized)
    repaid = np.where(over, have * price[coll_asset] / (price[debt_asset] * (1.0 + bonus[coll_asset])), debt_to_cover)
    collateral[idx, coll_asset] -= seized
    debt[idx, debt_asset] -= repaid
    return repaid, seized


def utilization(total_debt: np.ndarray, available_liquidity: np.ndarray) -> np.ndarray:
    tot = total_debt + available_liquidity
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, total_debt / np.where(tot > 0, tot, 1.0), 0.0)


def aave_rates(u: np.ndarray, p: MarketParams):
    """DefaultReserveInterestRateStrategy, variable and liquidity rates, as fractions per year."""
    above = u > p.optimal_u
    excess = np.where(above, (u - p.optimal_u) / np.maximum(1.0 - p.optimal_u, 1e-12), 0.0)
    below = np.where(~above, u / np.maximum(p.optimal_u, 1e-12), 0.0)
    variable = np.where(above, p.base_rate + p.slope1 + p.slope2 * excess, p.base_rate + p.slope1 * below)
    liquidity = variable * u * (1.0 - p.reserve_factor)
    return variable, liquidity


def compound_rates(u: np.ndarray, base: float, multiplier: float, jump: float, kink: float, reserve_factor: float):
    """JumpRateModelV2 per-block (or per-year, if inputs are) rates."""
    normal = np.minimum(u, kink) * multiplier + base
    borrow = np.where(u > kink, normal + (u - kink) * jump, normal)
    supply = u * borrow * (1.0 - reserve_factor)
    return borrow, supply
