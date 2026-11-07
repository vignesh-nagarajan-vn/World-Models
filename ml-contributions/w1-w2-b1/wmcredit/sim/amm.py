"""Constant-product DEX pool (Uniswap v2 style) used for liquidator slippage,
arbitrage and the price-impact channel of cascades.

Price impact of a forced sale of v units of collateral with pool reserves
(X collateral, Y numeraire) and fee f:
    price before = Y / X,  price after = Y' / X' with X' = X + v, Y' = X Y / (X + (1 - f) v)
    log drop  phi(v) = log(X + v) + log(X + (1 - f) v) - 2 log X
so phi is nondecreasing, concave, phi(0) = 0 and L_phi = phi'(0) = (2 - f) / X.
This is the Lipschitz constant M1 takes as given (math item M3, part 2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ConstantProductPool:
    x: float            # collateral reserve
    y: float            # numeraire reserve
    fee: float = 0.003

    @property
    def price(self) -> float:
        return self.y / self.x

    def quote_sell(self, v: float) -> float:
        """Numeraire received for selling v collateral (no state change)."""
        if v <= 0:
            return 0.0
        vin = v * (1.0 - self.fee)
        return self.y * vin / (self.x + vin)

    def quote_buy(self, q: float) -> float:
        """Collateral received for paying q numeraire."""
        if q <= 0:
            return 0.0
        qin = q * (1.0 - self.fee)
        return self.x * qin / (self.y + qin)

    def sell(self, v: float) -> float:
        out = self.quote_sell(v)
        self.x += v
        self.y -= out
        return out

    def buy_with(self, q: float) -> float:
        out = self.quote_buy(q)
        self.y += q
        self.x -= out
        return out

    def log_impact_of_sale(self, v: float) -> float:
        """phi(v): log price drop caused by selling v (before any arbitrage)."""
        if v <= 0:
            return 0.0
        return math.log(self.x + v) + math.log(self.x + (1 - self.fee) * v) - 2 * math.log(self.x)

    @property
    def lipschitz_impact(self) -> float:
        """L_phi = phi'(0) = (2 - fee) / X."""
        return (2.0 - self.fee) / self.x

    def slippage_cost(self, v: float, mid: float) -> float:
        """Shortfall against the mid price from selling v: mid*v - proceeds."""
        return mid * v - self.quote_sell(v)

    def sale_to_reach_price(self, target: float) -> float:
        """Collateral to sell so that the marginal price falls to `target`
        (ignoring the fee in the target; 0 if target >= price)."""
        if target >= self.price:
            return 0.0
        # (X+v)(X+(1-f)v) = XY/target  -> solve the quadratic in v
        k = self.x * self.y / target
        a, b, c = (1 - self.fee), self.x * (2 - self.fee), self.x * self.x - k
        return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)

    def purchase_to_reach_price(self, target: float) -> float:
        """Numeraire to spend so that the price rises to `target` (0 if target <= price)."""
        if target <= self.price:
            return 0.0
        k = self.x * self.y * target
        a, b, c = (1 - self.fee), self.y * (2 - self.fee), self.y * self.y - k
        return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
