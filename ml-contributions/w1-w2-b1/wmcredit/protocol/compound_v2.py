"""Exact re-implementation of the Compound v2 rules (Ethereum mainnet).

Scope: the cToken accounting (accrueInterest, exchange rate, borrow balances),
the Comptroller's account liquidity (collateral factor, shortfall),
liquidation eligibility, the close factor, the liquidation incentive and the
seize computation, and the interest-rate models (WhitePaper, JumpRate v1 and
v2). Arithmetic is integer with Compound's truncating `Exp` semantics.

Covered contract logic:
  CToken.accrueInterest, exchangeRateStoredInternal, borrowBalanceStoredInternal,
      mintFresh, redeemFresh, borrowFresh, repayBorrowFresh, liquidateBorrowFresh,
      seizeInternal (with protocolSeizeShare), _addReserves / _reduceReserves
  Comptroller.enterMarkets, exitMarket, getHypotheticalAccountLiquidityInternal,
      borrowAllowed (borrow caps), redeemAllowed, liquidateBorrowAllowed,
      liquidateCalculateSeizeTokens
  WhitePaperInterestRateModel (2019 annual form and later per-block form), JumpRateModel,
      JumpRateModelV2 (BaseJumpRateModelV2); both Comptroller rounding generations

Not covered (documented limits): COMP distribution, the mint/seize/transfer
guardian pauses (they stop actions but do not change amounts; the borrow pause
is tracked because it enters isDeprecated), cToken transfers other than seize,
direct underlying donations to a cToken, and the DAI DSR-linked model's `poke`
(its per-block rate can be supplied directly, or read from the chain's
AccrueInterest events in replay).

Units: underlying amounts in the token's smallest unit, cTokens in their 8
decimal unit, mantissas at 1e18, oracle prices as PriceOracle.getUnderlyingPrice
returns them (USD scaled by 1e(36 - underlying decimals)). Time is the block
number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .fixedpoint import (
    EXP_SCALE, UINT256_MAX, exp_mul, exp_mul_round, exp_div, mul_scalar_truncate, mul_scalar_truncate_add,
    div_uint_by_exp, get_exp,
)

BORROW_RATE_MAX_MANTISSA = 5 * 10**12      # 0.0005e16 per block
RESERVE_FACTOR_MAX_MANTISSA = 10**18


class CompoundError(Exception):
    """Raised where the contract would revert or return a nonzero error code."""


# ----------------------------------------------------------------------------
# Interest rate models
# ----------------------------------------------------------------------------
def utilization_rate(cash: int, borrows: int, reserves: int) -> int:
    if borrows == 0:
        return 0
    return borrows * EXP_SCALE // (cash + borrows - reserves)


@dataclass
class WhitePaperModel:
    """borrowRate = ur * multiplierPerBlock + baseRatePerBlock."""
    base_rate_per_block: int
    multiplier_per_block: int

    @classmethod
    def from_yearly(cls, base_rate_per_year: int, multiplier_per_year: int, blocks_per_year: int) -> "WhitePaperModel":
        return cls(base_rate_per_year // blocks_per_year, multiplier_per_year // blocks_per_year)

    def borrow_rate(self, cash: int, borrows: int, reserves: int) -> int:
        ur = utilization_rate(cash, borrows, reserves)
        return ur * self.multiplier_per_block // EXP_SCALE + self.base_rate_per_block


@dataclass
class WhitePaperModel2019:
    """The original mainnet WhitePaperInterestRateModel (May 2019 until the
    per-block redeploys): annual parameters, utilization ignoring reserves,
    division by blocksPerYear last."""
    base_rate_per_year: int
    multiplier_per_year: int
    blocks_per_year: int = 2_102_400

    def borrow_rate(self, cash: int, borrows: int, reserves: int) -> int:
        ur = 0 if borrows == 0 else borrows * EXP_SCALE // (cash + borrows)
        annual = ur * self.multiplier_per_year // EXP_SCALE + self.base_rate_per_year
        return annual // self.blocks_per_year


@dataclass
class JumpRateModel:
    base_rate_per_block: int
    multiplier_per_block: int
    jump_multiplier_per_block: int
    kink: int

    @classmethod
    def v1(cls, base_rate_per_year: int, multiplier_per_year: int, jump_multiplier_per_year: int,
           kink: int, blocks_per_year: int) -> "JumpRateModel":
        return cls(base_rate_per_year // blocks_per_year, multiplier_per_year // blocks_per_year,
                   jump_multiplier_per_year // blocks_per_year, kink)

    @classmethod
    def v2(cls, base_rate_per_year: int, multiplier_per_year: int, jump_multiplier_per_year: int,
           kink: int, blocks_per_year: int) -> "JumpRateModel":
        """BaseJumpRateModelV2.updateJumpRateModelInternal: the multiplier is
        normalised by the kink."""
        return cls(base_rate_per_year // blocks_per_year,
                   multiplier_per_year * EXP_SCALE // (blocks_per_year * kink),
                   jump_multiplier_per_year // blocks_per_year, kink)

    def borrow_rate(self, cash: int, borrows: int, reserves: int) -> int:
        ur = utilization_rate(cash, borrows, reserves)
        if ur <= self.kink:
            return ur * self.multiplier_per_block // EXP_SCALE + self.base_rate_per_block
        normal = self.kink * self.multiplier_per_block // EXP_SCALE + self.base_rate_per_block
        excess = ur - self.kink
        return excess * self.jump_multiplier_per_block // EXP_SCALE + normal


@dataclass
class FixedRateModel:
    """A per-block borrow rate supplied directly (replay from AccrueInterest
    events, or the DAI DSR model after `poke`)."""
    rate_per_block: int

    def borrow_rate(self, cash: int, borrows: int, reserves: int) -> int:
        return self.rate_per_block


def supply_rate(model, cash: int, borrows: int, reserves: int, reserve_factor_mantissa: int) -> int:
    one_minus_rf = EXP_SCALE - reserve_factor_mantissa
    br = model.borrow_rate(cash, borrows, reserves)
    rate_to_pool = br * one_minus_rf // EXP_SCALE
    return utilization_rate(cash, borrows, reserves) * rate_to_pool // EXP_SCALE


# ----------------------------------------------------------------------------
# cToken
# ----------------------------------------------------------------------------
@dataclass
class BorrowSnapshot:
    principal: int = 0
    interest_index: int = 0


@dataclass
class CToken:
    symbol: str
    underlying_decimals: int
    model: object
    initial_exchange_rate: int                 # mantissa, e.g. 2e26 for 18-dec underlying
    reserve_factor: int = 0                    # mantissa
    protocol_seize_share: int = 28 * 10**15     # 2.8% (CToken >= 2.8); set 0 for earlier code
    accrual_block: int = 0
    borrow_index: int = EXP_SCALE
    total_borrows: int = 0
    total_reserves: int = 0
    total_supply: int = 0
    cash: int = 0
    account_tokens: Dict[str, int] = field(default_factory=dict)
    account_borrows: Dict[str, BorrowSnapshot] = field(default_factory=dict)
    borrow_cap: int = 0                         # 0 = none
    collateral_factor: int = 0                  # mantissa, Comptroller.markets[].collateralFactorMantissa
    listed: bool = True
    borrow_guardian_paused: bool = False

    # ---- views ------------------------------------------------------------
    def exchange_rate_stored(self) -> int:
        if self.total_supply == 0:
            return self.initial_exchange_rate
        return (self.cash + self.total_borrows - self.total_reserves) * EXP_SCALE // self.total_supply

    def borrow_balance_stored(self, user: str) -> int:
        s = self.account_borrows.get(user)
        if s is None or s.principal == 0:
            return 0
        return s.principal * self.borrow_index // s.interest_index

    def account_snapshot(self, user: str) -> Tuple[int, int, int]:
        return self.account_tokens.get(user, 0), self.borrow_balance_stored(user), self.exchange_rate_stored()

    # ---- accrueInterest ---------------------------------------------------
    def accrue_interest(self, block: int) -> dict:
        if block == self.accrual_block:
            return {}
        if block < self.accrual_block:
            raise CompoundError("block number before last accrual")
        cash_prior, borrows_prior, reserves_prior, index_prior = self.cash, self.total_borrows, self.total_reserves, self.borrow_index
        rate = self.model.borrow_rate(cash_prior, borrows_prior, reserves_prior)
        if rate > BORROW_RATE_MAX_MANTISSA:
            raise CompoundError("borrow rate is absurdly high")
        block_delta = block - self.accrual_block
        simple_interest_factor = rate * block_delta
        interest_accumulated = mul_scalar_truncate(simple_interest_factor, borrows_prior)
        self.total_borrows = interest_accumulated + borrows_prior
        self.total_reserves = mul_scalar_truncate_add(self.reserve_factor, interest_accumulated, reserves_prior)
        self.borrow_index = mul_scalar_truncate_add(simple_interest_factor, index_prior, index_prior)
        self.accrual_block = block
        return {"cash_prior": cash_prior, "interest_accumulated": interest_accumulated,
                "borrow_index": self.borrow_index, "total_borrows": self.total_borrows, "borrow_rate": rate}


# ----------------------------------------------------------------------------
# Comptroller + markets
# ----------------------------------------------------------------------------
@dataclass
class HypotheticalLiquidity:
    liquidity: int
    shortfall: int
    sum_collateral: int
    sum_borrow_plus_effects: int


class CompoundV2:
    def __init__(self, close_factor: int = 5 * 10**17, liquidation_incentive: int = 108 * 10**16,
                 exp_rounding: bool = False):
        """exp_rounding=True reproduces the CarefulMath-era Comptroller, whose
        mulExp rounds half-up (tokensToDenom and the seize ratio); False is the
        ExponentialNoError Comptroller, which truncates. The switch block comes
        from the chain, like protocolSeizeShare."""
        self.markets: Dict[str, CToken] = {}
        self.prices: Dict[str, int] = {}
        self.account_assets: Dict[str, List[str]] = {}
        self.close_factor = close_factor
        self.liquidation_incentive = liquidation_incentive
        self.exp_rounding = exp_rounding
        self.block = 0

    def _mul(self, a: int, b: int) -> int:
        return exp_mul_round(a, b) if self.exp_rounding else exp_mul(a, b)

    def set_borrow_paused(self, symbol: str, state: bool) -> None:
        self.markets[symbol].borrow_guardian_paused = state

    def is_deprecated(self, m: CToken) -> bool:
        return m.collateral_factor == 0 and m.borrow_guardian_paused and m.reserve_factor == EXP_SCALE

    # ---- reserves (_addReserves / _reduceReserves) -------------------------
    def add_reserves(self, symbol: str, amount: int) -> None:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        m.cash += amount
        m.total_reserves += amount

    def reduce_reserves(self, symbol: str, amount: int) -> None:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        if m.cash < amount:
            raise CompoundError("TOKEN_INSUFFICIENT_CASH")
        if amount > m.total_reserves:
            raise CompoundError("RESERVES_VALIDATION")
        m.total_reserves -= amount
        m.cash -= amount

    # ---- transaction semantics --------------------------------------------
    def snapshot(self) -> dict:
        import copy
        return copy.deepcopy(self.__dict__)

    def restore(self, snap: dict) -> None:
        self.__dict__.clear()
        self.__dict__.update(snap)

    # ---- configuration ----------------------------------------------------
    def list_market(self, token: CToken) -> CToken:
        token.accrual_block = self.block
        self.markets[token.symbol] = token
        return token

    def set_price(self, symbol: str, price_mantissa: int) -> None:
        self.prices[symbol] = price_mantissa

    def set_collateral_factor(self, symbol: str, cf_mantissa: int) -> None:
        if cf_mantissa > 9 * 10**17:
            raise CompoundError("INVALID_COLLATERAL_FACTOR")   # collateralFactorMaxMantissa = 0.9e18
        if cf_mantissa != 0 and self.prices.get(symbol, 0) == 0:
            raise CompoundError("PRICE_ERROR")
        self.markets[symbol].collateral_factor = cf_mantissa

    def set_close_factor(self, cf: int) -> None:
        self.close_factor = cf

    def set_liquidation_incentive(self, li: int) -> None:
        self.liquidation_incentive = li

    def set_reserve_factor(self, symbol: str, rf: int) -> None:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        if rf > RESERVE_FACTOR_MAX_MANTISSA:
            raise CompoundError("SET_RESERVE_FACTOR_BOUNDS_CHECK")
        m.reserve_factor = rf

    def set_interest_rate_model(self, symbol: str, model) -> None:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        m.model = model

    def set_borrow_cap(self, symbol: str, cap: int) -> None:
        self.markets[symbol].borrow_cap = cap

    # ---- membership -------------------------------------------------------
    def enter_market(self, user: str, symbol: str) -> None:
        if not self.markets[symbol].listed:
            raise CompoundError("MARKET_NOT_LISTED")
        assets = self.account_assets.setdefault(user, [])
        if symbol not in assets:
            assets.append(symbol)

    def exit_market(self, user: str, symbol: str) -> None:
        m = self.markets[symbol]
        tokens_held, borrow, _ = m.account_snapshot(user)
        if borrow != 0:
            raise CompoundError("NONZERO_BORROW_BALANCE")
        if symbol not in self.account_assets.get(user, []):
            return
        h = self.hypothetical_liquidity(user, symbol, tokens_held, 0)
        if h.shortfall > 0:
            raise CompoundError("INSUFFICIENT_LIQUIDITY")
        self.account_assets[user].remove(symbol)

    # ---- getHypotheticalAccountLiquidityInternal -------------------------
    def hypothetical_liquidity(self, user: str, modify: Optional[str], redeem_tokens: int, borrow_amount: int) -> HypotheticalLiquidity:
        sum_collateral = 0
        sum_borrow = 0
        for symbol in self.account_assets.get(user, []):
            m = self.markets[symbol]
            tokens, borrow, xr = m.account_snapshot(user)
            price = self.prices.get(symbol, 0)
            if price == 0:
                raise CompoundError("PRICE_ERROR")
            tokens_to_denom = self._mul(self._mul(m.collateral_factor, xr), price)
            sum_collateral = mul_scalar_truncate_add(tokens_to_denom, tokens, sum_collateral)
            sum_borrow = mul_scalar_truncate_add(price, borrow, sum_borrow)
            if symbol == modify:
                sum_borrow = mul_scalar_truncate_add(tokens_to_denom, redeem_tokens, sum_borrow)
                sum_borrow = mul_scalar_truncate_add(price, borrow_amount, sum_borrow)
        if sum_collateral > sum_borrow:
            return HypotheticalLiquidity(sum_collateral - sum_borrow, 0, sum_collateral, sum_borrow)
        return HypotheticalLiquidity(0, sum_borrow - sum_collateral, sum_collateral, sum_borrow)

    def account_liquidity(self, user: str) -> HypotheticalLiquidity:
        return self.hypothetical_liquidity(user, None, 0, 0)

    # ---- cToken actions ---------------------------------------------------
    def mint(self, user: str, symbol: str, amount: int) -> int:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        if not m.listed:
            raise CompoundError("MARKET_NOT_LISTED")
        xr = m.exchange_rate_stored()
        mint_tokens = div_uint_by_exp(amount, xr)
        m.cash += amount
        m.total_supply += mint_tokens
        m.account_tokens[user] = m.account_tokens.get(user, 0) + mint_tokens
        return mint_tokens

    def redeem(self, user: str, symbol: str, redeem_tokens: int = 0, redeem_amount: int = 0) -> Tuple[int, int]:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        if redeem_tokens != 0 and redeem_amount != 0:
            raise CompoundError("one of redeemTokensIn or redeemAmountIn must be zero")
        xr = m.exchange_rate_stored()
        if redeem_tokens > 0:
            tokens, amount = redeem_tokens, mul_scalar_truncate(xr, redeem_tokens)
        else:
            tokens, amount = div_uint_by_exp(redeem_amount, xr), redeem_amount
        if symbol in self.account_assets.get(user, []):
            if self.hypothetical_liquidity(user, symbol, tokens, 0).shortfall > 0:
                raise CompoundError("INSUFFICIENT_LIQUIDITY")
        if m.cash < amount:
            raise CompoundError("TOKEN_INSUFFICIENT_CASH")
        if m.account_tokens.get(user, 0) < tokens:
            raise CompoundError("REDEEM_NEW_ACCOUNT_BALANCE_CALCULATION_FAILED")
        m.total_supply -= tokens
        m.account_tokens[user] -= tokens
        m.cash -= amount
        return tokens, amount

    def borrow(self, user: str, symbol: str, amount: int) -> None:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        if not m.listed:
            raise CompoundError("MARKET_NOT_LISTED")
        if symbol not in self.account_assets.get(user, []):
            self.enter_market(user, symbol)                     # borrowAllowed auto-enters
        if self.prices.get(symbol, 0) == 0:
            raise CompoundError("PRICE_ERROR")
        if m.borrow_cap != 0 and m.total_borrows + amount >= m.borrow_cap:
            raise CompoundError("market borrow cap reached")
        if self.hypothetical_liquidity(user, symbol, 0, amount).shortfall > 0:
            raise CompoundError("INSUFFICIENT_LIQUIDITY")
        if m.cash < amount:
            raise CompoundError("BORROW_CASH_NOT_AVAILABLE")
        prior = m.borrow_balance_stored(user)
        m.account_borrows[user] = BorrowSnapshot(prior + amount, m.borrow_index)
        m.total_borrows += amount
        m.cash -= amount

    def _repay_fresh(self, payer: str, borrower: str, symbol: str, amount: Optional[int]) -> int:
        m = self.markets[symbol]
        prior = m.borrow_balance_stored(borrower)
        actual = prior if amount is None or amount == UINT256_MAX else amount
        if actual > prior:
            raise CompoundError("REPAY_BORROW_NEW_ACCOUNT_BORROW_BALANCE_CALCULATION_FAILED")
        if actual > m.total_borrows:
            raise CompoundError("REPAY_BORROW_NEW_TOTAL_BALANCE_CALCULATION_FAILED")
        m.account_borrows[borrower] = BorrowSnapshot(prior - actual, m.borrow_index)
        m.total_borrows -= actual
        m.cash += actual
        return actual

    def repay(self, user: str, symbol: str, amount: Optional[int] = None, borrower: Optional[str] = None) -> int:
        m = self.markets[symbol]
        m.accrue_interest(self.block)
        return self._repay_fresh(user, borrower or user, symbol, amount)

    # ---- liquidation ------------------------------------------------------
    def seize_tokens_for(self, borrowed: str, collateral: str, repay_amount: int) -> int:
        """Comptroller.liquidateCalculateSeizeTokens, with truncating Exp math."""
        pb, pc = self.prices.get(borrowed, 0), self.prices.get(collateral, 0)
        if pb == 0 or pc == 0:
            raise CompoundError("PRICE_ERROR")
        xr = self.markets[collateral].exchange_rate_stored()
        numerator = self._mul(self.liquidation_incentive, pb)
        denominator = self._mul(pc, xr)
        ratio = exp_div(numerator, denominator)
        return mul_scalar_truncate(ratio, repay_amount)

    def preview_liquidation(self, borrower: str, borrowed: str, collateral: str, repay_amount: int) -> Tuple[Optional[str], int, int, int]:
        """(error, actualRepay, seizeTokens, shortfall) at the current block,
        after accruing interest on both markets."""
        mb, mc = self.markets[borrowed], self.markets[collateral]
        mb.accrue_interest(self.block)
        mc.accrue_interest(self.block)
        if not mb.listed or not mc.listed:
            return "MARKET_NOT_LISTED", 0, 0, 0
        borrow_balance = mb.borrow_balance_stored(borrower)
        liq = self.account_liquidity(borrower)
        if self.is_deprecated(mb):
            # deprecated markets: any repay up to the balance, no shortfall needed
            if repay_amount > borrow_balance:
                return "Can not repay more than the total borrow", 0, 0, liq.shortfall
        else:
            if liq.shortfall == 0:
                return "INSUFFICIENT_SHORTFALL", 0, 0, 0
            max_close = mul_scalar_truncate(self.close_factor, borrow_balance)
            if repay_amount > max_close:
                return "TOO_MUCH_REPAY", 0, 0, liq.shortfall
        if repay_amount == 0 or repay_amount == UINT256_MAX:
            return "INVALID_CLOSE_AMOUNT_REQUESTED", 0, 0, liq.shortfall
        seize = self.seize_tokens_for(borrowed, collateral, repay_amount)
        if mc.account_tokens.get(borrower, 0) < seize:
            return "LIQUIDATE_SEIZE_TOO_MUCH", repay_amount, seize, liq.shortfall
        return None, repay_amount, seize, liq.shortfall

    def liquidate(self, liquidator: str, borrower: str, borrowed: str, collateral: str, repay_amount: int) -> Tuple[int, int]:
        if liquidator == borrower:
            raise CompoundError("LIQUIDATE_LIQUIDATOR_IS_BORROWER")
        err, actual, seize, _ = self.preview_liquidation(borrower, borrowed, collateral, repay_amount)
        if err:
            raise CompoundError(err)
        actual = self._repay_fresh(liquidator, borrower, borrowed, repay_amount)
        seize = self.seize_tokens_for(borrowed, collateral, actual)
        mc = self.markets[collateral]
        if mc.account_tokens.get(borrower, 0) < seize:
            raise CompoundError("LIQUIDATE_SEIZE_TOO_MUCH")
        protocol_seize = exp_mul(seize, mc.protocol_seize_share)
        liquidator_seize = seize - protocol_seize
        xr = mc.exchange_rate_stored()
        protocol_amount = mul_scalar_truncate(xr, protocol_seize)
        mc.total_reserves += protocol_amount
        mc.total_supply -= protocol_seize
        mc.account_tokens[borrower] -= seize
        mc.account_tokens[liquidator] = mc.account_tokens.get(liquidator, 0) + liquidator_seize
        return actual, seize

    # ---- the protocol quantities z -----------------------------------------
    def agent_observables(self, user: str) -> dict:
        liq = self.account_liquidity(user)
        # Health factor analogue: collateral-factor-weighted collateral over debt.
        hf = float("inf") if liq.sum_borrow_plus_effects == 0 else liq.sum_collateral / liq.sum_borrow_plus_effects
        rates = {}
        for s, m in self.markets.items():
            rates[s] = {"borrow_rate_per_block": m.model.borrow_rate(m.cash, m.total_borrows, m.total_reserves) / EXP_SCALE,
                        "supply_rate_per_block": supply_rate(m.model, m.cash, m.total_borrows, m.total_reserves, m.reserve_factor) / EXP_SCALE,
                        "utilization": utilization_rate(m.cash, m.total_borrows, m.total_reserves) / EXP_SCALE}
        return {"health_factor": hf, "liquidity": liq.liquidity, "shortfall": liq.shortfall,
                "liquidation_bonus": self.liquidation_incentive / EXP_SCALE - 1,
                "close_factor": self.close_factor / EXP_SCALE, "rates": rates}
