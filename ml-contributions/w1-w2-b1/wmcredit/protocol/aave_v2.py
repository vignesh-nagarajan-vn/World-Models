"""Exact re-implementation of the Aave v2 lending pool rules (Ethereum mainnet).

Scope: everything that determines a user's health factor, the interest-rate
curves, liquidation eligibility, the close factor, the liquidation bonus and
the amounts moved by `liquidationCall`. All arithmetic is integer and follows
the contract order of operations, so the numbers match the chain to the wei
given the same inputs (balances, oracle prices, timestamps, parameters).

Covered contract logic (protocol-v2, as deployed on mainnet):
  LendingPool.deposit / withdraw / borrow / repay / setUserUseReserveAsCollateral
  LendingPool.liquidationCall  (LendingPoolCollateralManager)
  ReserveLogic.updateState (_updateIndexes, _mintToTreasury), updateInterestRates,
      cumulateToLiquidityIndex (flash-loan premium)
  DefaultReserveInterestRateStrategy.calculateInterestRates
  GenericLogic.calculateUserAccountData, balanceDecreaseAllowed,
      calculateHealthFactorFromBalances, calculateAvailableBorrowsETH
  ValidationLogic.validateBorrow / validateWithdraw / validateLiquidationCall
  AToken, VariableDebtToken, StableDebtToken balance and supply accounting

Not covered (documented limits): rebalanceStableBorrowRate, swapBorrowRateMode,
aToken transfers other than on liquidation, pausing/freezing, and the
delegated-credit paths. None of these change liquidation eligibility or
amounts given the balances they leave behind; the replay harness takes them
as balance events if they appear in the history.

Units: token amounts are in the token's smallest unit; oracle prices are the
AaveOracle quote, wei of the base currency (ETH on mainnet) per 10**decimals
of the asset; rates and indices are ray (1e27); ltv, liquidation threshold,
bonus and reserve factor are basis points as stored in the reserve
configuration (bonus is stored as, for example, 10500 for a 5% bonus).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .fixedpoint import (
    RAY, WAD, UINT256_MAX, PERCENTAGE_FACTOR,
    ray_mul, ray_div, wad_div, wad_to_ray, percent_mul, percent_div,
    linear_interest, compounded_interest,
)

HEALTH_FACTOR_LIQUIDATION_THRESHOLD = WAD           # 1e18
LIQUIDATION_CLOSE_FACTOR_PERCENT = 5000             # 50%
MAX_STABLE_LOAN_PERCENT = 2500                      # 25% of available liquidity
RATE_MODE_STABLE, RATE_MODE_VARIABLE = 1, 2


class AaveError(Exception):
    """Raised where the contract would revert, with the contract's error code."""


@dataclass
class RateStrategy:
    """DefaultReserveInterestRateStrategy parameters, all in ray."""
    optimal_utilization: int
    base_variable_rate: int
    variable_slope1: int
    variable_slope2: int
    stable_slope1: int
    stable_slope2: int
    market_borrow_rate: int = 0   # LendingRateOracle.getMarketBorrowRate(asset)

    @property
    def excess_utilization(self) -> int:
        return RAY - self.optimal_utilization

    def rates(self, available_liquidity: int, total_stable: int, total_variable: int,
              avg_stable_rate: int, reserve_factor_bps: int) -> Tuple[int, int, int]:
        """calculateInterestRates: returns (liquidity, stable, variable) in ray."""
        total_debt = total_stable + total_variable
        if total_debt == 0:
            utilization = 0
        else:
            utilization = ray_div(total_debt, available_liquidity + total_debt)
        stable = self.market_borrow_rate
        if utilization > self.optimal_utilization:
            excess_ratio = ray_div(utilization - self.optimal_utilization, self.excess_utilization)
            stable = stable + self.stable_slope1 + ray_mul(self.stable_slope2, excess_ratio)
            variable = self.base_variable_rate + self.variable_slope1 + ray_mul(self.variable_slope2, excess_ratio)
        else:
            stable = stable + ray_mul(self.stable_slope1, ray_div(utilization, self.optimal_utilization))
            variable = self.base_variable_rate + ray_div(ray_mul(utilization, self.variable_slope1), self.optimal_utilization)
        overall = _overall_borrow_rate(total_stable, total_variable, variable, avg_stable_rate)
        liquidity = percent_mul(ray_mul(overall, utilization), PERCENTAGE_FACTOR - reserve_factor_bps)
        return liquidity, stable, variable


def _overall_borrow_rate(total_stable: int, total_variable: int, variable_rate: int, avg_stable_rate: int) -> int:
    total_debt = total_stable + total_variable
    if total_debt == 0:
        return 0
    weighted_variable = ray_mul(wad_to_ray(total_variable), variable_rate)
    weighted_stable = ray_mul(wad_to_ray(total_stable), avg_stable_rate)
    return ray_div(weighted_variable + weighted_stable, wad_to_ray(total_debt))


@dataclass
class ReserveConfig:
    decimals: int
    ltv_bps: int
    liquidation_threshold_bps: int
    liquidation_bonus_bps: int          # e.g. 10500
    reserve_factor_bps: int
    borrowing_enabled: bool = True
    stable_borrowing_enabled: bool = False
    active: bool = True
    frozen: bool = False


@dataclass
class StableDebt:
    """Per-user stable debt as StableDebtToken stores it."""
    principal: int = 0
    rate: int = 0        # ray
    timestamp: int = 0


@dataclass
class Reserve:
    asset: str
    config: ReserveConfig
    strategy: RateStrategy
    liquidity_index: int = RAY
    variable_borrow_index: int = RAY
    current_liquidity_rate: int = 0
    current_variable_borrow_rate: int = 0
    current_stable_borrow_rate: int = 0
    last_update_timestamp: int = 0
    underlying_balance: int = 0                       # IERC20(asset).balanceOf(aToken)
    scaled_atoken: Dict[str, int] = field(default_factory=dict)   # includes "treasury"
    scaled_variable_debt: Dict[str, int] = field(default_factory=dict)
    stable_debt: Dict[str, StableDebt] = field(default_factory=dict)
    stable_principal_supply: int = 0
    stable_avg_rate: int = 0
    stable_total_supply_timestamp: int = 0

    # ---- views that mirror the token contracts ---------------------------
    def normalized_income(self, now: int) -> int:
        if self.last_update_timestamp == now:
            return self.liquidity_index
        return ray_mul(linear_interest(self.current_liquidity_rate, self.last_update_timestamp, now), self.liquidity_index)

    def normalized_debt(self, now: int) -> int:
        if self.last_update_timestamp == now:
            return self.variable_borrow_index
        return ray_mul(compounded_interest(self.current_variable_borrow_rate, self.last_update_timestamp, now), self.variable_borrow_index)

    def atoken_balance(self, user: str, now: int) -> int:
        s = self.scaled_atoken.get(user, 0)
        return ray_mul(s, self.normalized_income(now)) if s else 0

    def variable_debt_balance(self, user: str, now: int) -> int:
        s = self.scaled_variable_debt.get(user, 0)
        return ray_mul(s, self.normalized_debt(now)) if s else 0

    def stable_debt_balance(self, user: str, now: int) -> int:
        d = self.stable_debt.get(user)
        if d is None or d.principal == 0:
            return 0
        if d.rate == 0:
            return d.principal
        return ray_mul(d.principal, compounded_interest(d.rate, d.timestamp, now))

    def scaled_variable_total(self) -> int:
        return sum(self.scaled_variable_debt.values())

    def scaled_atoken_total(self) -> int:
        return sum(self.scaled_atoken.values())

    def stable_total_supply(self, now: int) -> int:
        if self.stable_principal_supply == 0:
            return 0
        return ray_mul(self.stable_principal_supply,
                       compounded_interest(self.stable_avg_rate, self.stable_total_supply_timestamp, now))

    # ---- ReserveLogic -----------------------------------------------------
    def update_state(self, now: int) -> None:
        scaled_var = self.scaled_variable_total()
        prev_var_index = self.variable_borrow_index
        prev_liq_index = self.liquidity_index
        last = self.last_update_timestamp
        new_liq, new_var = prev_liq_index, prev_var_index
        if self.current_liquidity_rate > 0:
            new_liq = ray_mul(linear_interest(self.current_liquidity_rate, last, now), prev_liq_index)
            if new_liq > 2**128 - 1:
                raise AaveError("RL_LIQUIDITY_INDEX_OVERFLOW")
            self.liquidity_index = new_liq
            if scaled_var != 0:
                new_var = ray_mul(compounded_interest(self.current_variable_borrow_rate, last, now), prev_var_index)
                if new_var > 2**128 - 1:
                    raise AaveError("RL_VARIABLE_BORROW_INDEX_OVERFLOW")
                self.variable_borrow_index = new_var
        self.last_update_timestamp = now
        self._mint_to_treasury(scaled_var, prev_var_index, new_liq, new_var, last, now)

    def _mint_to_treasury(self, scaled_var: int, prev_var_index: int, new_liq_index: int,
                          new_var_index: int, last: int, now: int) -> None:
        rf = self.config.reserve_factor_bps
        if rf == 0:
            return
        principal_stable = self.stable_principal_supply
        current_stable = self.stable_total_supply(now)
        prev_variable = ray_mul(scaled_var, prev_var_index)
        curr_variable = ray_mul(scaled_var, new_var_index)
        cum_stable = compounded_interest(self.stable_avg_rate, self.stable_total_supply_timestamp, last)
        prev_stable = ray_mul(principal_stable, cum_stable)
        accrued = curr_variable + current_stable - prev_variable - prev_stable
        if accrued < 0:
            raise AaveError("SafeMath: subtraction overflow in _mintToTreasury")
        to_mint = percent_mul(accrued, rf)
        if to_mint != 0:
            scaled = ray_div(to_mint, new_liq_index)
            self.scaled_atoken["treasury"] = self.scaled_atoken.get("treasury", 0) + scaled

    def update_interest_rates(self, now: int, liquidity_added: int, liquidity_taken: int) -> None:
        total_stable = self.stable_total_supply(now)
        total_variable = ray_mul(self.scaled_variable_total(), self.variable_borrow_index)
        available = self.underlying_balance + liquidity_added - liquidity_taken
        if available < 0:
            raise AaveError("SafeMath: subtraction overflow in available liquidity")
        liq, stab, var = self.strategy.rates(available, total_stable, total_variable,
                                             self.stable_avg_rate, self.config.reserve_factor_bps)
        for r in (liq, stab, var):
            if r > 2**128 - 1:
                raise AaveError("RL_*_RATE_OVERFLOW")
        self.current_liquidity_rate, self.current_stable_borrow_rate, self.current_variable_borrow_rate = liq, stab, var

    def cumulate_to_liquidity_index(self, total_liquidity: int, amount: int) -> None:
        """Flash-loan premium accrual: index *= 1 + amount / totalLiquidity."""
        result = ray_mul(ray_div(wad_to_ray(amount), wad_to_ray(total_liquidity)) + RAY, self.liquidity_index)
        if result > 2**128 - 1:
            raise AaveError("RL_LIQUIDITY_INDEX_OVERFLOW")
        self.liquidity_index = result

    # ---- token accounting -------------------------------------------------
    def atoken_mint(self, user: str, amount: int, index: int) -> bool:
        scaled = ray_div(amount, index)
        if scaled == 0:
            raise AaveError("CT_INVALID_MINT_AMOUNT")
        prev = self.scaled_atoken.get(user, 0)
        self.scaled_atoken[user] = prev + scaled
        return prev == 0

    def atoken_burn(self, user: str, amount: int, index: int) -> None:
        scaled = ray_div(amount, index)
        if scaled == 0:
            raise AaveError("CT_INVALID_BURN_AMOUNT")
        bal = self.scaled_atoken.get(user, 0)
        if scaled > bal:
            raise AaveError("ERC20: burn amount exceeds balance")
        self.scaled_atoken[user] = bal - scaled

    def atoken_transfer(self, src: str, dst: str, amount: int, index: int) -> None:
        scaled = ray_div(amount, index)
        bal = self.scaled_atoken.get(src, 0)
        if scaled > bal:
            raise AaveError("ERC20: transfer amount exceeds balance")
        self.scaled_atoken[src] = bal - scaled
        self.scaled_atoken[dst] = self.scaled_atoken.get(dst, 0) + scaled

    def variable_mint(self, user: str, amount: int, index: int) -> bool:
        scaled = ray_div(amount, index)
        if scaled == 0:
            raise AaveError("CT_INVALID_MINT_AMOUNT")
        prev = self.scaled_variable_debt.get(user, 0)
        self.scaled_variable_debt[user] = prev + scaled
        return prev == 0

    def variable_burn(self, user: str, amount: int, index: int) -> None:
        scaled = ray_div(amount, index)
        if scaled == 0:
            raise AaveError("CT_INVALID_BURN_AMOUNT")
        bal = self.scaled_variable_debt.get(user, 0)
        if scaled > bal:
            raise AaveError("ERC20: burn amount exceeds balance")
        self.scaled_variable_debt[user] = bal - scaled

    def _stable_balance_increase(self, user: str, now: int) -> Tuple[int, int, int]:
        d = self.stable_debt.get(user)
        prev_principal = d.principal if d else 0
        if prev_principal == 0:
            return 0, 0, 0
        current = self.stable_debt_balance(user, now)
        return prev_principal, current, current - prev_principal

    def stable_mint(self, user: str, amount: int, rate: int, now: int) -> bool:
        _, current_balance, balance_increase = self._stable_balance_increase(user, now)
        previous_supply = self.stable_total_supply(now)
        current_avg = self.stable_avg_rate
        next_supply = previous_supply + amount
        amount_ray = wad_to_ray(amount)
        d = self.stable_debt.setdefault(user, StableDebt())
        new_rate = ray_div(ray_mul(d.rate, wad_to_ray(current_balance)) + ray_mul(amount_ray, rate),
                           wad_to_ray(current_balance + amount))
        if new_rate > 2**128 - 1:
            raise AaveError("SDT_STABLE_DEBT_OVERFLOW")
        d.rate = new_rate
        d.timestamp = now
        self.stable_total_supply_timestamp = now
        self.stable_avg_rate = ray_div(ray_mul(current_avg, wad_to_ray(previous_supply)) + ray_mul(rate, amount_ray),
                                       wad_to_ray(next_supply))
        # StableDebtToken: `_totalSupply = previousSupply + amount` (previousSupply
        # already compounded to now), while the user's principal grows by the
        # amount plus the interest accrued since the user's last update.
        self.stable_principal_supply = next_supply
        d.principal += amount + balance_increase
        return current_balance == 0

    def stable_burn(self, user: str, amount: int, now: int) -> None:
        _, current_balance, balance_increase = self._stable_balance_increase(user, now)
        previous_supply = self.stable_total_supply(now)
        d = self.stable_debt.setdefault(user, StableDebt())
        if previous_supply <= amount:
            self.stable_avg_rate = 0
            next_supply = 0
        else:
            next_supply = previous_supply - amount
            first = ray_mul(self.stable_avg_rate, wad_to_ray(previous_supply))
            second = ray_mul(d.rate, wad_to_ray(amount))
            if second >= first:
                self.stable_avg_rate = 0
                next_supply = 0
            else:
                self.stable_avg_rate = ray_div(first - second, wad_to_ray(next_supply))
        if amount == current_balance:
            d.rate = 0
            d.timestamp = 0
        else:
            d.timestamp = now
        self.stable_total_supply_timestamp = now
        # `_totalSupply` becomes nextSupply (0 when everything is burnt or on the
        # rounding guard); the user's principal moves by the net of accrued
        # interest and the amount repaid, as in the contract.
        self.stable_principal_supply = next_supply
        if balance_increase > amount:
            d.principal += balance_increase - amount
        else:
            delta = amount - balance_increase
            if delta > d.principal:
                raise AaveError("ERC20: burn amount exceeds balance")
            d.principal -= delta
        if d.principal == 0:
            self.stable_debt.pop(user, None)


@dataclass
class UserAccountData:
    total_collateral_eth: int
    total_debt_eth: int
    avg_ltv_bps: int
    avg_liquidation_threshold_bps: int
    health_factor: int          # wad; UINT256_MAX when there is no debt

    @property
    def available_borrows_eth(self) -> int:
        avail = percent_mul(self.total_collateral_eth, self.avg_ltv_bps)
        return 0 if avail < self.total_debt_eth else avail - self.total_debt_eth


@dataclass
class LiquidationResult:
    debt_to_liquidate: int
    collateral_to_liquidate: int
    health_factor_before: int
    receive_atoken: bool


class AaveV2Pool:
    """The lending pool state machine. Time is set by the caller (`now`)."""

    def __init__(self):
        self.reserves: Dict[str, Reserve] = {}
        self.reserve_order: list = []            # reserve ids in listing order
        self.prices: Dict[str, int] = {}         # oracle, wei of ETH per 10**decimals
        self.using_as_collateral: Dict[str, Dict[str, bool]] = {}
        self.borrowing: Dict[str, Dict[str, bool]] = {}
        self.now: int = 0

    # ---- transaction semantics --------------------------------------------
    def snapshot(self) -> dict:
        """Deep copy of the state, so a failed action can be reverted the way
        a reverted transaction leaves no trace on chain."""
        import copy
        return copy.deepcopy(self.__dict__)

    def restore(self, snap: dict) -> None:
        self.__dict__.clear()
        self.__dict__.update(snap)

    # ---- configuration ----------------------------------------------------
    def init_reserve(self, asset: str, config: ReserveConfig, strategy: RateStrategy, now: Optional[int] = None) -> Reserve:
        r = Reserve(asset=asset, config=config, strategy=strategy,
                    last_update_timestamp=self.now if now is None else now)
        self.reserves[asset] = r
        self.reserve_order.append(asset)
        return r

    def set_price(self, asset: str, price: int) -> None:
        self.prices[asset] = price

    def configure_collateral(self, asset: str, ltv_bps: int, lt_bps: int, bonus_bps: int) -> None:
        """LendingPoolConfigurator.configureReserveAsCollateral, with its checks."""
        if ltv_bps > lt_bps:
            raise AaveError("LPC_INVALID_CONFIGURATION")
        if lt_bps != 0:
            if bonus_bps <= PERCENTAGE_FACTOR:
                raise AaveError("LPC_INVALID_CONFIGURATION")
            if percent_mul(lt_bps, bonus_bps) > PERCENTAGE_FACTOR:
                raise AaveError("LPC_INVALID_CONFIGURATION")
        else:
            if bonus_bps != 0:
                raise AaveError("LPC_INVALID_CONFIGURATION")
            rr = self.reserves[asset]
            if rr.underlying_balance != 0 or rr.current_liquidity_rate != 0:       # _checkNoLiquidity
                raise AaveError("LPC_RESERVE_LIQUIDITY_NOT_0")
        c = self.reserves[asset].config
        c.ltv_bps, c.liquidation_threshold_bps, c.liquidation_bonus_bps = ltv_bps, lt_bps, bonus_bps

    def set_reserve_factor(self, asset: str, rf_bps: int) -> None:
        self.reserves[asset].config.reserve_factor_bps = rf_bps

    def set_strategy(self, asset: str, strategy: RateStrategy) -> None:
        self.reserves[asset].strategy = strategy

    # ---- user config helpers ---------------------------------------------
    def _uc(self, user: str) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        return self.using_as_collateral.setdefault(user, {}), self.borrowing.setdefault(user, {})

    def is_borrowing_any(self, user: str) -> bool:
        return any(self.borrowing.get(user, {}).values())

    # ---- GenericLogic -----------------------------------------------------
    def user_account_data(self, user: str) -> UserAccountData:
        coll, borr = self._uc(user)
        total_coll = total_debt = avg_ltv = avg_lt = 0
        for asset in self.reserve_order:
            if not (coll.get(asset) or borr.get(asset)):
                continue
            r = self.reserves[asset]
            c = r.config
            unit = 10 ** c.decimals
            price = self.prices[asset]
            if c.liquidation_threshold_bps != 0 and coll.get(asset):
                bal = r.atoken_balance(user, self.now)
                bal_eth = price * bal // unit
                total_coll += bal_eth
                avg_ltv += bal_eth * c.ltv_bps
                avg_lt += bal_eth * c.liquidation_threshold_bps
            if borr.get(asset):
                debt = r.stable_debt_balance(user, self.now) + r.variable_debt_balance(user, self.now)
                total_debt += price * debt // unit
        avg_ltv = avg_ltv // total_coll if total_coll > 0 else 0
        avg_lt = avg_lt // total_coll if total_coll > 0 else 0
        hf = health_factor_from_balances(total_coll, total_debt, avg_lt)
        return UserAccountData(total_coll, total_debt, avg_ltv, avg_lt, hf)

    def balance_decrease_allowed(self, asset: str, user: str, amount: int) -> bool:
        coll, _ = self._uc(user)
        if not self.is_borrowing_any(user) or not coll.get(asset):
            return True
        c = self.reserves[asset].config
        if c.liquidation_threshold_bps == 0:
            return True
        d = self.user_account_data(user)
        if d.total_debt_eth == 0:
            return True
        dec_eth = self.prices[asset] * amount // 10 ** c.decimals
        coll_after = d.total_collateral_eth - dec_eth
        if coll_after < 0:
            raise AaveError("SafeMath: subtraction overflow")
        if coll_after == 0:
            return False
        num = d.total_collateral_eth * d.avg_liquidation_threshold_bps - dec_eth * c.liquidation_threshold_bps
        if num < 0:
            raise AaveError("SafeMath: subtraction overflow")
        lt_after = num // coll_after
        return health_factor_from_balances(coll_after, d.total_debt_eth, lt_after) >= HEALTH_FACTOR_LIQUIDATION_THRESHOLD

    # ---- LendingPool actions ---------------------------------------------
    def deposit(self, user: str, asset: str, amount: int, on_behalf_of: Optional[str] = None) -> None:
        r = self.reserves[asset]
        if amount == 0:
            raise AaveError("VL_INVALID_AMOUNT")
        if not r.config.active:
            raise AaveError("VL_NO_ACTIVE_RESERVE")
        if r.config.frozen:
            raise AaveError("VL_RESERVE_FROZEN")
        target = on_behalf_of or user
        r.update_state(self.now)
        r.update_interest_rates(self.now, amount, 0)
        r.underlying_balance += amount
        first = r.atoken_mint(target, amount, r.liquidity_index)
        if first:
            self._uc(target)[0][asset] = True

    def withdraw(self, user: str, asset: str, amount: Optional[int]) -> int:
        """amount=None means type(uint256).max (withdraw everything)."""
        r = self.reserves[asset]
        bal = r.atoken_balance(user, self.now)
        to_withdraw = bal if amount is None or amount == UINT256_MAX else amount
        if to_withdraw == 0:
            raise AaveError("VL_INVALID_AMOUNT")
        if to_withdraw > bal:
            raise AaveError("VL_NOT_ENOUGH_AVAILABLE_USER_BALANCE")
        if not r.config.active:
            raise AaveError("VL_NO_ACTIVE_RESERVE")
        if not self.balance_decrease_allowed(asset, user, to_withdraw):
            raise AaveError("VL_TRANSFER_NOT_ALLOWED")
        r.update_state(self.now)
        r.update_interest_rates(self.now, 0, to_withdraw)
        if to_withdraw == bal:
            self._uc(user)[0][asset] = False
        r.atoken_burn(user, to_withdraw, r.liquidity_index)
        r.underlying_balance -= to_withdraw
        return to_withdraw

    def borrow(self, user: str, asset: str, amount: int, rate_mode: int = RATE_MODE_VARIABLE) -> None:
        r = self.reserves[asset]
        c = r.config
        if not c.active:
            raise AaveError("VL_NO_ACTIVE_RESERVE")
        if c.frozen:
            raise AaveError("VL_RESERVE_FROZEN")
        if amount == 0:
            raise AaveError("VL_INVALID_AMOUNT")
        if not c.borrowing_enabled:
            raise AaveError("VL_BORROWING_NOT_ENABLED")
        if rate_mode not in (RATE_MODE_STABLE, RATE_MODE_VARIABLE):
            raise AaveError("VL_INVALID_INTEREST_RATE_MODE_SELECTED")
        amount_eth = self.prices[asset] * amount // 10 ** c.decimals
        d = self.user_account_data(user)
        if d.total_collateral_eth == 0:
            raise AaveError("VL_COLLATERAL_BALANCE_IS_0")
        if d.health_factor <= HEALTH_FACTOR_LIQUIDATION_THRESHOLD:
            raise AaveError("VL_HEALTH_FACTOR_LOWER_THAN_LIQUIDATION_THRESHOLD")
        if d.avg_ltv_bps == 0:
            raise AaveError("MATH_DIVISION_BY_ZERO")
        needed = percent_div(d.total_debt_eth + amount_eth, d.avg_ltv_bps)
        if needed > d.total_collateral_eth:
            raise AaveError("VL_COLLATERAL_CANNOT_COVER_NEW_BORROW")
        if rate_mode == RATE_MODE_STABLE:
            if not c.stable_borrowing_enabled:
                raise AaveError("VL_STABLE_BORROWING_NOT_ENABLED")
            coll, _ = self._uc(user)
            if coll.get(asset) and c.ltv_bps != 0 and amount <= r.atoken_balance(user, self.now):
                raise AaveError("VL_COLLATERAL_SAME_AS_BORROWING_CURRENCY")
            if amount > percent_mul(r.underlying_balance, MAX_STABLE_LOAN_PERCENT):
                raise AaveError("VL_AMOUNT_BIGGER_THAN_MAX_LOAN_SIZE_STABLE")
        if amount > r.underlying_balance:
            raise AaveError("ERC20: transfer amount exceeds balance")
        r.update_state(self.now)
        if rate_mode == RATE_MODE_STABLE:
            first = r.stable_mint(user, amount, r.current_stable_borrow_rate, self.now)
        else:
            first = r.variable_mint(user, amount, r.variable_borrow_index)
        if first:
            self._uc(user)[1][asset] = True
        r.update_interest_rates(self.now, 0, amount)
        if amount > r.underlying_balance:
            raise AaveError("ERC20: transfer amount exceeds balance")
        r.underlying_balance -= amount

    def repay(self, user: str, asset: str, amount: Optional[int], rate_mode: int = RATE_MODE_VARIABLE,
              on_behalf_of: Optional[str] = None) -> int:
        r = self.reserves[asset]
        target = on_behalf_of or user
        stable = r.stable_debt_balance(target, self.now)
        variable = r.variable_debt_balance(target, self.now)
        # ValidationLogic.validateRepay
        if amount is not None and amount == 0:
            raise AaveError("VL_INVALID_AMOUNT")
        if not r.config.active:
            raise AaveError("VL_NO_ACTIVE_RESERVE")
        if rate_mode not in (RATE_MODE_STABLE, RATE_MODE_VARIABLE):
            raise AaveError("VL_INVALID_INTEREST_RATE_MODE_SELECTED")
        payback = stable if rate_mode == RATE_MODE_STABLE else variable
        if payback == 0:
            raise AaveError("VL_NO_DEBT_OF_SELECTED_TYPE")
        if (amount is None or amount == UINT256_MAX) and target != user:
            raise AaveError("VL_NO_EXPLICIT_AMOUNT_TO_REPAY_ON_BEHALF")
        if amount is not None and amount != UINT256_MAX and amount < payback:
            payback = amount
        r.update_state(self.now)
        if rate_mode == RATE_MODE_STABLE:
            r.stable_burn(target, payback, self.now)
        else:
            r.variable_burn(target, payback, r.variable_borrow_index)
        r.update_interest_rates(self.now, payback, 0)
        if stable + variable - payback == 0:
            self._uc(target)[1][asset] = False
        r.underlying_balance += payback
        return payback

    def set_user_use_reserve_as_collateral(self, user: str, asset: str, use: bool) -> None:
        r = self.reserves[asset]
        bal = r.atoken_balance(user, self.now)
        if bal == 0:
            raise AaveError("VL_UNDERLYING_BALANCE_NOT_GREATER_THAN_0")
        if not use and not self.balance_decrease_allowed(asset, user, bal):
            raise AaveError("VL_DEPOSIT_ALREADY_IN_USE")
        self._uc(user)[0][asset] = use

    def flashloan_premium(self, asset: str, premium: int) -> None:
        """The part of LendingPool.flashLoan that changes reserve state when
        the loan is repaid with its premium (mode 0)."""
        r = self.reserves[asset]
        r.update_state(self.now)
        # IERC20(aToken).totalSupply() right after updateState: scaled supply
        # (treasury included) times the liquidity index
        total_liquidity = ray_mul(r.scaled_atoken_total(), r.liquidity_index)
        r.cumulate_to_liquidity_index(total_liquidity, premium)
        r.update_interest_rates(self.now, premium, 0)
        r.underlying_balance += premium

    # ---- LendingPoolCollateralManager.liquidationCall ---------------------
    def validate_liquidation(self, collateral_asset: str, debt_asset: str, user: str) -> Tuple[Optional[str], int, int, int]:
        """Returns (error or None, healthFactor, userStableDebt, userVariableDebt)."""
        cr, dr = self.reserves[collateral_asset], self.reserves[debt_asset]
        hf = self.user_account_data(user).health_factor
        stable = dr.stable_debt_balance(user, self.now)
        variable = dr.variable_debt_balance(user, self.now)
        if not cr.config.active or not dr.config.active:
            return "VL_NO_ACTIVE_RESERVE", hf, stable, variable
        if hf >= HEALTH_FACTOR_LIQUIDATION_THRESHOLD:
            return "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD", hf, stable, variable
        coll, _ = self._uc(user)
        if not (cr.config.liquidation_threshold_bps > 0 and coll.get(collateral_asset)):
            return "LPCM_COLLATERAL_CANNOT_BE_LIQUIDATED", hf, stable, variable
        if stable == 0 and variable == 0:
            return "LPCM_SPECIFIED_CURRENCY_NOT_BORROWED_BY_USER", hf, stable, variable
        return None, hf, stable, variable

    def available_collateral_to_liquidate(self, collateral_asset: str, debt_asset: str,
                                          debt_to_cover: int, user_collateral_balance: int) -> Tuple[int, int]:
        cr, dr = self.reserves[collateral_asset], self.reserves[debt_asset]
        cp, dp = self.prices[collateral_asset], self.prices[debt_asset]
        bonus = cr.config.liquidation_bonus_bps
        cdec, ddec = cr.config.decimals, dr.config.decimals
        max_coll = percent_mul(dp * debt_to_cover * 10 ** cdec, bonus) // (cp * 10 ** ddec)
        if max_coll > user_collateral_balance:
            collateral_amount = user_collateral_balance
            debt_needed = percent_div(cp * collateral_amount * 10 ** ddec // (dp * 10 ** cdec), bonus)
        else:
            collateral_amount, debt_needed = max_coll, debt_to_cover
        return collateral_amount, debt_needed

    def preview_liquidation(self, collateral_asset: str, debt_asset: str, user: str,
                            debt_to_cover: int) -> Tuple[Optional[str], int, int, int]:
        """What liquidationCall would do, without doing it:
        (error, actualDebtToLiquidate, maxCollateralToLiquidate, healthFactor)."""
        err, hf, stable, variable = self.validate_liquidation(collateral_asset, debt_asset, user)
        if err:
            return err, 0, 0, hf
        cr = self.reserves[collateral_asset]
        user_coll = cr.atoken_balance(user, self.now)
        max_debt = percent_mul(stable + variable, LIQUIDATION_CLOSE_FACTOR_PERCENT)
        actual = max_debt if debt_to_cover > max_debt else debt_to_cover
        max_coll, needed = self.available_collateral_to_liquidate(collateral_asset, debt_asset, actual, user_coll)
        if needed < actual:
            actual = needed
        return None, actual, max_coll, hf

    def liquidation_call(self, liquidator: str, collateral_asset: str, debt_asset: str, user: str,
                         debt_to_cover: int, receive_atoken: bool = False) -> LiquidationResult:
        err, hf, stable, variable = self.validate_liquidation(collateral_asset, debt_asset, user)
        if err:
            raise AaveError(err)
        cr, dr = self.reserves[collateral_asset], self.reserves[debt_asset]
        user_coll = cr.atoken_balance(user, self.now)
        max_debt = percent_mul(stable + variable, LIQUIDATION_CLOSE_FACTOR_PERCENT)
        actual = max_debt if debt_to_cover > max_debt else debt_to_cover
        max_coll, needed = self.available_collateral_to_liquidate(collateral_asset, debt_asset, actual, user_coll)
        if needed < actual:
            actual = needed
        if not receive_atoken and cr.underlying_balance < max_coll:
            raise AaveError("LPCM_NOT_ENOUGH_LIQUIDITY_TO_LIQUIDATE")
        dr.update_state(self.now)
        if variable >= actual:
            dr.variable_burn(user, actual, dr.variable_borrow_index)
        else:
            if variable > 0:
                dr.variable_burn(user, variable, dr.variable_borrow_index)
            dr.stable_burn(user, actual - variable, self.now)
        dr.update_interest_rates(self.now, actual, 0)
        if receive_atoken:
            liq_prev = cr.scaled_atoken.get(liquidator, 0)
            cr.atoken_transfer(user, liquidator, max_coll, cr.normalized_income(self.now))
            if liq_prev == 0:
                self._uc(liquidator)[0][collateral_asset] = True
        else:
            cr.update_state(self.now)
            cr.update_interest_rates(self.now, 0, max_coll)
            cr.atoken_burn(user, max_coll, cr.liquidity_index)
            cr.underlying_balance -= max_coll
        if max_coll == user_coll:
            self._uc(user)[0][collateral_asset] = False
        dr.underlying_balance += actual
        return LiquidationResult(actual, max_coll, hf, receive_atoken)

    # ---- the protocol quantities z that agent policies observe ------------
    def agent_observables(self, user: str) -> dict:
        d = self.user_account_data(user)
        out = {"health_factor": d.health_factor / WAD if d.health_factor != UINT256_MAX else float("inf"),
               "total_collateral_eth": d.total_collateral_eth, "total_debt_eth": d.total_debt_eth,
               "avg_ltv": d.avg_ltv_bps / PERCENTAGE_FACTOR,
               "avg_liquidation_threshold": d.avg_liquidation_threshold_bps / PERCENTAGE_FACTOR,
               "available_borrows_eth": d.available_borrows_eth, "rates": {}}
        for asset, r in self.reserves.items():
            out["rates"][asset] = {"variable_borrow": r.current_variable_borrow_rate / RAY,
                                   "stable_borrow": r.current_stable_borrow_rate / RAY,
                                   "liquidity": r.current_liquidity_rate / RAY,
                                   "liquidation_bonus": r.config.liquidation_bonus_bps / PERCENTAGE_FACTOR - 1}
        return out


def health_factor_from_balances(total_collateral_eth: int, total_debt_eth: int, lt_bps: int) -> int:
    if total_debt_eth == 0:
        return UINT256_MAX
    return wad_div(percent_mul(total_collateral_eth, lt_bps), total_debt_eth)
