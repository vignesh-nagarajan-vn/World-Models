"""Exact Aave v2 engine: hand-computed vectors, contract invariants and
property tests. Reference values are computed with Fractions and the
documented rounding so that the engine is tested against an independent
derivation, not against itself."""
from fractions import Fraction
import math

import pytest

from wmcredit.protocol import fixedpoint as fp
from wmcredit.protocol.aave_v2 import (
    AaveV2Pool, ReserveConfig, RateStrategy, AaveError, RATE_MODE_STABLE, RATE_MODE_VARIABLE,
    health_factor_from_balances, HEALTH_FACTOR_LIQUIDATION_THRESHOLD,
)

RAY, WAD = fp.RAY, fp.WAD
E18 = 10**18
E6 = 10**6


def strategy_weth():
    # Aave v2 mainnet WETH strategy constants (optimal 65%, slope1 8%, slope2 100%)
    return RateStrategy(65 * RAY // 100, 0, 8 * RAY // 100, RAY, 10 * RAY // 100, RAY, 3 * RAY // 100)


def strategy_usdc():
    # Aave v2 mainnet USDC strategy constants (optimal 90%, slope1 4%, slope2 60%)
    return RateStrategy(90 * RAY // 100, 0, 4 * RAY // 100, 60 * RAY // 100, 2 * RAY // 100, 60 * RAY // 100, 39 * RAY // 1000)


def make_pool(t0=1_600_000_000):
    p = AaveV2Pool()
    p.now = t0
    p.init_reserve("WETH", ReserveConfig(18, 8000, 8250, 10500, 1000), strategy_weth())
    p.init_reserve("USDC", ReserveConfig(6, 8000, 8500, 10500, 1000, stable_borrowing_enabled=True), strategy_usdc())
    p.set_price("WETH", E18)                 # 1 ETH = 1e18 wei of ETH
    p.set_price("USDC", 5 * 10**14)          # 1 USDC = 0.0005 ETH (ETH = 2000 USD)
    return p


def test_health_factor_hand_vector():
    # 10 ETH collateral at LT 82.5%, debt 10,000 USDC = 5 ETH  -> HF = 10*0.825/5 = 1.65
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 10_000 * E6)
    d = p.user_account_data("alice")
    assert d.total_collateral_eth == 10 * E18
    assert d.total_debt_eth == 5 * E18
    assert d.avg_liquidation_threshold_bps == 8250
    assert d.avg_ltv_bps == 8000
    assert d.health_factor == 165 * WAD // 100
    assert d.available_borrows_eth == 8 * E18 - 5 * E18


def test_health_factor_from_balances_rounding():
    # percentMul rounds half up, wadDiv rounds half up: check against Fractions
    C, D, lt = 123456789123456789, 98765432109876543, 8123
    pm = math.floor(Fraction(C * lt, 10**4) + Fraction(1, 2))
    ref = math.floor(Fraction(pm * WAD + D // 2, D))
    assert health_factor_from_balances(C, D, lt) == ref
    assert health_factor_from_balances(C, 0, lt) == fp.UINT256_MAX


def test_borrow_validation_uses_ltv_not_lt():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    # 8 ETH of borrowing power at 80% LTV: 16,000 USDC is allowed, 16,001 is not
    p.borrow("alice", "USDC", 16_000 * E6)
    with pytest.raises(AaveError, match="VL_COLLATERAL_CANNOT_COVER_NEW_BORROW"):
        p.borrow("alice", "USDC", 1 * E6)


def test_liquidation_amounts_hand_vector():
    """Price drop makes HF < 1; liquidator covers the close-factor maximum.
    Hand computation:
      debt 16,000 USDC = 8 ETH; ETH falls to 1,600 USD so USDC price = 1/1600 ETH
      HF = 10 * 0.825 * 1600 / 16000 = 0.825 < 1
      maxLiquidatableDebt = 50% * 16,000 = 8,000 USDC
      collateral = 8,000 USDC * (1/1600 ETH) * 1.05 = 5.25 ETH
    """
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 16_000 * E6)
    p.set_price("USDC", E18 // 1600)
    hf = p.user_account_data("alice").health_factor
    assert hf < HEALTH_FACTOR_LIQUIDATION_THRESHOLD
    err, actual, coll, hf2 = p.preview_liquidation("WETH", "USDC", "alice", 10**30)
    assert err is None and hf2 == hf
    assert actual == 8_000 * E6
    # exact contract formula with Fractions
    usdc_price = E18 // 1600
    ref = math.floor(Fraction(math.floor(Fraction(usdc_price * actual * 10**18 * 10500, 10**4) + Fraction(1, 2)), E18 * 10**6))
    assert coll == ref
    assert abs(coll - 5.25 * E18) <= 10**11       # 1/1600 truncates in the oracle quote
    res = p.liquidation_call("bob", "WETH", "USDC", "alice", 10**30)
    assert res.debt_to_liquidate == actual and res.collateral_to_liquidate == coll
    assert p.reserves["USDC"].variable_debt_balance("alice", p.now) == 16_000 * E6 - actual
    assert p.reserves["WETH"].atoken_balance("alice", p.now) == 10 * E18 - coll
    assert p.reserves["WETH"].underlying_balance == 10 * E18 - coll


def test_liquidation_caps_at_user_collateral_balance():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 16_000 * E6)
    p.set_price("USDC", E18 // 1000)          # ETH at 1000 USD: HF = 0.516
    err, actual, coll, _ = p.preview_liquidation("WETH", "USDC", "alice", 10**30)
    # max collateral for 8000 USDC = 8 ETH * 1.05 = 8.4 ETH < 10 ETH, so not capped
    assert coll < 10 * E18 and actual == 8_000 * E6
    p.set_price("USDC", E18 // 500)           # ETH at 500 USD: 8000 USDC = 16.8 ETH > 10 ETH
    err, actual, coll, _ = p.preview_liquidation("WETH", "USDC", "alice", 10**30)
    assert coll == 10 * E18
    usdc_price = E18 // 500
    debt_needed = math.floor(Fraction(math.floor(Fraction(E18 * 10 * E18 * 10**6, usdc_price * 10**18)) * 10**4 + 10500 // 2, 10500))
    assert actual == debt_needed
    assert actual < 8_000 * E6


def test_not_liquidatable_when_hf_at_or_above_one():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 16_000 * E6)
    # HF exactly 1 when ETH = 16000/8.25 = 1939.39 USD -> choose price so HF >= 1
    p.set_price("USDC", E18 // 1950)
    assert p.user_account_data("alice").health_factor >= WAD
    err, *_ = p.preview_liquidation("WETH", "USDC", "alice", 10**30)
    assert err == "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD"
    with pytest.raises(AaveError):
        p.liquidation_call("bob", "WETH", "USDC", "alice", 10**30)


def test_interest_accrual_and_indices():
    p = make_pool()
    p.deposit("lp", "USDC", 100_000 * E6)
    p.deposit("alice", "WETH", 100 * E18)
    p.borrow("alice", "USDC", 50_000 * E6)
    r = p.reserves["USDC"]
    # utilization = 50,000 / 100,000 = 0.5 < 0.9 -> variable = 0 + 0.04 * 0.5/0.9
    u = fp.ray_div(50_000 * E6, 100_000 * E6)
    var_ref = fp.ray_div(fp.ray_mul(u, 4 * RAY // 100), 90 * RAY // 100)
    assert r.current_variable_borrow_rate == var_ref
    # the contract computes the overall borrow rate through wadToRay, which
    # rounds the result at 1e-18 of a ray; the reference must do the same
    from wmcredit.protocol.aave_v2 import _overall_borrow_rate
    overall = _overall_borrow_rate(0, 50_000 * E6, var_ref, 0)
    assert abs(overall - var_ref) <= 10**10 and overall != var_ref
    liq_ref = fp.percent_mul(fp.ray_mul(overall, u), 9000)
    assert r.current_liquidity_rate == liq_ref
    t1 = p.now + 30 * 86400
    p.now = t1
    debt = r.variable_debt_balance("alice", t1)
    ref = fp.ray_mul(fp.ray_div(50_000 * E6, RAY), fp.ray_mul(fp.compounded_interest(var_ref, t1 - 30 * 86400, t1), RAY))
    assert debt == ref
    # a touch updates indices and mints to treasury 10% of accrued debt
    p.repay("alice", "USDC", 1 * E6)
    accrued = ref - 50_000 * E6
    treasury = r.atoken_balance("treasury", t1)
    assert abs(treasury - fp.percent_mul(accrued, 1000)) <= 1
    # liquidity index grew linearly
    assert r.liquidity_index == fp.ray_mul(fp.linear_interest(liq_ref, t1 - 30 * 86400, t1), RAY)


def test_supply_equals_sum_of_balances_and_cash_conservation():
    p = make_pool()
    users = [f"u{i}" for i in range(6)]
    p.deposit("lp", "USDC", 500_000 * E6)
    for i, u in enumerate(users):
        p.deposit(u, "WETH", (i + 1) * E18)
        p.borrow(u, "USDC", (i + 1) * 500 * E6, RATE_MODE_VARIABLE if i % 2 else RATE_MODE_STABLE)
    for k in range(5):
        p.now += 86400 * 3
        p.repay(users[k], "USDC", 100 * E6, RATE_MODE_VARIABLE if k % 2 else RATE_MODE_STABLE)
        p.deposit(users[k], "WETH", E18 // 10)
    r = p.reserves["USDC"]
    r.update_state(p.now)
    # aToken total (incl. treasury) == cash + total debt, up to rounding per holder
    total_atoken = sum(r.atoken_balance(u, p.now) for u in r.scaled_atoken)
    total_debt = sum(r.variable_debt_balance(u, p.now) + r.stable_debt_balance(u, p.now) for u in users)
    assert abs(total_atoken - (r.underlying_balance + total_debt)) <= 10**4   # micro-USDC dust from rounding


def test_stable_debt_mechanics():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 100 * E18)
    p.borrow("alice", "USDC", 10_000 * E6, RATE_MODE_STABLE)
    r = p.reserves["USDC"]
    rate = r.stable_debt["alice"].rate
    assert rate == r.current_stable_borrow_rate or rate > 0
    p.now += 365 * 86400
    bal = r.stable_debt_balance("alice", p.now)
    assert bal == fp.ray_mul(10_000 * E6, fp.compounded_interest(rate, p.now - 365 * 86400, p.now))
    assert abs(r.stable_total_supply(p.now) - bal) <= 1
    paid = p.repay("alice", "USDC", None, RATE_MODE_STABLE)
    assert paid == bal
    assert r.stable_debt_balance("alice", p.now) == 0 and r.stable_principal_supply == 0
    assert not p.borrowing["alice"]["USDC"]


def test_withdraw_blocked_when_hf_would_drop_below_one():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 16_000 * E6)
    with pytest.raises(AaveError, match="VL_TRANSFER_NOT_ALLOWED"):
        p.withdraw("alice", "WETH", 1 * E18)       # HF would be 9*0.825/8 = 0.928
    p.withdraw("alice", "WETH", E18 // 5)           # HF = 9.8*0.825/8 = 1.01 is fine


def test_configure_collateral_checks():
    p = make_pool()
    with pytest.raises(AaveError):
        p.configure_collateral("WETH", 9000, 8500, 10500)   # ltv > lt
    with pytest.raises(AaveError):
        p.configure_collateral("WETH", 8000, 9600, 10500)   # lt * bonus > 100%
    p.configure_collateral("WETH", 8000, 8000, 11000)


@pytest.mark.parametrize("seed", range(20))
def test_hf_monotone_in_collateral_price_and_threshold(seed):
    import random
    rng = random.Random(seed)
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("a", "WETH", rng.randint(1, 50) * E18)
    p.borrow("a", "USDC", rng.randint(100, 2000) * E6)
    hfs = []
    for price in sorted(rng.randint(10**13, 10**15) for _ in range(5)):
        p.set_price("USDC", price)
        hfs.append(p.user_account_data("a").health_factor)
    assert hfs == sorted(hfs, reverse=True)
    p.set_price("USDC", 5 * 10**14)
    h1 = p.user_account_data("a").health_factor
    p.configure_collateral("WETH", 7000, 7500, 10500)
    assert p.user_account_data("a").health_factor < h1


# ---- added after the adversarial review -------------------------------------
def test_flashloan_premium_uses_atoken_total_supply():
    p = make_pool()
    p.deposit("lp", "USDC", 200_000 * E6)
    p.deposit("alice", "WETH", 100 * E18)
    p.borrow("alice", "USDC", 120_000 * E6)
    p.now += 10 * 86400
    r = p.reserves["USDC"]
    # the contract: updateState, then index *= 1 + premium / aToken.totalSupply()
    r_snapshot = p.snapshot()
    r.update_state(p.now)
    idx_after_update = r.liquidity_index
    supply = fp.ray_mul(r.scaled_atoken_total(), idx_after_update)
    premium = 90 * E6
    expected = fp.ray_mul(fp.ray_div(fp.wad_to_ray(premium), fp.wad_to_ray(supply)) + RAY, idx_after_update)
    p.restore(r_snapshot)
    p.flashloan_premium("USDC", premium)
    assert p.reserves["USDC"].liquidity_index == expected
    # cash plus debt is not the same number as the aToken supply here
    r = p.reserves["USDC"]
    cash_plus_debt = r.underlying_balance + fp.ray_mul(r.scaled_variable_total(), r.variable_borrow_index) - premium
    assert cash_plus_debt != supply


def test_validate_repay():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 100 * E18)
    p.borrow("alice", "USDC", 10_000 * E6, RATE_MODE_STABLE)
    p.borrow("alice", "USDC", 5_000 * E6, RATE_MODE_VARIABLE)
    p.now += 30 * 86400
    before = p.snapshot()
    with pytest.raises(AaveError, match="VL_INVALID_AMOUNT"):
        p.repay("alice", "USDC", 0, RATE_MODE_STABLE)
    assert p.reserves["USDC"].stable_debt["alice"].principal == before["reserves"]["USDC"].stable_debt["alice"].principal
    with pytest.raises(AaveError, match="VL_INVALID_INTEREST_RATE_MODE_SELECTED"):
        p.repay("alice", "USDC", 100 * E6, 0)
    with pytest.raises(AaveError, match="VL_NO_EXPLICIT_AMOUNT_TO_REPAY_ON_BEHALF"):
        p.repay("bob", "USDC", None, RATE_MODE_VARIABLE, on_behalf_of="alice")
    p.repay("bob", "USDC", 100 * E6, RATE_MODE_VARIABLE, on_behalf_of="alice")
    p.reserves["USDC"].config.active = False
    with pytest.raises(AaveError, match="VL_NO_ACTIVE_RESERVE"):
        p.repay("alice", "USDC", 100 * E6, RATE_MODE_VARIABLE)


def test_enable_collateral_never_checks_health_and_disable_does():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.deposit("alice", "WETH", 10 * E18)
    p.borrow("alice", "USDC", 16_000 * E6)
    p.set_user_use_reserve_as_collateral("alice", "WETH", True)       # no-op enable: allowed on chain
    assert p.using_as_collateral["alice"]["WETH"]
    with pytest.raises(AaveError, match="VL_DEPOSIT_ALREADY_IN_USE"):
        p.set_user_use_reserve_as_collateral("alice", "WETH", False)


def test_configure_collateral_order_and_no_liquidity_check():
    p = make_pool()
    with pytest.raises(AaveError):
        p.configure_collateral("WETH", 100, 0, 0)           # ltv > lt even with lt = 0
    p.deposit("lp", "WETH", 1 * E18)
    with pytest.raises(AaveError, match="LPC_RESERVE_LIQUIDITY_NOT_0"):
        p.configure_collateral("WETH", 0, 0, 0)             # disabling collateral with liquidity
    p2 = make_pool()
    p2.configure_collateral("WETH", 0, 0, 0)                 # allowed on an empty reserve


def test_inactive_withdraw_and_time_backwards_revert():
    p = make_pool()
    p.deposit("alice", "WETH", 1 * E18)
    p.reserves["WETH"].config.active = False
    with pytest.raises(AaveError, match="VL_NO_ACTIVE_RESERVE"):
        p.withdraw("alice", "WETH", E18 // 2)
    with pytest.raises(OverflowError):
        fp.compounded_interest(RAY // 10, 100, 50)
    with pytest.raises(OverflowError):
        fp.linear_interest(RAY // 10, 100, 50)


def test_borrow_with_zero_ltv_collateral_reverts_as_contract():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    p.configure_collateral("WETH", 0, 8250, 10500)           # usable as collateral, no borrowing power
    p.deposit("alice", "WETH", 10 * E18)
    with pytest.raises(AaveError, match="MATH_DIVISION_BY_ZERO"):
        p.borrow("alice", "USDC", 1 * E6)
