"""Exact Compound v2 engine: hand-computed vectors and invariants."""
from fractions import Fraction
import math

import pytest

from wmcredit.protocol import fixedpoint as fp
from wmcredit.protocol.compound_v2 import (
    CompoundV2, CToken, JumpRateModel, WhitePaperModel, CompoundError, utilization_rate, supply_rate,
)

E18 = 10**18
BLOCKS_PER_YEAR = 2_102_400


def cusdc_model():
    # cUSDC JumpRateModelV2 (mainnet, 2020): base 0, multiplier 5%, jump 109%, kink 80%
    return JumpRateModel.v2(0, 5 * 10**16, 109 * 10**16, 8 * 10**17, BLOCKS_PER_YEAR)


def ceth_model():
    # cETH WhitePaper model: base 2%, multiplier 10% (per year)
    return WhitePaperModel.from_yearly(2 * 10**16, 10**17, BLOCKS_PER_YEAR)


def make():
    c = CompoundV2()
    c.block = 10_000_000
    c.list_market(CToken("cETH", 18, ceth_model(), 2 * 10**26, reserve_factor=2 * 10**17))
    c.list_market(CToken("cUSDC", 6, cusdc_model(), 2 * 10**14, reserve_factor=75 * 10**15))
    # getUnderlyingPrice: USD scaled by 1e(36-decimals). ETH = 2000, USDC = 1
    c.set_price("cETH", 2000 * E18)
    c.set_price("cUSDC", 1 * 10**30)
    c.set_collateral_factor("cETH", 75 * 10**16)
    c.set_collateral_factor("cUSDC", 75 * 10**16)
    return c


def test_mint_exchange_rate_hand_vector():
    c = make()
    tokens = c.mint("alice", "cETH", 10 * E18)
    # initial exchange rate 0.02 (2e26 with 18-dec underlying, cTokens have 8 decimals): 10 ETH -> 500 cETH
    assert tokens == 500 * 10**8
    assert c.markets["cETH"].exchange_rate_stored() == 2 * 10**26


def test_account_liquidity_hand_vector():
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 10_000 * 10**6)
    liq = c.account_liquidity("alice")
    # collateral 10 ETH * 2000 * 0.75 = 15,000 USD; borrow 10,000 USD -> liquidity 5,000e18
    assert liq.sum_collateral == 15_000 * E18
    assert liq.sum_borrow_plus_effects == 10_000 * E18
    assert liq.liquidity == 5_000 * E18 and liq.shortfall == 0
    with pytest.raises(CompoundError, match="INSUFFICIENT_LIQUIDITY"):
        c.borrow("alice", "cUSDC", 5_001 * 10**6)
    c.borrow("alice", "cUSDC", 5_000 * 10**6)


def test_liquidation_seize_hand_vector():
    """ETH falls to 1,200 USD: collateral 10*1200*0.75 = 9,000 < 15,000 borrow.
    Close factor 50% -> max repay 7,500 USDC.
    seizeTokens = repay * incentive * priceBorrowed / (priceCollateral * exchangeRate)
               = 7,500e6 * 1.08 * 1e30 / (1200e18 * 2e26) = 7500*1.08/(1200*0.02) cETH units
               = 337.5 cETH = 337.5e8 token units."""
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 15_000 * 10**6)
    c.set_price("cETH", 1200 * E18)
    liq = c.account_liquidity("alice")
    assert liq.shortfall == 6_000 * E18
    err, actual, seize, sf = c.preview_liquidation("alice", "cUSDC", "cETH", 7_500 * 10**6)
    assert err is None and actual == 7_500 * 10**6
    # exact Exp arithmetic with Fractions (each mul_/div_ truncates)
    num = math.floor(Fraction(108 * 10**16 * 10**30, E18))
    den = math.floor(Fraction(1200 * E18 * 2 * 10**26, E18))
    ratio = math.floor(Fraction(num * E18, den))
    ref = math.floor(Fraction(ratio * 7_500 * 10**6, E18))
    assert seize == ref == 3375 * 10**7
    err, *_ = c.preview_liquidation("alice", "cUSDC", "cETH", 7_500 * 10**6 + 1)
    assert err == "TOO_MUCH_REPAY"
    repaid, seized = c.liquidate("bob", "alice", "cUSDC", "cETH", 7_500 * 10**6)
    assert (repaid, seized) == (7_500 * 10**6, ref)
    m = c.markets["cETH"]
    protocol_share = math.floor(Fraction(ref * 28 * 10**15, E18))
    assert m.account_tokens["bob"] == ref - protocol_share
    assert m.account_tokens["alice"] == 500 * 10**8 - ref
    assert m.total_reserves == math.floor(Fraction(2 * 10**26 * protocol_share, E18))
    assert c.markets["cUSDC"].borrow_balance_stored("alice") == 7_500 * 10**6


def test_no_liquidation_without_shortfall():
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 15_000 * 10**6)
    c.set_price("cETH", 2001 * E18)
    err, *_ = c.preview_liquidation("alice", "cUSDC", "cETH", 1 * 10**6)
    assert err == "INSUFFICIENT_SHORTFALL"
    c.set_price("cETH", 2000 * E18)          # collateral == borrow exactly: no shortfall either
    err, *_ = c.preview_liquidation("alice", "cUSDC", "cETH", 1 * 10**6)
    assert err == "INSUFFICIENT_SHORTFALL"


def test_accrue_interest_hand_vector():
    c = make()
    c.mint("lp", "cUSDC", 100_000 * 10**6)
    c.mint("alice", "cETH", 100 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 50_000 * 10**6)
    m = c.markets["cUSDC"]
    ur = utilization_rate(m.cash, m.total_borrows, m.total_reserves)
    assert ur == 5 * 10**17
    rate = m.model.borrow_rate(m.cash, m.total_borrows, m.total_reserves)
    # JumpRateModelV2: multiplierPerBlock = 0.05e18*1e18/(blocksPerYear*0.8e18); rate = ur*mpb/1e18
    mpb = 5 * 10**16 * E18 // (BLOCKS_PER_YEAR * 8 * 10**17)
    assert rate == ur * mpb // E18
    c.block += 1000
    info = m.accrue_interest(c.block)
    sif = rate * 1000
    interest = sif * 50_000 * 10**6 // E18
    assert info["interest_accumulated"] == interest
    assert m.total_borrows == 50_000 * 10**6 + interest
    assert m.total_reserves == 75 * 10**15 * interest // E18
    assert m.borrow_index == sif * E18 // E18 + E18
    # borrower balance = principal * index / snapshot index
    assert m.borrow_balance_stored("alice") == 50_000 * 10**6 * m.borrow_index // E18
    assert m.borrow_balance_stored("alice") == 50_000 * 10**6 + interest
    # supply rate formula
    assert supply_rate(m.model, m.cash, m.total_borrows, m.total_reserves, m.reserve_factor) == \
        utilization_rate(m.cash, m.total_borrows, m.total_reserves) * (m.model.borrow_rate(m.cash, m.total_borrows, m.total_reserves) * (E18 - m.reserve_factor) // E18) // E18


def test_jump_above_kink():
    model = cusdc_model()
    # at 90% utilisation: normal(kink) + (0.9-0.8) * jump
    cash, borrows = 10 * E18, 90 * E18
    ur = utilization_rate(cash, borrows, 0)
    normal = model.kink * model.multiplier_per_block // E18 + model.base_rate_per_block
    assert model.borrow_rate(cash, borrows, 0) == (ur - model.kink) * model.jump_multiplier_per_block // E18 + normal


def test_redeem_blocked_by_shortfall_and_exit_market():
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 15_000 * 10**6)
    with pytest.raises(CompoundError, match="INSUFFICIENT_LIQUIDITY"):
        c.redeem("alice", "cETH", redeem_tokens=1 * 10**8)
    with pytest.raises(CompoundError, match="NONZERO_BORROW_BALANCE"):
        c.exit_market("alice", "cUSDC")
    c.repay("alice", "cUSDC", None)
    c.exit_market("alice", "cUSDC")
    tokens, amount = c.redeem("alice", "cETH", redeem_tokens=500 * 10**8)
    assert amount == 10 * E18 and c.markets["cETH"].account_tokens["alice"] == 0


# ---- added after the adversarial review -------------------------------------
from wmcredit.protocol.compound_v2 import WhitePaperModel2019
from wmcredit.protocol.fixedpoint import exp_mul_round, exp_mul


def test_whitepaper_2019_arithmetic():
    m = WhitePaperModel2019(2 * 10**16, 10**17, BLOCKS_PER_YEAR)
    cash, borrows, reserves = 10**24, 3 * 10**24, 10**23
    ur = borrows * E18 // (cash + borrows)                   # reserves ignored
    annual = ur * 10**17 // E18 + 2 * 10**16
    assert m.borrow_rate(cash, borrows, reserves) == annual // BLOCKS_PER_YEAR
    # differs from the per-block form on a non-divisible case
    later = WhitePaperModel.from_yearly(2 * 10**16, 10**17, BLOCKS_PER_YEAR)
    assert m.borrow_rate(cash, borrows, reserves) != later.borrow_rate(cash, borrows, reserves)


def test_exp_rounding_mode_changes_seize_by_rounding():
    # CarefulMath-era Comptroller rounds mulExp half-up; find a case where it matters
    c_trunc, c_round = make(), CompoundV2(exp_rounding=True)
    for cc in (c_round,):
        cc.block = 10_000_000
        cc.list_market(CToken("cETH", 18, ceth_model(), 2 * 10**26, reserve_factor=2 * 10**17))
        cc.list_market(CToken("cUSDC", 6, cusdc_model(), 2 * 10**14, reserve_factor=75 * 10**15))
        cc.set_price("cETH", 2000 * E18); cc.set_price("cUSDC", 10**30)
        cc.set_collateral_factor("cETH", 75 * 10**16); cc.set_collateral_factor("cUSDC", 75 * 10**16)
    pb, pc = 10**30 + 7, 1234 * E18 + 567_891_234_567_891_234
    for cc in (c_trunc, c_round):
        cc.set_price("cUSDC", pb); cc.set_price("cETH", pc)
    xr = 2 * 10**26
    num_t, num_r = exp_mul(108 * 10**16, pb), exp_mul_round(108 * 10**16, pb)
    den_t, den_r = exp_mul(pc, xr), exp_mul_round(pc, xr)
    assert (num_t, den_t) != (num_r, den_r)                  # rounding differs on these inputs
    s_t = c_trunc.seize_tokens_for("cUSDC", "cETH", 7_333_333_333)
    s_r = c_round.seize_tokens_for("cUSDC", "cETH", 7_333_333_333)
    assert s_t == math.floor(Fraction(math.floor(Fraction(num_t * E18, den_t)) * 7_333_333_333, E18))
    assert s_r == math.floor(Fraction(math.floor(Fraction(num_r * E18, den_r)) * 7_333_333_333, E18))


def test_seize_vector_exercises_truncation():
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 15_000 * 10**6)
    pc = 1234 * E18 + 567_891_234_567_891_234
    c.set_price("cETH", pc)
    repay = 7_333_333_333
    err, actual, seize, _ = c.preview_liquidation("alice", "cUSDC", "cETH", repay)
    assert err is None
    num = Fraction(108 * 10**16 * 10**30, E18); den = Fraction(pc * 2 * 10**26, E18)
    assert den.denominator != 1 or num.denominator != 1 or Fraction(math.floor(num) * E18, math.floor(den)).denominator != 1
    ratio = math.floor(Fraction(math.floor(num) * E18, math.floor(den)))
    exact = Fraction(ratio * repay, E18)
    assert exact.denominator != 1                             # truncation is live here
    assert seize == math.floor(exact)
    assert seize != math.ceil(exact)                          # rounding up would give a different number


def test_partial_repay_after_index_change():
    c = make()
    c.mint("lp", "cUSDC", 100_000 * 10**6)
    c.mint("alice", "cETH", 100 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 50_000 * 10**6)
    m = c.markets["cUSDC"]
    c.block += 12345
    c.repay("alice", "cUSDC", 1_234_567)
    snap = m.account_borrows["alice"]
    assert snap.interest_index == m.borrow_index
    c.block += 777
    m.accrue_interest(c.block)
    assert m.borrow_balance_stored("alice") == snap.principal * m.borrow_index // snap.interest_index


def test_deprecated_market_liquidation_and_total_borrows_guard():
    c = make()
    c.mint("lp", "cUSDC", 1_000_000 * 10**6)
    c.mint("alice", "cETH", 10 * E18)
    c.enter_market("alice", "cETH")
    c.borrow("alice", "cUSDC", 5_000 * 10**6)
    # deprecate cUSDC: collateral factor 0, borrow paused, reserve factor 100%
    c.set_collateral_factor("cUSDC", 0); c.set_borrow_paused("cUSDC", True); c.set_reserve_factor("cUSDC", E18)
    err, actual, seize, _ = c.preview_liquidation("alice", "cUSDC", "cETH", 5_000 * 10**6)   # no shortfall, full repay
    assert err is None and actual == 5_000 * 10**6
    err, *_ = c.preview_liquidation("alice", "cUSDC", "cETH", 5_000 * 10**6 + 1)
    assert err is not None
    # total-borrows guard: forcing the aggregate below the account balance must revert
    c.markets["cUSDC"].total_borrows = 4_000 * 10**6
    with pytest.raises(CompoundError, match="NEW_TOTAL_BALANCE"):
        c.repay("alice", "cUSDC", None)


def test_redeem_zero_zero_and_reserves():
    c = make()
    c.mint("alice", "cETH", 1 * E18)
    assert c.redeem("alice", "cETH", 0, 0) == (0, 0)
    m = c.markets["cETH"]
    cash0, res0 = m.cash, m.total_reserves
    c.add_reserves("cETH", 10**17)
    assert (m.cash, m.total_reserves) == (cash0 + 10**17, res0 + 10**17)
    with pytest.raises(CompoundError, match="RESERVES_VALIDATION"):
        c.reduce_reserves("cETH", 10**18)
    c.reduce_reserves("cETH", 10**17)
    assert (m.cash, m.total_reserves) == (cash0, res0)
