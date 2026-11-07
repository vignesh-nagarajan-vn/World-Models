"""Engine-generated histories for validating the replay harness.

Random agents deposit, borrow, repay and withdraw through the *exact* engine,
prices follow a random walk, parameters change on a schedule, and a greedy
liquidator liquidates every eligible position each step. Every action is
recorded in the replay event schema, with liquidations recorded exactly as
the chain would emit them (the amounts the engine produced). Replaying the
recording from scratch must then match every liquidation; perturbing a rule
must break the match. Both are tested in `tests/test_replay.py`.
"""
from __future__ import annotations

import random
from typing import List, Tuple

from ..protocol.aave_v2 import AaveV2Pool, ReserveConfig, RateStrategy, AaveError, RATE_MODE_VARIABLE, RATE_MODE_STABLE, HEALTH_FACTOR_LIQUIDATION_THRESHOLD
from ..protocol.compound_v2 import CompoundV2, CToken, JumpRateModel, CompoundError
from ..protocol.fixedpoint import RAY, EXP_SCALE

E18, E6 = 10**18, 10**6


def aave_history(seed: int = 0, n_users: int = 25, steps: int = 60, step_seconds: int = 3600,
                 vol: float = 0.10, drift: float = -0.015) -> Tuple[List[dict], AaveV2Pool]:
    rng = random.Random(seed)
    t = 1_600_000_000
    pool = AaveV2Pool()
    pool.now = t
    events: List[dict] = []

    def rec(**kw):
        kw.update(protocol="aave_v2", timestamp=pool.now, block=(pool.now - 1_600_000_000) // 12)
        events.append(kw)

    strat_w = dict(optimal_utilization=65 * RAY // 100, base_variable_rate=0, variable_slope1=8 * RAY // 100,
                   variable_slope2=RAY, stable_slope1=10 * RAY // 100, stable_slope2=RAY, market_borrow_rate=3 * RAY // 100)
    strat_u = dict(optimal_utilization=90 * RAY // 100, base_variable_rate=0, variable_slope1=4 * RAY // 100,
                   variable_slope2=60 * RAY // 100, stable_slope1=2 * RAY // 100, stable_slope2=60 * RAY // 100,
                   market_borrow_rate=39 * RAY // 1000)
    pool.init_reserve("WETH", ReserveConfig(18, 8000, 8250, 10500, 1000), RateStrategy(**strat_w))
    pool.init_reserve("USDC", ReserveConfig(6, 8000, 8500, 10450, 1000, stable_borrowing_enabled=True), RateStrategy(**strat_u))
    rec(type="reserve_init", asset="WETH", decimals=18, ltv=8000, lt=8250, bonus=10500, reserve_factor=1000, strategy=strat_w)
    rec(type="reserve_init", asset="USDC", decimals=6, ltv=8000, lt=8500, bonus=10450, reserve_factor=1000,
        stable_borrowing_enabled=True, strategy=strat_u)
    eth_usd = 2000.0
    pool.set_price("WETH", E18); rec(type="price", asset="WETH", price=E18)
    usdc_price = int(E18 / eth_usd); pool.set_price("USDC", usdc_price); rec(type="price", asset="USDC", price=usdc_price)
    pool.deposit("lp", "USDC", 5_000_000 * E6); rec(type="deposit", user="lp", asset="USDC", amount=5_000_000 * E6)
    pool.deposit("lp", "WETH", 2_000 * E18); rec(type="deposit", user="lp", asset="WETH", amount=2_000 * E18)
    users = [f"u{i}" for i in range(n_users)]
    for u in users:
        amt = rng.randint(1, 40) * E18
        pool.deposit(u, "WETH", amt); rec(type="deposit", user=u, asset="WETH", amount=amt)
        frac = rng.uniform(0.3, 0.79)
        debt = int(amt / E18 * eth_usd * frac) * E6
        mode = RATE_MODE_STABLE if rng.random() < 0.2 else RATE_MODE_VARIABLE
        snap = pool.snapshot()
        try:
            pool.borrow(u, "USDC", debt, mode); rec(type="borrow", user=u, asset="USDC", amount=debt, rate_mode=mode)
        except (AaveError, ArithmeticError):
            pool.restore(snap)
    for step in range(steps):
        pool.now += step_seconds
        eth_usd *= float(__import__("math").exp(rng.gauss(drift, vol)))
        usdc_price = int(E18 / eth_usd); pool.set_price("USDC", usdc_price); rec(type="price", asset="USDC", price=usdc_price)
        if step == steps // 3:
            pool.configure_collateral("WETH", 7500, 8000, 10750)
            rec(type="param", asset="WETH", parameter="liquidation_threshold", new=8000)
            rec(type="param", asset="WETH", parameter="ltv", new=7500)
            rec(type="param", asset="WETH", parameter="liquidation_bonus", new=10750)
        if step % 7 == 3:
            pool.flashloan_premium("USDC", 900 * E6); rec(type="flashloan", asset="USDC", premium=900 * E6)
        for u in users:
            r = rng.random()
            snap = pool.snapshot()
            try:
                if r < 0.08:
                    amt = rng.randint(1, 3) * E18 // 2
                    pool.deposit(u, "WETH", amt); rec(type="deposit", user=u, asset="WETH", amount=amt)
                elif r < 0.14:
                    d = pool.reserves["USDC"].variable_debt_balance(u, pool.now)
                    if d > 0:
                        amt = max(1, d // 5)
                        pool.repay(u, "USDC", amt, RATE_MODE_VARIABLE); rec(type="repay", user=u, asset="USDC", amount=amt, rate_mode=RATE_MODE_VARIABLE)
                elif r < 0.18:
                    amt = rng.randint(100, 2000) * E6
                    pool.borrow(u, "USDC", amt); rec(type="borrow", user=u, asset="USDC", amount=amt, rate_mode=RATE_MODE_VARIABLE)
                elif r < 0.21:
                    amt = E18 // 4
                    pool.withdraw(u, "WETH", amt); rec(type="withdraw", user=u, asset="WETH", amount=amt)
            except (AaveError, ArithmeticError):
                pool.restore(snap)
        # greedy liquidator: everyone with HF < 1 gets the maximum liquidation
        for u in users:
            d = pool.user_account_data(u)
            if d.health_factor < HEALTH_FACTOR_LIQUIDATION_THRESHOLD and d.total_debt_eth > 0:
                err, actual, coll, _ = pool.preview_liquidation("WETH", "USDC", u, 2**255)
                if err is None and actual > 0:
                    res = pool.liquidation_call("liq", "WETH", "USDC", u, 2**255, receive_atoken=rng.random() < 0.3)
                    rec(type="liquidation_call", user=u, collateral_asset="WETH", debt_asset="USDC",
                        debt_to_cover=res.debt_to_liquidate, liquidated_collateral_amount=res.collateral_to_liquidate,
                        liquidator="liq", receive_atoken=res.receive_atoken)
    return events, pool


def compound_history(seed: int = 0, n_users: int = 25, steps: int = 60, blocks_per_step: int = 300,
                     vol: float = 0.10, drift: float = -0.015) -> Tuple[List[dict], CompoundV2]:
    rng = random.Random(seed)
    c = CompoundV2()
    c.block = 10_000_000
    events: List[dict] = []

    def rec(**kw):
        kw.update(protocol="compound_v2", block=c.block, timestamp=1_600_000_000 + (c.block - 10_000_000) * 13)
        events.append(kw)

    bpy = 2_102_400
    m_eth = dict(kind="jump_v2", base_rate_per_block=0, multiplier_per_block=(5 * 10**16) * EXP_SCALE // (bpy * 8 * 10**17),
                 jump_multiplier_per_block=(109 * 10**16) // bpy, kink=8 * 10**17)
    m_usdc = dict(kind="jump_v2", base_rate_per_block=0, multiplier_per_block=(4 * 10**16) * EXP_SCALE // (bpy * 8 * 10**17),
                  jump_multiplier_per_block=(109 * 10**16) // bpy, kink=8 * 10**17)
    c.list_market(CToken("cETH", 18, JumpRateModel(**{k: v for k, v in m_eth.items() if k != "kind"}), 2 * 10**26, 2 * 10**17))
    c.list_market(CToken("cUSDC", 6, JumpRateModel(**{k: v for k, v in m_usdc.items() if k != "kind"}), 2 * 10**14, 75 * 10**15))
    eth_usd = 2000.0
    c.set_price("cETH", int(eth_usd * E18)); c.set_price("cUSDC", 10**30)
    c.set_collateral_factor("cETH", 75 * 10**16); c.set_collateral_factor("cUSDC", 75 * 10**16)
    rec(type="market_init", symbol="cETH", decimals=18, initial_exchange_rate=2 * 10**26, reserve_factor=2 * 10**17,
        collateral_factor=75 * 10**16, price=int(eth_usd * E18), model=m_eth)
    rec(type="market_init", symbol="cUSDC", decimals=6, initial_exchange_rate=2 * 10**14, reserve_factor=75 * 10**15,
        collateral_factor=75 * 10**16, price=10**30, model=m_usdc)
    c.mint("lp", "cUSDC", 5_000_000 * E6); rec(type="mint", user="lp", symbol="cUSDC", amount=5_000_000 * E6)
    users = [f"u{i}" for i in range(n_users)]
    for u in users:
        amt = rng.randint(1, 40) * E18
        c.mint(u, "cETH", amt); rec(type="mint", user=u, symbol="cETH", amount=amt)
        c.enter_market(u, "cETH"); rec(type="enter_market", user=u, symbol="cETH")
        debt = int(amt / E18 * eth_usd * rng.uniform(0.3, 0.74)) * E6
        snap = c.snapshot()
        try:
            c.borrow(u, "cUSDC", debt); rec(type="borrow", user=u, symbol="cUSDC", amount=debt)
        except (CompoundError, ArithmeticError):
            c.restore(snap)
    for step in range(steps):
        c.block += blocks_per_step
        eth_usd *= float(__import__("math").exp(rng.gauss(drift, vol)))
        c.set_price("cETH", int(eth_usd * E18)); rec(type="price", symbol="cETH", price=int(eth_usd * E18))
        if step == steps // 3:
            c.set_collateral_factor("cETH", 70 * 10**16); rec(type="param", symbol="cETH", parameter="collateral_factor", new=70 * 10**16)
        if step % 5 == 2:
            m = c.markets["cUSDC"]; m.accrue_interest(c.block)
            rec(type="accrue", symbol="cUSDC", borrow_index=m.borrow_index, total_borrows=m.total_borrows)
        for u in users:
            r = rng.random()
            snap = c.snapshot()
            try:
                if r < 0.08:
                    amt = rng.randint(1, 3) * E18 // 2
                    c.mint(u, "cETH", amt); rec(type="mint", user=u, symbol="cETH", amount=amt)
                elif r < 0.14:
                    d = c.markets["cUSDC"].borrow_balance_stored(u)
                    if d > 0:
                        amt = max(1, d // 5)
                        c.repay(u, "cUSDC", amt); rec(type="repay", user=u, symbol="cUSDC", amount=amt)
                elif r < 0.18:
                    amt = rng.randint(100, 2000) * E6
                    c.borrow(u, "cUSDC", amt); rec(type="borrow", user=u, symbol="cUSDC", amount=amt)
                elif r < 0.21:
                    c.redeem(u, "cETH", redeem_tokens=5 * 10**8); rec(type="redeem", user=u, symbol="cETH", tokens=5 * 10**8)
            except (CompoundError, ArithmeticError):
                c.restore(snap)
        for u in users:
            liq = c.account_liquidity(u)
            if liq.shortfall > 0:
                bal = c.markets["cUSDC"].borrow_balance_stored(u)
                c.markets["cUSDC"].accrue_interest(c.block)
                bal = c.markets["cUSDC"].borrow_balance_stored(u)
                repay = bal * c.close_factor // EXP_SCALE
                err, actual, seize, _ = c.preview_liquidation(u, "cUSDC", "cETH", repay)
                if err is None and repay > 0:
                    actual, seize = c.liquidate("liq", u, "cUSDC", "cETH", repay)
                    rec(type="liquidate", liquidator="liq", borrower=u, borrowed="cUSDC", collateral="cETH",
                        repay_amount=actual, seize_tokens=seize)
    return events, c
