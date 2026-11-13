"""Simulator accounting and the transmitted price impact against the closed form."""
import math

import numpy as np
import pytest

from wmcredit.data.synthetic_world import make_true_world, build_book, aave_v2_params
from wmcredit.sim.simulator import Simulator, WorldConfig, WorldState
from wmcredit.sim.amm import ConstantProductPool
from wmcredit.agents.arbitrageur import TrueArbitrageur
from wmcredit.agents.price_process import TruePriceProcess
from wmcredit.agents.liquidator import TrueLiquidator
from wmcredit.world_model import WorldModel


class _NoBorrower:
    def act(self, z, x, rng):
        n = z.shape[0]
        return np.zeros(n, int), np.full(n, 0.5)


def _quiet_state(n=1, price=2000.0):
    cfg = WorldConfig()
    coll = np.zeros((n, 2)); debt = np.zeros((n, 2)); coll[:, 0] = 1.0
    dex = ConstantProductPool(cfg.dex_eth_reserve, cfg.dex_eth_reserve * price)
    return cfg, WorldState(coll, debt, np.array([price, 1.0]), price, dex, aave_v2_params(), 1e9)


def test_resolved_transmitted_impact_matches_closed_form():
    """A forced DEX sale of v, no exogenous noise: after arbitrage resolves the
    exchange has moved by k/(1+k) * phi_dex(v), k = psi (1-f)/(2-f), up to the
    arbitrageur's dead zone and the growth of the pool reserve."""
    cfg, state = _quiet_state()
    psi = 0.5
    price = TruePriceProcess(sigma0=0.0, psi=-psi, drift=0.0)
    arb = TrueArbitrageur(base=0.8, gas_sens=0.0, threshold=0.0005, noise=0.0)
    sim = Simulator(cfg, _NoBorrower(), TrueLiquidator(), arb, price, gate=None)
    v = 0.05 * state.dex.x
    g = state.dex.log_impact_of_sale(v)
    state.dex.sell(v)
    p0 = state.cex_price
    X = np.zeros((60, 6)); X[:, 0] = 4.0
    sim.run(state, X, np.random.default_rng(0))
    moved = -math.log(state.cex_price / p0)
    f = state.dex.fee
    k = psi * (1 - f) / (2 - f)
    predicted = k / (1 + k) * g
    assert abs(moved - predicted) / predicted < 0.15
    # and the stated L_phi is the slope of the model's phi at zero
    wm = WorldModel(cfg, _NoBorrower(), TrueLiquidator(), arb, price, None)
    phi, L = wm.transmitted_impact(state)
    assert abs(phi(1e-6) / 1e-6 - L) / L < 1e-3          # phi'(0) = coef (2-f)/X = L
    kx = psi * (1 - f) * state.dex.x / ((2 - f) * cfg.dex_eth_reserve)   # k at the current reserve
    assert abs(L - psi * (1 - f) / (cfg.dex_eth_reserve * (1 + kx))) < 1e-12


def test_pool_cash_accounting():
    """Interest accrual leaves pool cash unchanged; a write-off haircuts supply."""
    world, state = make_true_world(50, seed=3)
    cfg = world.cfg
    sim = world.simulator()
    cash0 = state.lp_supply - state.debt[:, 1].sum()
    X = np.zeros((1, 6)); X[:, 0] = 4.0
    # freeze prices and agents: no borrower actions, no liquidations
    sim.borrower = _NoBorrower()
    sim.price_process = TruePriceProcess(sigma0=0.0, psi=0.0)
    sim.step(state, X[0], np.random.default_rng(0))
    cash1 = state.lp_supply - state.debt[:, 1].sum()
    assert abs(cash1 - cash0) < 1e-6 * cash0
    # a crash that leaves positions underwater: bad debt is socialised, cash does not grow
    state.cex_price *= 0.3
    sim.price_process = TruePriceProcess(sigma0=0.0, psi=0.0)
    sim.liquidator = type("NoLiq", (), {"profit_inputs": lambda s, i, st, g: (0.0, 0.0), "decide": lambda s, *a: False})()
    cash_before = state.lp_supply - state.debt[:, 1].sum()
    bad_before = state.bad_debt
    # positions that will be underwater at the new price: their collateral is
    # recovered as cash, the shortfall is socialised (haircut on supply)
    cv = state.collateral[:, 0] * state.cex_price
    dv = state.debt[:, 1]
    recovered = cv[dv > cv].sum()
    lg = sim.step(state, X[0], np.random.default_rng(0))
    assert state.bad_debt > bad_before
    cash_after = state.lp_supply - state.debt[:, 1].sum()
    assert 0 <= cash_after - cash_before <= recovered * 1.01 + 1.0
    assert cash_after - cash_before < (state.bad_debt - bad_before) + recovered + 1.0   # the loss itself is not cash
    assert lg.total_debt == pytest.approx(state.debt[:, 1].sum() * state.price[1])
