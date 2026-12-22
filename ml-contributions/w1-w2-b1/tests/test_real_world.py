"""Real chain data into simulator objects (wmcredit/data/real_world.py): the collapsed
world state keeps every position's health factor, and the adapters act."""
import os

import numpy as np
import pytest
import torch

import chain_fixtures as F
from wmcredit.agents.borrower import BorrowerPolicy
from wmcredit.agents.exogate import SparseGate
from wmcredit.data import real_world as RW
from wmcredit.eval.position_snapshots import aave_snapshot
from wmcredit.protocol import aave_chain as C
from wmcredit.protocol import fast

RATE_CURVE = {"aave_v2": {"optimal_u": 0.9, "base": 0.0, "slope1": 0.04, "slope2": 0.6, "reserve_factor": 0.1}}


def snapshot_of_fixture():
    """Three borrowers: healthy, liquidatable but solvent, insolvent (dropped by the collapse)."""
    w = F.LoggedAave()
    eth = 10**18
    lender, b1, b2, b3 = (F.addr(i) for i in (1, 2, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    w.set_price("WETH", eth); w.set_price("LINK", 10**16); w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 5_000_000 * eth)
    for b, amount, link in ((b1, 100_000, 0), (b2, 150_000, 2000), (b3, 158_000, 0)):
        w.deposit(b, "WETH", 100 * eth)
        if link:
            w.deposit(b, "LINK", link * eth)
        w.borrow(b, "DAI", amount * eth)
    w.mine(86_400 * 3)
    w.set_price("DAI", 64 * 10**13)
    w.mine(86_400)
    w.deposit(lender, "DAI", eth)
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    C.replay(w.rows, state)
    return aave_snapshot(state, w.rows[-1][C.BLOCK], w.rows[-1][C.TS])


def test_collapse_keeps_health_factors_and_debt():
    s = snapshot_of_fixture()
    eth_usd = 2000.0 if not np.isfinite(s.eth_usd) else s.eth_usd
    book = RW.world_state_from_snapshot(s, "aave_v2", eth_usd, eth_depth=50_000.0, utilization=0.8, ltv_by_asset=None, rate_curve=RATE_CURVE)
    st = book.state
    assert st.n == book.kept and book.kept > 0
    hf_model = fast.health_factor(st.collateral, st.debt, st.price, st.params.lt)
    # the true threshold-weighted health factor of the kept positions
    p = np.nan_to_num(s.price, nan=0.0)
    cv, dv, wcv = s.collateral @ p, s.debt @ p, s.collateral @ (p * s.lt)
    bad = set(s.flags.get("unpriced", [])) | set(s.flags.get("unsupported", []))
    keep = (dv >= RW.DUST_ETH) & (cv >= dv) & np.array([u not in bad for u in s.users])
    hf_true = wcv[keep] / dv[keep]
    assert np.allclose(hf_model, hf_true, rtol=1e-9)
    assert np.allclose(st.debt[:, 1], dv[keep] * eth_usd, rtol=1e-9)
    assert st.params.lt[0] == pytest.approx(book.lt_ref) and 0 < book.ltv_ref <= book.lt_ref
    assert abs(sum(book.debt_share_by_asset.values()) - 1.0) < 1e-9
    assert st.utilization() == pytest.approx(0.8)                                          # the stablecoin markets', not the whole protocol's
    assert st.dex.x == 50_000.0 and st.dex.price == pytest.approx(eth_usd)


def test_params_after_change_moves_the_reference_by_collateral_share():
    """A threshold change on one asset moves the collapsed threshold by that asset's share of the (threshold-weighted) collateral."""
    import pandas as pd
    s = snapshot_of_fixture()
    book = RW.world_state_from_snapshot(s, "aave_v2", 2000.0, 50_000.0, 0.8, None, RATE_CURVE)
    assert abs(sum(book.coll_share_by_asset.values()) - 1.0) < 1e-6
    asset = max(book.coll_share_by_asset, key=book.coll_share_by_asset.get)
    j = s.assets.index(asset)
    ch = pd.DataFrame([{"market": asset, "symbol": asset, "param_class": "liquidation_threshold", "old_pct": 100 * s.lt[j], "new_pct": 100 * s.lt[j] - 5.0}])
    p_new = RW.params_after_change(book, s, ch, "aave_v2", {})
    expected = book.lt_ref - 0.05 * book.coll_share_by_asset[asset]
    assert p_new.lt[0] == pytest.approx(expected) and p_new.ltv[0] <= p_new.lt[0]


def test_real_borrower_adapter_acts_and_tracks_history(tmp_path):
    pol = BorrowerPolicy(z_dim=12, x_dim=4, K=2, hidden=8)
    gate = SparseGate(4, mode="sparse"); gate.hard = True
    ck = {"borrower": pol.state_dict(), "gate": gate.state_dict(), "x_mean": np.zeros(4), "x_std": np.ones(4),
          "x_names": RW.BORROWER_X, "K": 2, "z_dim": 12, "history_features": ["a", "b", "c"], "gate_mode": "sparse"}
    path = tmp_path / "b.pt"; torch.save(ck, path)
    b = RW.RealBorrower(str(path))
    b.set_positions(["u1", "u2", "u3"], "2022-01-01")
    z = np.zeros((3, 9), np.float32); x = np.zeros(6)
    rng = np.random.default_rng(0)
    for _ in range(5):
        action, frac = b.act(z, x, rng)
        assert action.shape == (3,) and frac.shape == (3,) and set(np.unique(action)) <= set(range(5))
    assert (b.age == 5).all() and all((b.dsa == -1) | (b.dsa >= 0))


def test_daily_exogenous_layout(tmp_path):
    import pandas as pd
    days = [f"2021-08-{d:02d}" for d in range(1, 11)]
    px = pd.DataFrame([{"asset": a, "date": d, "close_usd": (3000.0 + i if a == "WETH" else 1.0001), "open_usd": 0, "high_usd": 0, "low_usd": 0,
                        "usd_volume": 1e9, "hours": 24, "source": "binance"} for i, d in enumerate(days) for a in ("WETH", "USDC")])
    (tmp_path / "prices").mkdir(); px.to_csv(tmp_path / "prices" / "daily.csv.gz", index=False, compression="gzip")
    gas = pd.DataFrame({"date": days, "base_fee_gwei_median": [np.nan] * 4 + [40.0] * 6, "gas_used_over_limit_mean": np.linspace(0.5, 0.9, 10)})
    gas.to_csv(tmp_path / "gas.csv", index=False)
    X, ex = RW.daily_exogenous(days, str(tmp_path / "prices"), str(tmp_path / "gas.csv"))
    assert X.shape == (10, 6) and list(ex["days"]) == days
    assert np.isfinite(X).all() and ex["gas_imputed"][:4].all() and not ex["gas_imputed"][4:].any()
    assert X[5, 0] == pytest.approx(np.log(40.0)) and abs(X[3, 1] - 0.0001) < 1e-9
    assert ex["ret"][1] == pytest.approx(np.log(3001 / 3000))


def test_collapse_splits_assets_by_class():
    """Stable collateral and debt go to the USD column, volatile ones to the ETH column, so a position's health factor
    moves with the ETH price only through its volatile legs; the health factor at the snapshot is unchanged."""
    s = snapshot_of_fixture()
    book = RW.world_state_from_snapshot(s, "aave_v2", 2000.0, 50_000.0, 0.8, None, RATE_CURVE)
    st = book.state
    assert book.asset_class == {"WETH": "volatile", "LINK": "volatile", "DAI": "stable"}
    assert st.debt[:, 0].sum() == 0.0 and st.collateral[:, 1].sum() == 0.0      # the fixture borrows DAI against WETH and LINK
    hf0 = fast.health_factor(st.collateral, st.debt, st.price, st.params.lt)
    p2 = st.price.copy(); p2[0] *= 0.5
    hf_half = fast.health_factor(st.collateral, st.debt, p2, st.params.lt)
    assert np.allclose(hf_half, hf0 * 0.5)                                       # all collateral volatile, all debt stable
    # a stable-collateral, stable-debt position and an ETH-collateral, ETH-debt loop have no ETH exposure
    coll = np.array([[0.0, 1000.0], [10.0, 0.0]]); debt = np.array([[0.0, 500.0], [6.0, 0.0]])
    lt = st.params.lt
    for px in (np.array([2000.0, 1.0]), np.array([500.0, 1.0])):
        hf = fast.health_factor(coll, debt, px, lt)
        assert hf[0] == pytest.approx(1000 * lt[1] / 500) and hf[1] == pytest.approx(10 * lt[0] / 6)
    assert RW.asset_class("cUSDC") == "stable" and RW.asset_class("cETH") == "volatile" and RW.asset_class("stETH") == "volatile"


def test_in_kind_liquidation_of_eth_debt_sells_nothing():
    """A position whose only debt is ETH is liquidated in kind: ETH debt falls by the close factor, ETH collateral by
    (1 + bonus) times that, and the pool is untouched."""
    from wmcredit.sim.amm import ConstantProductPool
    from wmcredit.sim.simulator import Simulator, WorldConfig, WorldState

    class AlwaysLiquidate:
        def profit_inputs(self, i, state, gas):
            raise AssertionError("the USD path must not be used for an ETH-debt position")

        def decide(self, net, gas, x, rng):
            return True

    class Idle:
        def act(self, *a, **k):
            return np.zeros(1, int), np.zeros(1)

    class NoArb:
        def act(self, gap, state, gas, x, rng):
            return 0.0

    class Flat:
        def sample(self, x, flow, rng):
            return -0.3                                                            # a 26% fall makes the loop liquidatable only if HF depends on ETH

    params = RW.rate_params("aave_v2", 0.8, 0.75, 0.05, RATE_CURVE)
    coll = np.array([[10.0, 0.0]]); debt = np.array([[8.5, 0.0]])                  # ETH debt against ETH collateral: HF 0.94, eligible
    dex = ConstantProductPool(1e5, 1e5 * 2000.0)
    st = WorldState(coll, debt, np.array([2000.0, 1.0]), 2000.0, dex, params, 1e9)
    sim = Simulator(WorldConfig(dt=1 / 365, dex_eth_reserve=1e5), Idle(), AlwaysLiquidate(), NoArb(), Flat(), gate=None)
    x0 = dex.x
    log = sim.step(st, np.zeros(6), np.random.default_rng(0))
    assert log.liquidated[0] and st.debt[0, 0] == pytest.approx(8.5 * 0.5) and st.collateral[0, 0] == pytest.approx(10 - 4.25 * 1.05)
    assert dex.x == x0                                                             # no forced sale
    assert log.liq_volume == pytest.approx(4.25 * st.price[0])


def test_compound_rate_curve_is_the_contract_curve():
    """The simulator evaluates one curve in Aave's form, whose second slope is the whole rise from the kink to full use."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from protocol_config import CONFIG
    p = RW.rate_params("compound_v2", 0.8, 0.75, 0.05, CONFIG["real"]["world_state"]["rate_curve"])
    u = np.linspace(0, 1, 21)
    borrow, supply = fast.aave_rates(u, p)
    b2, s2 = fast.compound_rates(u, 0.0, 0.05, 1.09, 0.8, 0.075)
    assert np.allclose(borrow, b2) and np.allclose(supply, s2)
