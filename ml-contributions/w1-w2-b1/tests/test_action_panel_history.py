"""The 2026-12-06 fields of the action panel (collateral asset, history) and the
exchange-depth slope: checked against a hand-built Aave history."""
import os
import sys

import numpy as np
import pytest

import chain_fixtures as F
from wmcredit.eval.action_panel import ActionPanel
from wmcredit.eval import exchange_depth as XD
from wmcredit.eval.estimators import estimate_L_phi
from wmcredit.protocol import aave_chain as C

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))


def history_world():
    """Two borrowers: b1 deposits WETH and borrows DAI, tops up on day 4 and repays on day 9;
    b2 holds WETH and LINK collateral, LINK the larger, and never acts."""
    w = F.LoggedAave()
    eth = 10**18
    lender, b1, b2 = (F.addr(i) for i in (1, 2, 3))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.set_price("WETH", eth); w.set_price("LINK", 10**16); w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 1_000_000 * eth)
    w.deposit(b1, "WETH", 100 * eth); w.borrow(b1, "DAI", 50_000 * eth)
    w.deposit(b2, "WETH", 10 * eth); w.deposit(b2, "LINK", 5_000 * eth); w.borrow(b2, "DAI", 20_000 * eth)
    w.mine(86_400 * 3)
    w.deposit(b1, "WETH", 20 * eth)                  # day 4 (relative to the first day)
    w.mine(86_400 * 5)
    w.repay(b1, "DAI", 10_000 * eth)                 # day 9
    w.mine(86_400 * 4)
    w.deposit(lender, "DAI", eth)
    return w, b1, b2


def panel_arrays(w):
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    panel = ActionPanel(state, "aave_v2")
    C.replay(w.rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    return panel.arrays()


def test_collateral_asset_fields():
    w, b1, b2 = history_world()
    a = panel_arrays(w)
    users = list(a["users"]); assets = list(a["assets"])
    i1, i2 = users.index(b1), users.index(b2)
    r1 = a["user"] == i1; r2 = a["user"] == i2
    assert assets[int(a["coll_asset"][r1][0])] == "WETH" and a["coll_amount"][r1][0] == pytest.approx(100.0)
    assert a["coll_share"][r1][0] == pytest.approx(1.0) and a["n_coll_assets"][r1][0] == 1
    # b2: 10 ETH of WETH against 5,000 LINK at 0.01 ETH = 50 ETH, so LINK is the larger
    assert assets[int(a["coll_asset"][r2][0])] == "LINK" and a["coll_amount"][r2][0] == pytest.approx(5000.0)
    assert a["coll_share"][r2][0] == pytest.approx(50 / 60) and a["n_coll_assets"][r2][0] == 2
    # after the top-up b1 holds 120 WETH
    assert a["coll_amount"][r1][-1] == pytest.approx(120.0)


def test_history_fields_follow_the_actions():
    w, b1, b2 = history_world()
    a = panel_arrays(w)
    users = list(a["users"])
    i1, i2 = users.index(b1), users.index(b2)
    r1 = np.where(a["user"] == i1)[0]; r2 = np.where(a["user"] == i2)[0]
    rows1 = sorted(r1, key=lambda r: a["day"][r])
    dsa = a["days_since_action"][rows1]; act = a["action"][rows1]; age = a["age_days"][rows1]
    # before any action the history is unknown (-1); the day after an action it is 0 wait: the row for
    # day t carries day t+1's action, so the first row after the top-up row has days_since_action 0
    first_act = int(np.argmax(act > 0))
    assert act[first_act] == 1 and all(d == -1 for d in dsa[: first_act + 1])
    assert dsa[first_act + 1] == 0 and dsa[first_act + 2] == 1
    second_act = first_act + 1 + int(np.argmax(act[first_act + 1:] > 0))
    assert act[second_act] == 2 and dsa[second_act] == second_act - first_act - 1
    assert dsa[second_act + 1] == 0
    assert list(age) == list(range(len(rows1)))
    # b2 never acts: unknown history throughout, age counting from its first row
    assert all(a["days_since_action"][r2] == -1) and sorted(a["age_days"][r2]) == list(range(len(r2)))


def test_history_features_encoding():
    from run_w2_borrower_real import history_features, HIST_NAMES
    a = {"days_since_action": np.array([-1, 0, 4], np.int16), "age_days": np.array([0, 3, 10], np.int16)}
    f = history_features(a)
    assert f.shape == (3, 3) and len(HIST_NAMES) == 3
    assert f[0].tolist() == [0.0, 1.0, 0.0]
    assert f[1, 0] == 0.0 and f[1, 1] == 0.0 and f[2, 0] == pytest.approx(np.log1p(4)) and f[2, 2] == pytest.approx(np.log1p(10))


def test_transmitted_slope_matches_p2_with_x0_cancelled():
    lam, X, f = 2.5e-6, 30_000.0, 0.003
    s = XD.transmitted_slope(lam, X, f)
    for X0 in (10_000.0, 30_000.0, 90_000.0):
        e = estimate_L_phi(lam * X0, 0.0, X, X0, f)          # psi = lambda * X0
        assert e["L_phi"] == pytest.approx(s["L_phi"], rel=1e-12) and e["k"] == pytest.approx(s["k"], rel=1e-12)
    assert s["L_phi"] < lam and s["L_dex"] == pytest.approx((2 - f) / X)


def test_net_flows_cover_every_action_of_the_day():
    """A day that withdraws collateral and repays debt records both legs, signed; the action is the larger one."""
    w = F.LoggedAave()
    eth = 10**18
    lender, b1 = F.addr(1), F.addr(2)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.set_price("WETH", eth); w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 1_000_000 * eth)
    w.deposit(b1, "WETH", 100 * eth); w.borrow(b1, "DAI", 50_000 * eth)
    w.mine(86_400 * 3)
    w.repay(b1, "DAI", 10_000 * eth); w.withdraw(b1, "WETH", 20 * eth)
    w.mine(86_400 * 2)
    w.deposit(lender, "DAI", eth)
    a = panel_arrays(w)
    acted = np.flatnonzero(a["action"] > 0)
    assert len(acted) == 1 and a["n_kinds"][acted[0]] == 2
    assert a["action"][acted[0]] == 4                                       # 20 WETH against 5 ETH of DAI
    assert a["net_coll"][acted[0]] == pytest.approx(-0.2, abs=1e-3)
    assert a["net_debt"][acted[0]] == pytest.approx(-0.2, abs=1e-3)
    assert (a["net_coll"][a["action"] == 0] == 0).all() and (a["net_debt"][a["action"] == 0] == 0).all()
