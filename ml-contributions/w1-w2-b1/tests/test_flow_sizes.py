"""Net daily flows as action sizes, and the address lookup of the training posterior."""
import numpy as np
import pytest
import torch

from wmcredit.agents.borrower import BorrowerPolicy
from wmcredit.agents.exogate import SparseGate
from wmcredit.agents.flow_sizes import FlowSizes, K_NEAREST, apply_flows, group_of, limit_scale
from wmcredit.data import real_world as RW
from wmcredit.protocol import fast
from wmcredit.sim.amm import ConstantProductPool
from wmcredit.sim.simulator import WorldState


def state(coll, debt, lt=0.8, ltv=0.75, supply=1e9, price=2000.0):
    p = fast.MarketParams(["ETH", "USD"], lt=np.array([lt, lt]), ltv=np.array([ltv, ltv]), bonus=np.array([0.05, 0.05]))
    return WorldState(np.array(coll, float), np.array(debt, float), np.array([price, 1.0]), price, ConstantProductPool(5e4, 1e8, 0.003), p, supply)


def constant(nc, nd):
    n = K_NEAREST
    a = np.repeat([1, 2, 3, 4], n)
    return FlowSizes.fit(a, np.full(4 * n, 5e4), np.full(4 * n, 0.2), np.full(4 * n, nc), np.full(4 * n, nd))


def test_draws_come_from_the_group_and_thin_groups_pool():
    n = K_NEAREST
    a = np.full(2 * n + 5, 2)
    usd = np.r_[np.full(n, 1e4), np.full(n, 5e5), np.full(5, 5e7)]
    nd = np.r_[np.full(n, -0.1), np.full(n, -0.2), np.full(5, -0.9)]
    s = FlowSizes.fit(a, usd, np.full(len(a), 0.2), np.zeros(len(a)), nd)
    rng = np.random.default_rng(0)
    assert np.allclose(s.draw(np.full(200, 2), np.full(200, 1e4), np.full(200, 0.2), rng)[:, 1], -0.1)
    assert np.allclose(s.draw(np.full(200, 2), np.full(200, 5e5), np.full(200, 0.2), rng)[:, 1], -0.2)
    assert s.count[group_of([2], [1e4])[0]] == n and s.count[group_of([2], [5e7])[0]] == 2 * n + 5
    assert (s.draw(np.array([3]), np.array([1e4]), np.array([0.2]), rng) == 0).all()          # no training row of that action


def test_draws_are_near_in_health_factor():
    n = 1000
    lhf = np.linspace(0, 3, n)
    s = FlowSizes.fit(np.full(n, 4), np.full(n, 1e4), lhf, -lhf / 4, np.zeros(n))
    got = s.draw(np.full(500, 4), np.full(500, 1e4), np.full(500, 0.7), np.random.default_rng(0))[:, 0]
    assert np.abs(got + 0.7 / 4).max() < K_NEAREST * 3 / n / 4 and len(np.unique(got)) > K_NEAREST / 2


def test_withdrawal_with_its_repayment_keeps_the_health_factor():
    st = state([[10, 0], [10, 0]], [[0, 8000.0], [0, 8000.0]])
    hf0 = fast.health_factor(st.collateral, st.debt, st.price, st.params.lt).copy()
    apply_flows(st, np.array([4, 0]), constant(-0.3, -0.3), np.random.default_rng(0))
    hf = fast.health_factor(st.collateral, st.debt, st.price, st.params.lt)
    assert st.collateral[0, 0] == pytest.approx(7.0) and st.debt[0, 1] == pytest.approx(5600.0)
    assert hf[0] == pytest.approx(hf0[0]) and hf[1] == hf0[1]


def test_flow_stops_at_the_ltv_limit_and_never_cuts_a_repayment():
    st = state([[10, 0]], [[0, 14000.0]])                                                   # capacity 15,000
    apply_flows(st, np.array([3]), constant(0.0, 0.5), np.random.default_rng(0))
    assert st.debt[0, 1] == pytest.approx(15000.0)
    assert limit_scale(np.array([100.0]), np.array([80.0]), np.array([0.0]), np.array([-0.5]))[0] == 1.0
    assert limit_scale(np.array([100.0]), np.array([80.0]), np.array([0.0]), np.array([0.5]))[0] == 0.0


def test_new_debt_is_rationed_to_pool_cash():
    st = state([[10, 0], [10, 0]], [[0, 1000.0], [0, 1000.0]], supply=2100.0)
    apply_flows(st, np.array([3, 3]), constant(0.0, 1.0), np.random.default_rng(0))
    assert st.debt[:, 1].sum() == pytest.approx(2100.0)


def test_training_posterior_is_found_by_address(tmp_path):
    """The checkpoint stores panel indices; a known address must get its own posterior, not the mixing weights."""
    pol = BorrowerPolicy(z_dim=12, x_dim=4, K=3, hidden=8)
    gate = SparseGate(4, mode="sparse"); gate.hard = True
    users = np.array(["0xa", "0xb", "0xc", "0xd"])
    resp = np.array([[0, 0, 1.0], [0, 1.0, 0]])                                             # rows for panel users 3 and 1
    torch.save({"borrower": pol.state_dict(), "gate": gate.state_dict(), "x_mean": np.zeros(4), "x_std": np.ones(4), "x_names": RW.BORROWER_X,
                "K": 3, "z_dim": 12, "history_features": ["a", "b", "c"], "gate_mode": "sparse", "resp": resp,
                "train_users": np.array([3, 1], np.int32)}, tmp_path / "b.pt")
    np.savez(tmp_path / "p.npz", users=users, days=np.array(["2021-01-01", "2021-01-02"]), user=np.array([0, 1, 2, 3]), day=np.zeros(4, int),
             days_since_action=np.array([-1, 0, 4, 2]), age_days=np.array([1, 1, 5, 9]))
    for seed in range(5):
        b = RW.RealBorrower(str(tmp_path / "b.pt"), str(tmp_path / "p.npz"), seed=seed)
        b.set_positions(["0xd", "0xb"] * 10, "2021-01-02")
        assert (b.types == np.array([2, 1] * 10)).all()
    assert RW.training_index(np.array([3, 1]), users) == {"0xd": 0, "0xb": 1}
    with pytest.raises(ValueError):
        RW.training_index(np.array([9]), users)


def test_closing_a_position_leaves_no_dust():
    n = K_NEAREST
    s = FlowSizes.fit(np.full(n, 4), np.full(n, 5e4), np.full(n, 0.2), np.full(n, -1.0), np.full(n, -0.999), closed=np.ones(n, bool))
    st = state([[10, 0]], [[0, 8000.0]])
    apply_flows(st, np.array([4]), s, np.random.default_rng(0))
    assert st.debt.sum() == 0.0
