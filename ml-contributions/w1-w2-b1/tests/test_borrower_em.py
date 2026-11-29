"""BorrowerEM, the borrower layer fitted on its own (the real-data route of W2):
on the synthetic world it must recover the true types as JointTrainer does, and
its evaluation helpers must be consistent."""
import itertools

import numpy as np
import pytest
import torch

from wmcredit.agents.borrower_em import BorrowerEM, frequency_baseline, frequency_nll
from wmcredit.agents.train import TrainConfig
from wmcredit.data.synthetic_world import generate_training_regimes
from wmcredit.eval.action_panel import build_exogenous
from wmcredit.sim.simulator import ActionDataset


@pytest.fixture(scope="module")
def fitted():
    G = generate_training_regimes(n=150, T=700, seed=11)
    A = ActionDataset.concat([ActionDataset.from_logs(r["logs"], r["regime_id"]) for r in G["regimes"].values()])
    m = BorrowerEM(TrainConfig(gate_mode="sparse", em_rounds=8, epochs_per_round=2, lambda_inv=5.0, seed=1, restarts=2), x_dim=A.x.shape[1]).fit(A)
    return G["world"], m, A


def test_types_recovered(fitted):
    world, m, _ = fitted
    types, true = m.resp.argmax(1), world.borrower.types
    acc = max(np.mean(np.array(perm)[types] == true) for perm in itertools.permutations(range(3)))
    assert acc >= 0.9, acc


def test_beats_frequency_baseline_and_known_prior_helps(fitted):
    _, m, A = fitted
    p, ab = frequency_baseline(A)
    n_addr = int(A.address.max()) + 1
    nll_new = m.marginal_nll(A, m.prior(n_addr, None))
    nll_known = m.marginal_nll(A, m.prior(n_addr, np.arange(n_addr)))
    assert nll_new < frequency_nll(p, ab, A)
    assert nll_known <= nll_new + 1e-6


def test_action_probs_are_distributions(fitted):
    _, m, A = fitted
    sub = ActionDataset(A.z[:2000], A.x[:2000], A.action[:2000], A.frac[:2000], np.zeros(2000, int), A.t[:2000], A.regime[:2000])
    pr = m.action_probs(sub, m.prior(1))
    assert np.allclose(pr.sum(1), 1.0, atol=1e-5)
    seq = m.action_probs(sub, m.prior(1), sequential=True)
    assert np.allclose(seq.sum(1), 1.0, atol=1e-5)
    assert np.allclose(seq[0], pr[0], atol=1e-6)          # no earlier rows: the sequential posterior is the prior


def test_build_exogenous_shapes_and_values():
    days = np.array(["2021-01-01", "2021-01-02", "2021-01-03"])
    names, x = build_exogenous(days, np.array([100.0, 110.0, 99.0]), np.array([1.0, 0.99, np.nan]))
    assert names == ["vol_7d", "peg", "eth_ret", "congestion"]
    assert x.shape == (3, 4)
    assert np.isclose(x[1, 2], np.log(1.1))
    assert np.isclose(x[1, 1], -0.01) and x[2, 1] == 0.0
    assert np.all(x[:, 3] == 0.0)
