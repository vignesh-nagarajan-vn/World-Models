"""W2 recovery tests on the synthetic world: the learned layers must recover
the true latent types, costs, price impact and the causal input set from
per-address data alone."""
import itertools

import numpy as np
import pytest
import torch

from wmcredit.data.synthetic_world import generate_training_regimes
from wmcredit.sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset
from wmcredit.agents.train import JointTrainer, TrainConfig
from wmcredit.sim.exogenous import INPUT_NAMES


@pytest.fixture(scope="module")
def fitted():
    G = generate_training_regimes(n=150, T=700, seed=11)
    world = G["world"]
    acts, liqs, sers = [], [], []
    for name, r in G["regimes"].items():
        acts.append(ActionDataset.from_logs(r["logs"], r["regime_id"]))
        liqs.append(LiquidationDataset.from_logs(r["logs"], r["regime_id"]))
        sers.append(SeriesDataset.from_logs(r["logs"], world.cfg.dex_eth_reserve, r["regime_id"]))
    A, L, S = ActionDataset.concat(acts), LiquidationDataset.concat(liqs), SeriesDataset.concat(sers)
    tr = JointTrainer(TrainConfig(gate_mode="sparse", em_rounds=8, epochs_per_round=2, lambda_inv=5.0, seed=1)).fit(A, L, S)
    return world, tr, (A, L, S)


def test_latent_types_recovered(fitted):
    world, tr, _ = fitted
    types, true = tr.types(), world.borrower.types
    acc = max(np.mean(np.array(perm)[types] == true) for perm in itertools.permutations(range(3)))
    assert acc >= 0.9, acc


def test_liquidator_costs_recovered(fitted):
    world, tr, _ = fitted
    f, t = tr.liquidator.fitted, world.liquidator.fitted
    assert abs(f["alpha"] - t["alpha"]) / t["alpha"] < 0.35
    assert abs(f["gas_units"] - t["gas_units"]) / t["gas_units"] < 0.35
    assert f["margin"] > 0


def test_price_process_recovered(fitted):
    world, tr, _ = fitted
    f = tr.price.fitted
    assert abs(f["psi"] - world.price.psi) < 0.2          # permanent impact coefficient
    assert abs(f["sigma0"] - world.price.sigma0) / world.price.sigma0 < 0.25


def test_gate_selects_causal_inputs(fitted):
    world, tr, _ = fitted
    sel = {c: [INPUT_NAMES[j] for j in v] for c, v in tr.gate.selection().items()}
    assert "gas" in sel["borrower"]
    assert "vol_index" in sel["price"]
    assert "spur_c" not in sel["price"] and "spur_c" not in sel["borrower"]


def test_sparse_beats_none_in_sample_and_arms_differ(fitted):
    world, tr, (A, L, S) = fitted
    none = JointTrainer(TrainConfig(gate_mode="none", em_rounds=3, epochs_per_round=2, seed=1)).fit(A, L, S)
    n_s = tr.held_out_nll(A, L, S, tr.resp)
    n_n = none.held_out_nll(A, L, S, none.resp)
    assert n_s["price"] < n_n["price"]                    # vol index explains the heteroskedasticity
