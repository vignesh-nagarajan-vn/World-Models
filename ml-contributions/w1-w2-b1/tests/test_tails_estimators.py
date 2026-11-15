"""Tail statistics and the M1 input estimators (item 6): each estimator is
checked on a case where the truth is known."""
import math

import numpy as np
import pytest

from wmcredit.eval.tails import (CascadeDefinition, cascade_table, cvar_ci, cvar_level, hill_ci, hill_curve,
                                 hill_stability, ks_upper_test, tail_report)
from wmcredit.eval.estimators import (estimate_K, estimate_L_phi, estimate_L_phi_direct, estimate_psi,
                                      lambda_hat_ci, estimate_m1_inputs)
from wmcredit.eval.cascades import cluster_cascades, cascade_counts, lambda_hat
from wmcredit.eval.metrics import hill, cvar, ks_upper


def pareto(alpha, n, rng):
    return (1.0 - rng.random(n)) ** (-1.0 / alpha)


# ---- cascade definition ---------------------------------------------------------
def test_cascade_definition_matches_existing_clustering():
    rng = np.random.default_rng(0)
    t = np.sort(rng.choice(2000, 300, replace=False)).astype(float)
    ev = np.stack([t, rng.lognormal(8, 1, 300)], 1)
    for gap in (1, 6, 20):
        d = CascadeDefinition(gap)
        assert np.allclose(d.sizes(ev), cluster_cascades(ev, gap))
        assert np.array_equal(d.table(ev)[:, 2], cascade_counts(ev, gap))
        assert np.isclose(d.sizes(ev).sum(), ev[:, 1].sum())


def test_cascade_definition_by_hand():
    ev = np.array([[1, 10.0], [3, 5.0], [10, 1.0], [30, 2.0], [31, 3.0]])
    tab = cascade_table(ev, quiet_gap=6)
    assert tab.tolist() == [[1, 3, 2, 15.0], [10, 10, 1, 1.0], [30, 31, 2, 5.0]]
    assert CascadeDefinition(6, min_events=2).sizes(ev).tolist() == [15.0, 5.0]
    assert CascadeDefinition(6, min_volume=4.0).sizes(ev).tolist() == [15.0, 5.0]
    assert CascadeDefinition(7).sizes(ev).tolist() == [16.0, 5.0]          # gap of exactly 7 joins the first two
    assert CascadeDefinition(6).durations(ev).tolist() == [3, 1, 2]
    assert cascade_table(np.zeros((0, 2))).shape == (0, 4)


# ---- Hill -------------------------------------------------------------------------
def test_hill_ci_point_equals_metrics_and_covers_truth():
    rng = np.random.default_rng(1)
    alpha, cover_a, cover_b, reps = 1.5, 0, 0, 120
    for r in range(reps):
        x = pareto(alpha, 600, rng)
        h = hill_ci(x, B=120, seed=r)
        assert h["alpha"] == hill(x)
        cover_a += h["asymptotic"][0] <= alpha <= h["asymptotic"][1]
        cover_b += h["bootstrap"][0] <= alpha <= h["bootstrap"][1]
    assert cover_a / reps > 0.88 and cover_b / reps > 0.85


def test_hill_small_sample_and_stability():
    assert math.isnan(hill_ci(np.array([1.0, 2.0, 3.0]))["alpha"])
    rng = np.random.default_rng(2)
    x = pareto(2.0, 4000, rng)
    c = hill_curve(x, np.array([50, 100, 200, 400]))
    assert c.shape == (4, 2) and np.all(np.abs(c[:, 1] - 2.0) < 0.5)
    assert hill_stability(x) < 0.5
    # a light-tailed sample has no stable index: the estimate climbs as k shrinks
    assert hill_stability(np.abs(rng.standard_normal(4000)) + 1.0) > hill_stability(x)


# ---- CVaR -------------------------------------------------------------------------
def test_cvar_ci_and_level():
    rng = np.random.default_rng(3)
    x = pareto(3.0, 5000, rng)
    c = cvar_ci(x, 0.95, B=200)
    true = (1 - 0.95) ** (-1 / 3.0) * 3.0 / 2.0            # alpha / (alpha - 1) x VaR for a Pareto
    assert c["cvar"] == cvar(x, 0.95)
    assert c["bootstrap"][0] <= c["cvar"] <= c["bootstrap"][1]
    assert c["bootstrap"][0] < true < c["bootstrap"][1]
    assert cvar_level(2000) == 0.99 and math.isclose(cvar_level(100), 0.90) and cvar_level(5) == 0.0


# ---- upper-tail KS test -------------------------------------------------------------
def test_ks_upper_test_size_and_power():
    rng = np.random.default_rng(4)
    rej_null = rej_shape = rej_either_null = rej_either_light = 0
    reps = 60
    for r in range(reps):
        a, b = pareto(1.5, 800, rng), pareto(1.5, 800, rng)
        t = ks_upper_test(a, b, n_perm=199, seed=r)
        assert math.isclose(t["ks"], ks_upper(a, b, 0.9))
        rej_null += t["p"] <= 0.05
        rej_either_null += (t["p"] <= 0.025) or (t["exceed_p"] <= 0.025)
        # a different tail shape with the same exceedance rate: the shape test sees it
        c = pareto(1.5, 800, rng)
        thr = np.quantile(c, 0.9)
        c = np.where(c >= thr, thr * (c / thr) ** 0.3, c)             # tail index 1.5 -> 5 above the 90% point
        rej_shape += ks_upper_test(a, c, n_perm=199, seed=r)["p"] <= 0.05
        # a model whose whole tail is too light rarely exceeds: the exceedance test sees it
        d = ks_upper_test(a, pareto(4.0, 800, rng), n_perm=199, seed=r)
        rej_either_light += (d["p"] <= 0.025) or (d["exceed_p"] <= 0.025)
    assert rej_null / reps <= 0.15            # nominal 0.05
    assert rej_either_null / reps <= 0.15
    assert rej_shape / reps >= 0.8
    assert rej_either_light / reps >= 0.95


def test_ks_upper_test_degenerate():
    t = ks_upper_test(np.ones(50), np.array([]))
    assert math.isnan(t["p"])
    t = ks_upper_test(np.arange(100.0), np.zeros(100))            # b never reaches the pooled tail
    assert math.isnan(t["p"]) and t["n_tail_b"] == 0 and t["exceed_p"] < 0.01


def test_tail_report_agrees_with_tail_table():
    from wmcredit.eval.metrics import tail_table
    rng = np.random.default_rng(5)
    real, model = pareto(1.4, 300, rng) * 1e4, pareto(2.5, 400, rng) * 1e4
    rep = tail_report(model, real, B=100)
    tab = tail_table(model, real)
    assert math.isclose(rep["hill_model"]["alpha"], tab["hill_model"]) and math.isclose(rep["hill_real"]["alpha"], tab["hill_real"])
    assert math.isclose(rep["cvar_model"]["cvar"], tab["cvar_model"]) and math.isclose(rep["cvar_level"], tab["cvar_level"])
    assert math.isclose(rep["ks"]["ks"], tab["ks_upper"]) and math.isclose(rep["jump_freq_model"], tab["jump_freq_model"])
    assert rep["tail_rejects"]
    empty = tail_report(np.zeros(0), real, B=50)
    assert empty["n_model"] == 0 and not empty["ks_rejects"]


# ---- psi, L_phi, K ---------------------------------------------------------------------
def test_estimate_psi_recovers_truth_with_heteroskedastic_noise():
    rng = np.random.default_rng(6)
    cover, reps = 0, 150
    for _ in range(reps):
        T = 1500
        flow = np.where(rng.random(T) < 0.15, rng.normal(0, 0.01, T), 0.0)
        ls = np.log(0.012) + 0.5 * rng.standard_normal(T)
        ret = 0.0002 - 0.5 * flow + np.exp(ls) * rng.standard_normal(T)
        e = estimate_psi(ret, flow)
        cover += e["ci"][0] <= -0.5 <= e["ci"][1]
        ew = estimate_psi(ret, flow, log_sigma=ls)
        assert ew["se"] < e["se"] * 1.05                     # weighting by the true variance does not hurt
    assert cover / reps > 0.88


def test_estimate_L_phi_matches_world_model_formula():
    from wmcredit.data.synthetic_world import make_true_world
    from wmcredit.world_model import WorldModel
    world, state = make_true_world(40, 0)
    wm = WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    state.dex.x *= 0.8                                       # the reserve has drifted from the fitted one
    L_ref = wm.transmitted_impact(state)[1]
    e = estimate_L_phi(world.price.psi, 0.05, state.dex.x, world.cfg.dex_eth_reserve, state.dex.fee)
    assert math.isclose(e["L_phi"], L_ref, rel_tol=1e-12)
    assert e["ci"][0] < e["L_phi"] < e["ci"][1]
    # delta-method se against a finite difference
    d = 1e-6
    fd = (estimate_L_phi(0.5 + d, 0, state.dex.x, 20000.0, 0.003)["L_phi"] - estimate_L_phi(0.5 - d, 0, state.dex.x, 20000.0, 0.003)["L_phi"]) / (2 * d)
    assert math.isclose(e["se"], fd * 0.05, rel_tol=1e-5)
    # zero impact gives zero slope, and the sign of psi does not matter
    assert estimate_L_phi(0.0, 0.0, 1e4, 1e4, 0.003)["L_phi"] == 0.0
    assert estimate_L_phi(-0.5, 0.0, 1e4, 1e4, 0.003)["L_phi"] == estimate_L_phi(0.5, 0.0, 1e4, 1e4, 0.003)["L_phi"]


def test_estimate_K_diagonal_only():
    K = estimate_K([{"name": "ETH", "psi": 0.5, "psi_se": 0.05, "X": 2e4, "X0": 2e4, "f": 0.003},
                    {"name": "WBTC", "psi": 0.3, "psi_se": 0.02, "X": 1e3, "X0": 1e3, "f": 0.003}])
    assert K["K"][0, 0] == estimate_L_phi(0.5, 0.05, 2e4, 2e4, 0.003)["L_phi"]
    assert np.isnan(K["K"][0, 1]) and np.isnan(K["K"][1, 0])
    assert K["not_estimated"] == [("ETH", "WBTC"), ("WBTC", "ETH")]
    assert K["lo"][1, 1] < K["K"][1, 1] < K["hi"][1, 1]


def test_estimate_L_phi_direct_on_a_linear_impact_series():
    rng = np.random.default_rng(7)
    T, L, H = 6000, 2e-5, 4
    sold = np.where(rng.random(T) < 0.05, rng.lognormal(4, 0.7, T), 0.0)
    ret = 0.004 * rng.standard_normal(T)
    for lag in range(1, H + 1):                              # the impact arrives over the next H steps
        ret[lag:] -= (L / H) * sold[:-lag]
    e = estimate_L_phi_direct(sold, ret, horizon=H)
    assert e["ci"][0] < L < e["ci"][1] and abs(e["L_phi"] - L) < 0.5 * L
    assert math.isnan(estimate_L_phi_direct(sold[:3], ret[:3], horizon=6)["L_phi"])


# ---- lambda-hat ---------------------------------------------------------------------
def test_lambda_hat_ci_on_a_gaussian_book():
    rng = np.random.default_rng(8)
    n, s, h, L = 3000, 0.10, 0.02, 1e-4
    m = np.stack([rng.normal(0.3, s, n), np.ones(n)], 1)
    truth = L * n / (math.sqrt(2 * math.pi) * math.sqrt(s * s + h * h))     # peak of the smoothed density
    r = lambda_hat_ci(m, L, 0.0, 0.6, h, L_phi_se=0.0, B=200, seed=0)
    assert r["lambda_hat"] == lambda_hat(m, L, 0.0, 0.6, h)
    assert abs(r["lambda_hat"] - truth) / truth < 0.08
    assert r["ci"][0] < r["lambda_hat"] * 1.02 and r["ci"][1] > r["lambda_hat"] * 0.98
    assert r["by_bandwidth"]["h/2"] >= r["by_bandwidth"]["h"] >= r["by_bandwidth"]["2h"]
    # uncertainty in L_phi widens the interval
    r2 = lambda_hat_ci(m, L, 0.0, 0.6, h, L_phi_se=0.2 * L, B=200, seed=0)
    assert (r2["ci"][1] - r2["ci"][0]) > 1.5 * (r["ci"][1] - r["ci"][0])
    # a smaller book gives a wider relative interval
    r3 = lambda_hat_ci(m[:300], L * 10, 0.0, 0.6, h, B=200, seed=0)
    assert (r3["ci"][1] - r3["ci"][0]) / r3["lambda_hat"] > (r["ci"][1] - r["ci"][0]) / r["lambda_hat"]
    assert lambda_hat_ci(np.zeros((0, 2)), L, 0, 1)["lambda_hat"] == 0.0


def test_estimate_m1_inputs_on_the_synthetic_world():
    """From schema objects only: psi from the series, the map from the state.
    The interval for psi must cover the true -0.5 and L_phi the true slope."""
    from wmcredit.data.synthetic_world import make_true_world, build_book, world_in_regime
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    from wmcredit.sim.simulator import SeriesDataset
    from wmcredit.world_model import WorldModel
    world, _ = make_true_world(60, 0)
    st = build_book(60, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    X = sample_inputs(DEFAULT_REGIMES["crisis"], 900, rng)
    logs = world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator().run(st, X, rng)
    ser = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve)
    st2 = build_book(60, np.random.default_rng(3))
    out = estimate_m1_inputs(ser, st2, world.cfg.dex_eth_reserve, 0.0, 0.4, B=100)
    assert out["psi"]["n_nonzero_flow"] > 20
    assert out["psi"]["ci"][0] < world.price.psi < out["psi"]["ci"][1]
    wm = WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    L_true = wm.transmitted_impact(st2)[1]
    assert out["L_phi"]["ci"][0] < L_true < out["L_phi"]["ci"][1]
    assert out["lambda"]["ci"][0] <= out["lambda"]["lambda_hat"] * 1.5 and out["lambda"]["n_positions"] > 0
    assert out["K"]["K"].shape == (1, 1) and math.isclose(out["K"]["K"][0, 0], out["L_phi"]["L_phi"])
