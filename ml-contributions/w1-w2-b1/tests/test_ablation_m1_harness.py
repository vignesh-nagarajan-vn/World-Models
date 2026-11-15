"""The learned protocol layer (ablation, item 2), M1's measurements on model
maps (item 5) and the baseline fairness harness (item 8)."""
import math

import numpy as np
import pytest

from wmcredit.baselines.harness import BudgetError, EvalWindow, FairnessHarness, ModelSpec, scaled_crps
from wmcredit.eval.cascades import corollary1_bound, forced_sale_curve, least_fixed_point, map_error
from wmcredit.eval.m1_predictions import (aggregate_map, aggregates_of, breach_shock, cascade_case, corollary1, find_walls, lfp,
                                          matched_aggregate_pair, model_map)


# ---- learned protocol layer -----------------------------------------------------------------
@pytest.fixture(scope="module")
def crisis_logs():
    from wmcredit.data.synthetic_world import build_book, make_true_world, world_in_regime
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    world, _ = make_true_world(60, 0)
    st = build_book(60, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    X = sample_inputs(DEFAULT_REGIMES["crisis"], 300, rng)
    w = world_in_regime(world, DEFAULT_REGIMES["crisis"])
    return world, w, st.copy(), X, w.simulator().run(st, X, rng)


def test_step_log_records_what_the_rules_saw(crisis_logs):
    _, _, _, _, logs = crisis_logs
    n_el = 0
    for l in logs:
        ok = np.isfinite(l.lev)
        assert np.array_equal(l.eligible[ok], l.lev[ok] > 0.825)           # HF < 1 is debt / collateral above the threshold
        assert np.array_equal(np.isfinite(l.liq_frac), l.liquidated)
        assert np.all(l.liq_frac[l.liquidated] <= 0.5 + 1e-9)             # the close factor
        n_el += int(l.eligible.sum())
    assert n_el > 20


def test_learned_protocol_recovers_the_rule_constants(crisis_logs):
    from wmcredit.protocol.learned import LearnedProtocol
    _, _, _, _, logs = crisis_logs
    lp = LearnedProtocol.fit([logs])
    d = lp.diagnostics
    assert d["largest_safe_leverage"] <= 0.825 < d["smallest_eligible_leverage"]
    assert d["largest_safe_leverage"] <= lp.lt <= d["smallest_eligible_leverage"] and abs(lp.lt - 0.825) < 0.01
    assert abs(lp.bonus - 0.05) < 1e-9 and lp.close_factor <= 0.5 + 1e-9 and lp.close_factor > 0.05
    assert abs(lp.ltv - 0.80) < 1e-6 and abs(lp.reserve_factor - 0.10) < 1e-6
    # the rate curve is right inside the utilization range it saw and flat outside it
    lo, hi = d["utilization_range"]
    from wmcredit.protocol import fast
    from wmcredit.data.synthetic_world import aave_v2_params
    u = 0.5 * (lo + hi)
    true_rate = float(fast.aave_rates(np.array([u]), aave_v2_params())[0][0])
    assert abs(lp.rates(u)[0] - true_rate) < 0.1 * true_rate + 1e-4
    assert lp.rates(hi + 0.2)[0] == lp.rates(hi + 0.4)[0] == pytest.approx(lp.rate_grid[-1])
    with pytest.raises(ValueError):
        LearnedProtocol.fit([])


def test_learned_protocol_ignores_a_parameter_change_the_exact_layer_obeys(crisis_logs):
    from wmcredit.protocol.learned import LearnedProtocol
    from wmcredit.world_model import WorldModel
    world, w, st0, X, logs = crisis_logs
    lp = LearnedProtocol.fit([logs])
    exact = WorldModel(w.cfg, w.borrower, w.liquidator, w.arbitrageur, w.price, w.gate)
    learned = WorldModel(w.cfg, w.borrower, w.liquidator, w.arbitrageur, w.price, w.gate, None, lp)
    cut = st0.params.copy(); cut.lt[0] = 0.70; cut.ltv[0] = 0.65
    a_old, a_new = exact.rollout(st0, X[:60], 2, 0), exact.rollout(st0, X[:60], 2, 0, cut)
    b_old, b_new = learned.rollout(st0, X[:60], 2, 0), learned.rollout(st0, X[:60], 2, 0, cut)
    assert a_new[:, 0].mean() > a_old[:, 0].mean()                         # a threshold cut liquidates more under the exact rules
    assert np.array_equal(b_old, b_new)                                    # the learned layer never reads the governance values
    # in distribution the learned layer stays close to the exact one
    assert abs(b_old[:, 0].mean() - a_old[:, 0].mean()) <= 0.5 * a_old[:, 0].mean() + 1.0
    # the governance parameters on the state are untouched after a step, and the price-path copy keeps the layer
    st = st0.copy(); st.params = cut.copy()
    learned.simulator().step(st, X[0], np.random.default_rng(0))
    assert st.params.lt[0] == 0.70 and learned.with_price_path(np.zeros(5)).protocol is lp
    # the map the model assigns to a state uses its own threshold
    st = st0.copy(); st.params = cut.copy()
    m_exact, m_learned = model_map(exact, st), model_map(learned, st)
    assert np.median(m_learned[:, 0]) - np.median(m_exact[:, 0]) == pytest.approx(math.log(lp.lt / 0.70), abs=0.02)


# ---- M1 measurements ----------------------------------------------------------------------------
def rand_book(rng, n=30):
    return np.stack([rng.uniform(0.0, 1.0, n), rng.exponential(0.02, n)], 1)


def test_breach_shock_against_a_scan_and_proposition_5():
    rng = np.random.default_rng(0)
    for _ in range(40):
        a = rand_book(rng); b = a.copy()
        b[:, 0] += rng.normal(0, 0.01, len(b)); b[:, 1] *= rng.uniform(0.8, 1.2, len(b))
        L = float(rng.uniform(0.3, 3.0)); w = float(rng.uniform(0.2, 0.9))
        bs = breach_shock(a, w, L)
        assert lfp(a, bs + 1e-6, L) >= w and lfp(a, bs - 1e-5, L) < w
        grid = np.linspace(w - L * a[:, 1].sum() - 0.01, w, 4001)
        scan = grid[np.argmax([lfp(a, g, L) >= w for g in grid])]
        assert abs(bs - scan) < 2 * (grid[1] - grid[0])
        # Proposition 5: the breach shocks of two maps differ by at most L eta, with no slope condition
        assert abs(bs - breach_shock(b, w, L)) <= L * map_error(a, b) + 1e-5
    assert breach_shock(np.zeros((0, 2)), 0.3, 1.0) == pytest.approx(0.3, abs=1e-6)


def test_find_walls_and_aggregate_objects():
    m = np.array([[0.10, 1.0], [0.30, 5.0], [0.303, 5.0], [0.305, 4.0], [0.50, 1.0], [0.70, 6.0], [0.90, 1.0]])
    walls = find_walls(m, mass_share=0.2, width=0.01)
    assert [round(w, 3) for w, _ in walls] == [0.30, 0.70] and walls[0][1] == 14.0 and walls[1][1] == 6.0
    assert find_walls(m, mass_share=0.2, width=0.01, lo=0.4)[0][0] == 0.70 and find_walls(m, mass_share=0.9) == []
    agg = aggregate_map(m)
    assert agg.shape == (1, 2) and agg[0, 1] == pytest.approx(23.0)
    assert aggregates_of(agg) == pytest.approx(aggregates_of(m))             # same total debt and total collateral
    plus, minus = matched_aggregate_pair(m, 0.2, 0.5, 1.5, 2.5)
    assert aggregates_of(plus) == pytest.approx(aggregates_of(minus)) and np.all(plus[:, 1] > 0) and np.all(minus[:, 1] > 0)
    assert np.allclose(aggregate_map(plus), aggregate_map(minus))            # an aggregate-state model cannot tell them apart
    assert forced_sale_curve(plus, [1.0])[0] - forced_sale_curve(minus, [1.0])[0] == pytest.approx(0.5)   # they differ by the mass at 0.2


def test_aggregate_floor_on_a_matched_pair():
    """Proposition 4 on a book with a wall just past the shock: the pair's true
    cascades differ by far more than the moved mass, and any single prediction
    is off by at least half that gap on one of them."""
    rng = np.random.default_rng(1)
    base = np.concatenate([np.stack([rng.uniform(0.4, 1.0, 40), np.full(40, 0.01)], 1), [[0.102, 1.0]]])      # the wall
    L, shock, t = 0.5, 0.10, 0.01
    plus, minus = matched_aggregate_pair(base, shock - 1e-3, t, 2.0, 3.0)
    Dp, Dm = lfp(plus, shock, L), lfp(minus, shock, L)
    assert Dm == pytest.approx(shock) and Dp > shock + 0.4                  # mass t at the shock tips the wall
    assert Dp - Dm > 20 * L * t
    guess = lfp(aggregate_map(plus), shock, L)
    assert max(abs(guess - Dp), abs(guess - Dm)) >= 0.5 * (Dp - Dm)


def test_corollary1_matches_the_existing_bound_and_holds():
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(25):
        a = rand_book(rng, 60)
        b = a[rng.random(len(a)) > 0.1]
        L, shock = float(rng.uniform(0.05, 0.4)), float(rng.uniform(0.05, 0.6))
        new, old = corollary1(a, b, shock, L, 0.02), corollary1_bound(a, b, shock, L, 0.02)
        assert new["subcritical"] == old["subcritical"]
        for k in ("eta1", "eta2", "lambda_h", "D_h", "bound"):
            assert new[k] == pytest.approx(old[k], rel=1e-9, abs=1e-12) or (math.isinf(new[k]) and math.isinf(old[k]))
        c = cascade_case(a, b, shock, L, None, 0.02)
        assert c["D_true"] == least_fixed_point(a, shock, lambda v: L * v) and c["error_full"] == c["error_map"]
        if c["subcritical"]:
            assert c["error_map"] <= c["bound_map"] + 1e-9
            checked += 1
        # a model with the wrong impact slope: the widened bound still holds
        c2 = cascade_case(a, b, shock, L, 1.3 * L, 0.02)
        if np.isfinite(c2["bound_full"]):
            assert c2["error_full"] <= c2["bound_full"] + 1e-9 and c2["bound_full"] >= c2["bound_map"]
    assert checked >= 10


# ---- fairness harness ------------------------------------------------------------------------------
BUDGET = {"n_configs": 3, "n_val_windows": 2, "n_samples": 20, "val_horizon": 4, "context_steps": 2}


def _windows(n, tag, level):
    return [EvalWindow(None, np.zeros((4, 6)), np.zeros((2, 11)), np.zeros((2, 9)), np.zeros((4, 9)), 1.0, np.array([level, 2.0]), f"{tag}{i}") for i in range(n)]


def _toy(name, centres, calls):
    def fit(cfg, train):
        calls.append((name, "fit", cfg["c"], train))
        return cfg["c"]

    def sample(model, w, ns, seed):
        calls.append((name, "sample", model, w.label))
        rng = np.random.default_rng(seed)
        return np.stack([model + 0.1 * rng.standard_normal(ns), 2.0 + 0.1 * rng.standard_normal(ns)], 1)
    return ModelSpec(name, [{"c": c} for c in centres], fit, sample, "toy")


def test_harness_enforces_one_budget_and_selects_on_validation_only():
    calls = []
    h = FairnessHarness(BUDGET, np.array([1.0, 1.0]), seed=7)
    h.register(_toy("a", [0.0, 5.0, 9.0], calls))
    h.register(_toy("b", [4.0, 6.0, 20.0], calls))
    with pytest.raises(BudgetError):
        h.register(_toy("c", [1.0, 2.0], calls))                       # two candidates against a budget of three
    with pytest.raises(BudgetError):
        h.register(_toy("a", [1.0, 2.0, 3.0], calls))                  # registered twice
    val, test = _windows(2, "val", 5.0), _windows(3, "test", 9.0)
    rep = h.run("TRAIN", val, test)
    # validation is centred at 5: model a picks 5.0, model b picks 4.0 or 6.0, although 9.0 would win on test
    assert rep["a"]["selected_config"] == {"c": 5.0} and rep["b"]["selected_config"]["c"] in (4.0, 6.0)
    assert rep["a"]["test"]["selection_metric"] > rep["a"]["validation"]["selection_metric"]
    # every candidate was fitted once on the same training split and scored on the same validation windows
    for name in ("a", "b"):
        fits = [c for c in calls if c[0] == name and c[1] == "fit"]
        assert len(fits) == 3 and all(c[3] == "TRAIN" for c in fits)
        on_val = [c for c in calls if c[0] == name and c[1] == "sample" and c[3].startswith("val")]
        on_test = [c for c in calls if c[0] == name and c[1] == "sample" and c[3].startswith("test")]
        assert len(on_val) == 3 * 2 and len(on_test) == 3
        assert {c[2] for c in on_test} == {rep[name]["selected_config"]["c"]}          # test windows see the selected candidate only
        led = h.ledger[name]
        assert led["n_candidates"] == 3 and led["val_windows"] == ["val0", "val1"] and led["test_windows"] == ["test0", "test1", "test2"]
        assert led["n_samples"] == 20 and led["seed"] == 7 and len(led["candidates"]) == 3
    h.check()
    h.ledger["b"]["n_candidates"] = 5
    with pytest.raises(BudgetError):
        h.check()


def test_harness_rejects_wrong_window_count_and_bad_samples():
    h = FairnessHarness(BUDGET, np.array([1.0, 1.0]))
    h.register(_toy("a", [0.0, 1.0, 2.0], []))
    with pytest.raises(BudgetError):
        h.run(None, _windows(3, "val", 1.0), _windows(1, "test", 1.0))
    bad = ModelSpec("bad", [{}, {}, {}], lambda c, t: None, lambda m, w, ns, s: np.zeros((ns, 3)))
    h2 = FairnessHarness(BUDGET, np.array([1.0, 1.0]))
    h2.register(bad)
    with pytest.raises(ValueError):
        h2.run(None, _windows(2, "val", 1.0), _windows(1, "test", 1.0))
    s = scaled_crps(np.array([[1.0, 10.0], [3.0, 30.0]]), np.array([2.0, 20.0]), np.array([1.0, 10.0]))
    assert s[0] == pytest.approx(s[1]) and s[0] == pytest.approx(0.5)
