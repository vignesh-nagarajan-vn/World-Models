"""M3's measurements (wmcredit/eval/m3_predictions.py) and the experiment that
runs them (experiments/run_m3_learned.py). Each statement of
math-derivations/model-layer-guarantees.md is tested on random books and
pools, with a negative control where a weakened bound must fail, and the
numbers are cross-checked against math-derivations/model_layer_checks.py,
which is written independently of this package."""
import dataclasses
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

from wmcredit.eval import m3_predictions as M
from wmcredit.eval.cascades import forced_sale_curve, least_fixed_point, liquidation_map
from wmcredit.sim.amm import ConstantProductPool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CHECKS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "math-derivations", "model_layer_checks.py"))
EXPERIMENTS = os.path.normpath(os.path.join(HERE, "..", "experiments"))


@pytest.fixture(scope="module")
def ref():
    """The repository's own M3 check script, imported without running it."""
    if not os.path.exists(REPO_CHECKS):
        pytest.skip("math-derivations/model_layer_checks.py not found next to this package")
    spec = importlib.util.spec_from_file_location("model_layer_checks", REPO_CHECKS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _book(rng, n=None, wall=False):
    n = int(rng.integers(5, 120)) if n is None else n
    x = np.sort(rng.uniform(0.01, 0.6, n))
    if wall:
        x[: max(n // 5, 2)] = x[0]                       # several positions at one drop
    return np.stack([x, rng.exponential(1.0, n)], 1)


@pytest.fixture(scope="module")
def crisis():
    """One crisis run of the true world, logged, with the pool reserve per step."""
    from wmcredit.data.synthetic_world import build_book, make_true_world, world_in_regime
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    world, _ = make_true_world(80, 0)
    st = build_book(80, np.random.default_rng(11))
    st0 = st.copy()
    rng = np.random.default_rng(12)
    X = sample_inputs(DEFAULT_REGIMES["crisis"], 400, rng)
    sim = world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator()
    logs, reserve = [], [st.dex.x]
    for t in range(len(X)):
        logs.append(sim.step(st, X[t], rng))
        reserve.append(st.dex.x)
    return {"world": world, "st0": st0, "X": X, "logs": logs, "reserve": np.array(reserve), "end": st}


def _truth_model(world):
    from wmcredit.world_model import WorldModel
    return WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)


# ======================================================================== part 1: S1 to S4
def test_log_hf_after_drop_is_the_fast_layers_log_health_factor(crisis):
    from wmcredit.protocol import fast
    st = crisis["st0"]
    m = liquidation_map(st.collateral, st.debt, st.price, st.params)
    x0 = fast.liquidation_drop(st.collateral, st.debt, st.price, st.params.lt, asset=0)
    ok = np.isfinite(x0) & (st.debt[:, 1] > 0)
    for D in (0.0, 0.07, 0.3):
        price = st.price.copy(); price[0] *= math.exp(-D)
        lhf = fast.log_health_factor(st.collateral, st.debt, price, st.params.lt)[ok]
        assert np.allclose(np.sort(M.log_hf_after_drop(m, D)), np.sort(lhf), atol=1e-10)


def test_smoothed_curve_and_density_agree_with_the_protocol_layer():
    from wmcredit.protocol.smooth import exact_indicator, smooth_indicator, smoothed_forced_sale_curve
    rng = np.random.default_rng(0)
    m = _book(rng, 60)
    D = np.linspace(-0.1, 0.8, 300)
    for h in (0.05, 0.01, 1e-3):
        assert np.allclose(M.smoothed_curve(m, D, h), smoothed_forced_sale_curve(m[:, 0], m[:, 1], D, h), rtol=1e-10, atol=1e-12)
        fd = (M.smoothed_curve(m, D + 1e-6, h) - M.smoothed_curve(m, D - 1e-6, h)) / 2e-6
        assert np.allclose(M.smoothed_density(m, D, h), fd, rtol=2e-4, atol=1e-5)
    # the one-drop outcome is the protocol layer's smooth indicator summed over positions
    o = M.outcome_smoothing_case(m, 0.2, 0.01)
    x = M.log_hf_after_drop(m, 0.2)
    assert o["smoothed"] == pytest.approx(float((m[:, 1] * smooth_indicator(x, 0.01)).sum()), rel=1e-10)
    assert o["exact"] == pytest.approx(float((m[:, 1] * exact_indicator(x)).sum()), rel=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_s1_bound_holds_at_every_drop_and_its_weakened_form_fails(seed, ref):
    rng = np.random.default_rng(seed)
    worst, tail_only_fails, n = 0.0, False, 0
    for _ in range(150):
        m = _book(rng, wall=bool(rng.random() < 0.3))
        h = float(10 ** rng.uniform(-3.5, -0.7))
        D = float(rng.choice(m[:, 0])) if rng.random() < 0.4 else float(rng.uniform(0, 0.7))      # often exactly at an atom
        o = M.outcome_smoothing_case(m, D, h)
        assert o["ok"] and o["error"] <= o["bound"] * (1 + 1e-9) + 1e-12
        worst = max(worst, o["error"] / o["bound"])
        x, w = M.log_hf_after_drop(m, D), m[:, 1]
        # against the repository's own S1 functions, away from the edge x = 0 where the two indicator conventions differ
        if np.all(np.abs(x) > 1e-12):
            assert o["error"] == pytest.approx(ref.s1_error(x, w, h), rel=1e-9, abs=1e-12)
            assert M.s1_bound(x, w, h, 3 * h) == pytest.approx(ref.s1_bound(x, w, h, 3 * h), rel=1e-12)
        d = o["d_best"]
        tail_only_fails |= bool(w.sum() / (1 + math.exp(d / h)) < o["error"])
        n += 1
    assert n == 150 and 0.3 < worst <= 1.0          # the bound is used, not vacuous
    assert tail_only_fails                           # dropping the near-threshold term breaks it


def test_map_smoothing_error_is_the_exact_sup_and_respects_the_floor():
    rng = np.random.default_rng(1)
    for _ in range(60):
        m = _book(rng, wall=bool(rng.random() < 0.3))
        h = float(10 ** rng.uniform(-3, -1))
        e = M.map_smoothing_error(m, h)
        grid = np.linspace(-0.2, 0.9, 20001)
        brute = float(np.max(np.abs(forced_sale_curve(m, grid) - M.smoothed_curve(m, grid, h))))
        assert brute <= e["eta"] + 1e-9                       # no grid point beats the atoms
        step = float((M.smoothed_density(m, grid, h).max()) * (grid[1] - grid[0]))
        assert e["eta"] - brute <= step + 1e-9                # and the grid comes within one step of it
        assert e["eta"] >= e["floor"] * (1 - 1e-12)           # S3
        assert e["max_gap_over_s1"] <= 1 + 1e-9               # S1 at every drop
        # the same ratio rebuilt from S1's bound just above and just below every atom, without the function's own windows
        a_ = M._merge_atoms(m)
        want = 0.0
        for p_ in a_[:, 0]:
            for D_ in (p_ + 1e-13, p_ - 1e-13):
                x_ = a_[:, 0] - D_
                gap_ = abs(float(a_[x_ < 0, 1].sum()) - float(M.smoothed_curve(a_, [D_], h)[0]))
                want = max(want, gap_ / min(M.s1_bound(x_, a_[:, 1], h, c_ * h) for c_ in (0.5, 1, 2, 4, 8, 16)))
        assert e["max_gap_over_s1"] == pytest.approx(want, rel=1e-6)
        a = M._merge_atoms(m)
        assert e["floor"] == pytest.approx(0.5 * a[:, 1].max())
    # one atom: eta is exactly half its mass at every width
    for h in (1.0, 0.01, 1e-5):
        assert M.map_smoothing_error(np.array([[0.2, 3.0]]), h)["eta"] == pytest.approx(1.5, rel=1e-12)
    # positions at the same drop are one atom
    two = np.array([[0.2, 1.0], [0.2, 2.0], [0.5, 0.1]])
    assert M.map_smoothing_error(two, 1e-4)["floor"] == pytest.approx(1.5)
    assert M.map_smoothing_error(np.zeros((0, 2)), 0.01)["eta"] == 0.0


def test_map_smoothing_error_restricted_to_drops_above_lo():
    m = np.array([[0.1, 5.0], [0.4, 1.0]])
    full, part = M.map_smoothing_error(m, 1e-3), M.map_smoothing_error(m, 1e-3, lo=0.3)
    assert full["eta"] == pytest.approx(2.5, rel=1e-6) and full["at"] == pytest.approx(0.1)
    assert part["eta"] == pytest.approx(0.5, rel=1e-6) and part["floor"] == pytest.approx(0.5)
    # lo exactly at an atom: the atom's left limit lies outside the domain and must not count
    rng = np.random.default_rng(31)
    for _ in range(30):
        b = _book(rng, 12)
        lo, h = float(b[int(rng.integers(len(b))), 0]), float(10 ** rng.uniform(-3, -1.5))
        grid = np.linspace(lo, 0.9, 200001)
        brute = float(np.max(np.abs(forced_sale_curve(b, grid) - M.smoothed_curve(b, grid, h))))
        got = M.map_smoothing_error(b, h, lo=lo)["eta"]
        assert brute <= got + 1e-9 and got - brute <= 0.02 * b[:, 1].max() + 1e-9
        gg = float(np.max(np.abs(forced_sale_curve(b, grid) - M._gauss_V(b, grid, h))))
        got_g = M._sup_gap_to_gauss(b, b, h, lo)
        assert gg <= got_g + 1e-9 and got_g - gg <= 0.02 * b[:, 1].max() + 1e-9


@pytest.mark.parametrize("kernel", ["logistic", "gaussian"])
def test_density_sup_upper_is_never_below_the_true_sup_and_is_tight(kernel):
    """lambda is L times this number. A grid maximum can miss a peak between
    grid points and understate lambda; the cell bound cannot."""
    rng = np.random.default_rng(32)
    worst_grid = 1.0
    for _ in range(80):
        b = _book(rng, int(rng.integers(1, 50)))
        h = float(10 ** rng.uniform(-3, -1.3))
        lo, hi = sorted(rng.uniform(0.0, 0.6, 2))
        fine = np.concatenate([np.linspace(lo, hi, 100001), b[(b[:, 0] >= lo) & (b[:, 0] <= hi), 0]])
        if kernel == "logistic":
            dens = lambda g: M.smoothed_density(b, g, h)
        else:
            dens = lambda g: (b[:, 1][None, :] * np.exp(-0.5 * ((g[:, None] - b[:, 0][None, :]) / h) ** 2)).sum(1) / (h * math.sqrt(2 * math.pi))
        true = float(dens(fine).max())
        ub = M.density_sup_upper(b, lo, hi, h, kernel)
        assert ub >= true * (1 - 1e-12)
        if true > 1e-6:
            assert ub <= true * 1.05
        coarse = np.linspace(lo, hi, max(int((hi - lo) / (h / 2)) + 2, 10))          # the grid eval/cascades.lambda_hat uses
        if true > 1e-6:
            worst_grid = min(worst_grid, float(dens(coarse).max()) / true)
    assert worst_grid < 0.995                       # the plain grid does fall short somewhere, which is why the bound is used
    assert M.density_sup_upper(np.zeros((0, 2)), 0, 1, 0.01, kernel) == 0.0


def test_smoothing_bound_is_needed_near_criticality():
    """A dense block entered by the shock, lambda near 0.8 and 0.9: the gap
    between the exact and the smoothed cascade exceeds L eta_h, so the bound
    without its 1 / (1 - lambda) factor fails, and the bound with it holds."""
    h, rho, sp = 0.01, 1.0, 0.01 / 50
    x = np.arange(0.1, 0.6, sp) + sp / 2
    m = np.stack([x, np.full(len(x), rho * sp)], 1)
    for lam in (0.8, 0.9):
        L = lam / rho
        c = M.smoothing_cascade_case(m, 0.1, lambda v: L * v, L, h)
        assert c["subcritical"] and 0.95 * lam <= c["lambda_h"] < lam * 1.03 + 0.01      # the reachable stretch sits at the block edge
        assert c["D_error"] > 1.5 * L * c["eta_h"]              # more than the shock-direction error
        assert c["D_error"] <= c["bound"]
        assert c["bound"] == pytest.approx(L * c["eta_h"] / (1 - c["lambda_h"]), rel=1e-12)


def test_p3_bound_is_needed_near_criticality():
    """The same for the P3 bound: a model book shifted by a small amount, a
    cascade that stops inside a dense block. The error exceeds the sum of the
    shock-direction terms and stays under the bound."""
    X, psi, f = 2e4, 0.5, 0.003
    L = M.transmitted_slope(psi, f, X, X)
    for lam in (0.8, 0.9):
        sp = 2e-5
        x = np.arange(0.07, 0.10, sp) + sp / 2
        m = np.stack([x, np.full(len(x), lam / L * sp)], 1)
        mm = m.copy(); mm[:, 0] -= 3e-4
        c = M.p3_cascade_case(m, mm, 0.0705, {"X": X, "Y": X * 2000.0, "f": f, "psi": psi, "X0": X, "a": 0.8, "tau": 0.0}, None, h=2e-4)
        flat = c["L"] * (c["eta1"] + c["eta2"]) + c["eps_dead_zone"] + c["eps_slope"]
        assert c["subcritical"] and c["phi_tilde_monotone"] and c["middle_converged"] and c["arbitrage_unresolved"] == 0
        assert c["lambda_hat"] >= lam and c["error"] > 1.1 * flat and c["error"] <= c["bound"]
        assert c["bound"] == pytest.approx(flat / (1 - c["lambda_hat"]), rel=1e-12)


def test_s2_rate_for_a_density_like_book_and_its_sharpness():
    """Many small atoms of total density rho: eta_h <= rho h log 2 up to one
    atom, and a wide uniform block attains it at its edge. Half the bound fails."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        rho, h = float(rng.uniform(0.5, 5)), float(10 ** rng.uniform(-2.5, -1.5))
        spacing = h / 40
        x = np.arange(0.0, 60 * h, spacing) + spacing / 2
        m = np.stack([x, np.full(len(x), rho * spacing)], 1)
        eta = M.map_smoothing_error(m, h)["eta"]
        bound = rho * h * M.LOG2
        assert eta <= bound + rho * spacing
        assert eta >= 0.98 * bound                 # sharp
        assert eta > 0.5 * bound + rho * spacing   # negative control


@pytest.mark.parametrize("seed", range(4))
def test_smoothed_lfp_is_the_least_fixed_point(seed, ref):
    rng = np.random.default_rng(100 + seed)
    for _ in range(25):
        m = _book(rng, int(rng.integers(3, 25)))
        m[:, 1] /= len(m)
        L = float(rng.uniform(0.1, 1.5))
        h = float(10 ** rng.uniform(-3, -1.5))
        shock = float(rng.uniform(0, 0.5))
        phi = lambda v: L * v
        D, conv = M.smoothed_lfp(m, shock, phi, h)
        assert conv and D >= shock
        T = lambda d: shock + L * float(M.smoothed_curve(m, [d], h)[0])
        assert abs(T(D) - D) < 1e-9                                    # a fixed point
        below = np.linspace(shock, D, 4001)[:-1]
        if len(below) and D - shock > 1e-9:
            gap = shock + L * M.smoothed_curve(m, below, h) - below
            assert np.all(gap[below < D - 1e-7] > 0)                   # and nothing below it is one
        want = ref.lfp_smooth(m[:, 0], m[:, 1], shock, phi, h, shock + L * m[:, 1].sum() + 0.1)
        assert D == pytest.approx(want, abs=2e-6)
    assert M.smoothed_lfp(np.zeros((0, 2)), 0.1, lambda v: v, 0.01) == (0.1, True)


def test_s4_smoothed_cascades_converge_including_tangent_shocks():
    rng = np.random.default_rng(3)
    tangent = 0
    for trial in range(45):
        n = int(rng.integers(3, 15))
        m = np.stack([np.sort(rng.uniform(0, 1, n)), rng.exponential(1, n) / n], 1)
        L = float(rng.uniform(0.2, 2.0))
        phi = lambda v: L * v
        if trial % 3 == 0:                      # the exact cascade just reaches atom i: T(x_i^-) = x_i
            i = int(rng.integers(1, n))
            shock = float(m[i, 0] - L * m[:i, 1].sum())
            if shock < 0 or least_fixed_point(m, shock, phi) <= m[i, 0]:
                continue
            tangent += 1
        else:
            shock = float(rng.uniform(0, 0.8))
        D = least_fixed_point(m, shock, phi)
        errs = [abs(M.smoothed_lfp(m, shock, phi, h)[0] - D) for h in (1e-3, 1e-4, 1e-5)]
        gap = float(np.min(np.abs(m[:, 0] - D)))
        assert errs[-1] < 0.05 * max(gap, 1e-12)
    assert tangent >= 5


@pytest.mark.parametrize("seed", range(5))
def test_smoothing_cascade_bound_holds_whenever_the_smoothed_map_is_subcritical(seed):
    rng = np.random.default_rng(200 + seed)
    n_sub, worst = 0, 0.0
    for _ in range(40):
        m = _book(rng, int(rng.integers(10, 80)))
        m[:, 1] /= m[:, 1].sum()
        h = float(rng.choice([0.02, 0.01, 0.005]))
        psi, f, X = 0.5, 0.003, float(10 ** rng.uniform(-0.5, 1.5))        # shallow to deep pools: lambda from near 1 to tiny
        phi, L = M.p2_impact(psi, f, X, X)
        c = M.smoothing_cascade_case(m, float(rng.uniform(0, 0.5)), phi, L, h)
        assert c["converged"]
        # the volume change splits into the two reported pieces
        assert c["V_change"] <= c["V_piece_cascade"] + c["V_piece_rule"] + 1e-12
        assert c["V_piece_rule"] <= c["V_rule_s1_bound"] * (1 + 1e-9) + 1e-12       # S1 at the end point
        assert c["eta_h"] >= 0.5 * M._merge_atoms(m)[:, 1].max() * (1 - 1e-12)
        if c["subcritical"]:
            n_sub += 1
            assert c["lambda_h"] < 1 and c["D_error"] <= c["bound"] * (1 + 1e-9) + 1e-12
            worst = max(worst, c["D_error"] / c["bound"])
        else:
            assert c["bound"] == float("inf")
    assert n_sub >= 15 and worst > 0.05


def test_smoothing_cascade_case_edges():
    m = np.array([[0.1, 1.0], [0.2, 1.0], [0.3, 1.0]])
    c = M.smoothing_cascade_case(m, 0.15, lambda v: 0.0, 0.0, 0.01)             # no impact: the cascade is the shock
    assert c["D_exact"] == c["D_smooth"] == 0.15 and c["bound"] == 0.0 and c["V_exact"] == 1.0
    c = M.smoothing_cascade_case(m, 0.05, lambda v: 5.0 * v, 5.0, 0.01)         # a slope far above 1: no bound is claimed
    assert not c["subcritical"] and c["bound"] == float("inf")
    c = M.smoothing_cascade_case(np.zeros((0, 2)), 0.05, lambda v: v, 1.0, 0.01)
    assert c["D_exact"] == c["D_smooth"] == 0.05 and c["V_change"] == 0.0


# ======================================================================== part 2: P1 and P2
def test_p1_pool_impact_is_the_pools_price_move():
    rng = np.random.default_rng(4)
    for _ in range(100):
        X, p, f = float(10 ** rng.uniform(2, 5)), float(rng.uniform(100, 4000)), float(rng.choice([0.0005, 0.003, 0.01]))
        v = X * float(10 ** rng.uniform(-6, 0))
        pool = ConstantProductPool(X, X * p, f)
        assert M.pool_impact(v, X, f) == pytest.approx(pool.log_impact_of_sale(v), rel=1e-12)
        p0 = pool.price
        pool.sell(v)
        assert -math.log(pool.price / p0) == pytest.approx(M.pool_impact(v, X, f), rel=1e-9, abs=1e-13)
        assert M.pool_impact(v, X, f) <= M.pool_slope(X, f) * v * (1 + 1e-12)        # concave: below its tangent at 0
    assert M.pool_slope(2e4, 0.003) == pytest.approx(ConstantProductPool(2e4, 4e7).lipschitz_impact)
    v = np.array([1.0, 10.0, 100.0])
    assert np.all(np.diff(M.pool_impact(v, 1e4, 0.003) / v) < 0)


def test_p2_formulas_agree_with_the_world_model_and_the_estimators(crisis):
    from wmcredit.eval.estimators import estimate_L_phi
    world = crisis["world"]
    wm = _truth_model(world)
    for st in (crisis["st0"], crisis["end"]):                    # the fitted reserve, and a drifted one
        phi_wm, L_wm = wm.transmitted_impact(st)
        X, X0, f = st.dex.x, world.cfg.dex_eth_reserve, st.dex.fee
        phi, L = M.p2_impact(world.price.psi, f, X, X0)
        assert L == pytest.approx(L_wm, rel=1e-12) == pytest.approx(M.transmitted_slope(world.price.psi, f, X, X0), rel=1e-12)
        assert L == pytest.approx(estimate_L_phi(world.price.psi, 0.0, X, X0, f)["L_phi"], rel=1e-12)
        for v in (1e-3, 5.0, 400.0):
            assert phi(v) == pytest.approx(phi_wm(v), rel=1e-12)
        assert phi(0.0) == 0.0 and phi(1e-3) / 1e-3 == pytest.approx(L, rel=1e-5)
        assert M.dimensionless_slope(world.price.psi, f, X, X0) == pytest.approx(L_wm * X, rel=1e-12)
    # M3's own worked numbers (P3's reading): psi = 0.5, f = 0.003, tau = 0.004, X = X0 give k = 0.25 and an added error of 0.0008
    assert M.transmission_k(0.5, 0.003, 2e4, 2e4) == pytest.approx(0.25, abs=5e-4)
    assert M.dead_zone_shock_error(0.5, 0.003, 2e4, 2e4, 0.004) == pytest.approx(0.0008, abs=2e-6)
    assert M.dimensionless_slope(0.5, 0.003, 2e4, 2e4) == pytest.approx(1.997 * 0.2496 / 1.2496, rel=1e-3)
    for st in (crisis["end"],):
        X, X0, f = st.dex.x, world.cfg.dex_eth_reserve, st.dex.fee
    assert abs(crisis["end"].dex.x / crisis["st0"].dex.x - 1) > 0.02          # the reserve did drift, so the second case is not the first
    assert M.transmitted_slope(-0.5, 0.003, 1e4, 1e4) == M.transmitted_slope(0.5, 0.003, 1e4, 1e4)     # the sign of psi does not matter


@pytest.mark.parametrize("seed", range(4))
def test_resolved_impact_matches_the_repositorys_independent_pool(seed, ref):
    rng = np.random.default_rng(300 + seed)
    for _ in range(40):
        X0 = float(10 ** rng.uniform(3, 5)); X = X0 * float(rng.uniform(0.6, 1.4))
        p, f, psi = float(rng.uniform(500, 3000)), 0.003, float(rng.uniform(0.1, 1.0))
        a = float(rng.uniform(0.2, 0.95)); tau = float(rng.choice([0.0, rng.uniform(0.001, 0.01)]))
        v = X * float(10 ** rng.uniform(-6, -1.3))
        got = M.resolved_impact(v, X, X * p, f, psi, X0, a, tau)
        want = ref.resolve(X, X0, p, f, psi, a, tau, v)
        assert got["move"] == pytest.approx(want, rel=1e-8, abs=1e-12)        # rounds stop at a gap of 1e-13 here, 1e-15 there
        assert got["resolved"] and abs(got["residual_gap"]) <= max(tau, 1e-13)


def test_p2_resolved_slope_speed_independence_and_the_pre_review_constant():
    rng = np.random.default_rng(5)
    miss_old = 0.0
    for _ in range(60):
        X0 = float(10 ** rng.uniform(3, 5)); X = X0 * float(rng.uniform(0.6, 1.4))
        p, f, psi = float(rng.uniform(500, 3000)), 0.003, float(rng.uniform(0.1, 1.0))
        v = X * 1e-6
        L = M.transmitted_slope(psi, f, X, X0)
        d1 = M.resolved_impact(v, X, X * p, f, psi, X0, 0.8, 0.0)["move"]
        d2 = M.resolved_impact(v, X, X * p, f, psi, X0, 0.3, 0.0)["move"]
        assert abs(d1 / v / L - 1) < 2e-3 and abs(d2 / d1 - 1) < 2e-3
        k0 = psi * (1 - f) / (2 - f)
        miss_old = max(miss_old, abs(d1 / v / ((k0 / (1 + k0)) * (2 - f) / X0) - 1))
        # the resolved map never rises faster than L_phi (observed in M3, not proved)
        vs = np.linspace(0, 0.05 * X, 12)
        ds = np.array([M.resolved_impact(float(u), X, X * p, f, psi, X0, 0.8, 0.0)["move"] for u in vs])
        assert np.max(np.diff(ds) / np.diff(vs)) <= L * (1 + 2e-3)
    assert miss_old > 0.01                              # negative control: the draft's constant misses off the fitted reserve
    # an arbitrageur that overshoots (a (1 + k) > 1) trades back the other way and still resolves
    r = M.resolved_impact(50.0, 1e4, 2e7, 0.003, 1.5, 1e4, 0.95, 0.0)
    assert r["resolved"] and r["rounds"] > 2
    assert M.resolved_impact(0.0, 1e4, 2e7, 0.003, 0.5, 1e4)["move"] == 0.0


def test_p3_dead_zone_shortfall_is_within_k_tau_over_one_plus_k():
    rng = np.random.default_rng(6)
    worst = 0.0
    for _ in range(150):
        X0 = float(10 ** rng.uniform(3, 5)); X = X0 * float(rng.uniform(0.6, 1.4))
        p, f, psi = float(rng.uniform(500, 3000)), 0.003, float(rng.uniform(0.1, 1.0))
        v, tau = X * float(rng.uniform(0.001, 0.05)), float(rng.uniform(0.001, 0.01))
        full = M.resolved_impact(v, X, X * p, f, psi, X0, 0.8, 0.0)["move"]
        dz = M.resolved_impact(v, X, X * p, f, psi, X0, 0.8, tau)["move"]
        worst = max(worst, abs(full - dz) / M.dead_zone_shock_error(psi, f, X + v, X0, tau))
    assert 0.5 < worst <= 1.01
    # a sale whose pool impact is inside the dead zone reaches the exchange not at all
    r = M.resolved_impact(10.0, 2e4, 4e7, 0.003, 0.5, 2e4, 0.8, 0.004)
    assert r["move"] == 0.0 and r["rounds"] == 0 and M.pool_impact(10.0, 2e4, 0.003) < 0.004


def test_impulse_response_is_the_simulators_own_rounds(crisis):
    """The simulator, with noise off, produces exactly the rounds of
    resolved_impact: the formula route and the simulation route share no code
    beyond the pool."""
    world = crisis["world"]
    wm = _truth_model(world)
    X0 = world.cfg.dex_eth_reserve
    before = dataclasses.asdict(world.arbitrageur)
    for v, tau, ratio in ((0.02, 0.0, 1.0), (300.0, 0.004, 1.0), (800.0, 0.002, 1.4), (60.0, 0.0, 0.6)):
        X = X0 * ratio
        r = M.impulse_response(wm, v, X, tau=tau, noise=0.0, steps=120)
        want = M.resolved_impact(v, X, X * 2000.0, 0.003, 0.5, X0, 0.8, tau)
        assert r["move"] == pytest.approx(want["move"], rel=1e-9, abs=1e-14)
        assert r["pool_move"] == pytest.approx(M.pool_impact(v, X, 0.003), rel=1e-12)
    assert dataclasses.asdict(world.arbitrageur) == before                      # the model was not changed
    r = M.impulse_response(wm, 0.02, tau=0.0)                                   # the model's own noisy closing fraction
    assert r["move"] / 0.02 == pytest.approx(M.transmitted_slope(-0.5, 0.003, X0, X0), rel=2e-3)
    own = M.impulse_response(wm, 0.02)                                          # its own dead zone: nothing gets through
    assert own["move"] == 0.0 and own["tau_used"] == 0.004


def test_impulse_response_and_parameters_for_a_learned_model(crisis):
    import torch
    from wmcredit.agents.arbitrageur import ArbitrageurPolicy
    from wmcredit.agents.liquidator import LiquidatorPolicy
    from wmcredit.agents.price_process import PriceProcess
    from wmcredit.world_model import WorldModel
    world = crisis["world"]
    price, arb = PriceProcess(), ArbitrageurPolicy()
    with torch.no_grad():
        price.psi.fill_(-0.37); arb.b0.fill_(0.9); arb.b1.fill_(0.05); arb.log_threshold.fill_(math.log(0.0035))
    wm = WorldModel(world.cfg, world.borrower, LiquidatorPolicy(), arb, price, None)
    p = M.model_layer_parameters(wm, 4.0)
    assert p["psi"] == pytest.approx(-0.37, rel=1e-6) and p["tau"] == pytest.approx(0.0035, rel=1e-5)
    assert p["a"] == pytest.approx(1 / (1 + math.exp(-(0.9 + 0.05 * 4.0))), rel=1e-5)
    assert M.model_layer_parameters(_truth_model(world), 4.0) == {"psi": -0.5, "tau": 0.004, "a": pytest.approx(0.8)}
    X0 = world.cfg.dex_eth_reserve
    for ratio in (0.6, 1.0, 1.4):
        v = 1e-6 * X0 * ratio
        r = M.impulse_response(wm, v, X0 * ratio, tau=0.0, seed=1)
        assert r["move"] / v == pytest.approx(M.transmitted_slope(-0.37, 0.003, X0 * ratio, X0), rel=2e-3)
    big = 0.03 * X0
    short = M.impulse_response(wm, big, tau=0.0, seed=2)["move"] - M.impulse_response(wm, big, seed=2)["move"]
    assert abs(short) <= 1.02 * M.dead_zone_shock_error(-0.37, 0.003, X0 + big, X0, 0.0035)
    assert float(torch.exp(arb.log_threshold)) == pytest.approx(0.0035, rel=1e-5)        # the policy keeps its own threshold


# ---- logged series ------------------------------------------------------------------------
def test_reserve_path_rebuilds_the_pool_reserve_from_the_logs(crisis):
    logs = crisis["logs"]
    sold = np.array([l.liq_collateral for l in logs]); arb = np.array([l.arb_trade for l in logs])
    got = M.reserve_path(sold, arb, crisis["st0"].dex.x)
    assert len(got) == len(logs) + 1
    assert np.allclose(got, crisis["reserve"], rtol=1e-12, atol=1e-7)
    assert sold.sum() > 0 and np.abs(arb).sum() > 0


def test_p2_regression_equals_the_existing_estimator_on_one_history():
    from wmcredit.eval.estimators import estimate_L_phi_direct
    rng = np.random.default_rng(7)
    T = 3000
    sold = np.where(rng.random(T) < 0.1, rng.exponential(50.0, T), 0.0)
    ret = rng.normal(0, 0.002, T)
    for t in range(T - 4):
        ret[t + 1: t + 4] -= 2e-5 * sold[t] / 3
    a = M.p2_slope_regression([{"sold": sold, "ret": ret, "reserve": np.ones(T + 1)}], horizon=6)
    b = estimate_L_phi_direct(sold, ret, horizon=6)
    assert a["slope"] == pytest.approx(b["L_phi"], rel=1e-9) and a["se"] == pytest.approx(b["se"], rel=1e-9)
    assert a["n_sales"] == b["n_sales"] and abs(a["slope"] - 2e-5) < 4 * a["se"]


def test_p2_regression_recovers_the_slope_and_the_gap_coefficient():
    rng = np.random.default_rng(8)
    beta, gamma, f, X = 0.4, 0.2, 0.003, 1e4
    hist = []
    for _ in range(3):                                           # three histories, stacked
        T = 4000
        sold = np.where(rng.random(T) < 0.1, rng.exponential(30.0, T), 0.0)
        other = rng.normal(0, 0.01, T)                           # the gap the sale did not cause
        gap = other - np.array([M.pool_impact(v, X, f) if v > 0 else 0.0 for v in sold])
        ret = rng.normal(0, 5e-4, T)
        ret[1:] += -beta * sold[:-1] / X + gamma * other[:-1]
        hist.append({"sold": sold, "ret": ret, "reserve": np.full(T + 1, X), "gap": gap})
    c = M.p2_slope_regression(hist, horizon=1, control_gap=True, f=f)
    assert abs(c["slope"] - beta) < min(4 * c["se"], 0.05)
    assert abs(c["gap_coef"] - gamma) < min(4 * c["gap_se"], 0.01)
    assert c["n"] == 3 * (4000 - 1) and c["n_sales"] > 800
    for hz in (3, 6):                                            # a longer window still holds the one-step effect
        c = M.p2_slope_regression(hist, horizon=hz, control_gap=True, f=f)
        assert abs(c["slope"] - beta) < 4 * c["se"] and abs(c["gap_coef"] - gamma) < 4 * c["gap_se"]


def test_p2_regression_uses_the_reserve_of_each_step():
    rng = np.random.default_rng(33)
    T, beta = 6000, 0.4
    res = 1e4 * np.exp(np.cumsum(rng.normal(0, 0.01, T + 1)))                 # a reserve that drifts by tens of percent
    sold = np.where(rng.random(T) < 0.15, rng.exponential(40.0, T), 0.0)
    ret = rng.normal(0, 1e-4, T)
    ret[1:] += -beta * sold[:-1] / res[:T - 1]
    r = M.p2_slope_regression([{"sold": sold, "ret": ret, "reserve": res}], 1)
    assert abs(r["slope"] - beta) < min(4 * r["se"], 0.02)
    shifted = M.p2_slope_regression([{"sold": sold, "ret": ret, "reserve": np.roll(res, 700)}], 1)       # the wrong reserve per step is noticed
    assert abs(shifted["slope"] - beta) > 0.02 and res.max() / res.min() > 1.3


def test_gap_control_is_the_gap_before_the_sale_on_simulator_logs(crisis):
    """gap + phi_dex(sale) must be the pool-to-exchange gap the step's sales
    found, rebuilt here from the reserve path and the exchange price alone."""
    logs = crisis["logs"]
    sold = np.array([l.liq_collateral for l in logs]); gap = np.array([l.dex_gap for l in logs])
    res = crisis["reserve"]
    n = 0
    for t, l in enumerate(logs):
        if sold[t] > 0 and l.n_liq == 1:
            before = gap[t] + M.pool_impact(sold[t], res[t], 0.003)
            # the pool price before the sale: one sale of v multiplies it by exp(-phi_dex(v)); the exchange price is the same
            y_over_x_after = math.exp(gap[t]) * l.cex_price
            assert math.exp(before) * l.cex_price == pytest.approx(y_over_x_after * math.exp(M.pool_impact(sold[t], res[t], 0.003)), rel=1e-12)
            if t > 0 and logs[t - 1].arb_trade == 0 and logs[t - 1].n_liq == 0:
                # nothing traded on the pool since the last step, so the pre-sale pool price is last step's
                p_prev = math.exp(gap[t - 1]) * logs[t - 1].cex_price
                assert math.exp(before) * l.cex_price == pytest.approx(p_prev, rel=1e-8)
                n += 1
    assert n >= 3


def test_p2_regression_without_the_control_is_confounded():
    """Sales follow price falls, and arbitrage pulls the exchange back after
    a fall. Left out, that pull flips the sign of the sale coefficient; with
    the control both coefficients come back."""
    rng = np.random.default_rng(9)
    beta, gamma, f, X, T = 0.4, 0.2, 0.003, 1e4, 20000
    other = np.abs(rng.normal(0, 0.02, T)) * (rng.random(T) < 0.3)               # the pool sits above the exchange after a fall
    sold = np.where(other > 0, 2000.0 * other * rng.uniform(0.5, 1.5, T), 0.0)    # and that is when liquidations sell
    gap = other - np.array([M.pool_impact(v, X, f) if v > 0 else 0.0 for v in sold])
    ret = rng.normal(0, 2e-4, T)
    ret[1:] += -beta * sold[:-1] / X + gamma * other[:-1]
    h = [{"sold": sold, "ret": ret, "reserve": np.full(T + 1, X), "gap": gap}]
    naive = M.p2_slope_regression(h, 1, False, f)
    ctrl = M.p2_slope_regression(h, 1, True, f)
    assert naive["slope"] < 0 and naive["slope"] + 4 * naive["se"] < beta      # wrong sign, far from the truth
    assert abs(ctrl["slope"] - beta) < 4 * ctrl["se"] and abs(ctrl["gap_coef"] - gamma) < 4 * ctrl["gap_se"]


def test_p2_regression_edges():
    r = M.p2_slope_regression([{"sold": np.zeros(5), "ret": np.zeros(5), "reserve": np.ones(6)}], horizon=6)
    assert math.isnan(r["slope"]) and r["n"] == 0
    r = M.p2_slope_regression([{"sold": np.zeros(50), "ret": np.zeros(50), "reserve": np.ones(51)}], horizon=6)        # no sales at all
    assert math.isnan(r["slope"]) and r["n_sales"] == 0
    # the Newey-West sum never crosses from one history into the next: stacking a history with a copy of itself
    # gives the same slope and a standard error smaller by sqrt(2)
    rng = np.random.default_rng(10)
    h = {"sold": np.where(rng.random(500) < 0.2, 5.0, 0.0), "ret": rng.normal(0, 1e-3, 500), "reserve": np.full(501, 100.0)}
    one, two = M.p2_slope_regression([h], 4), M.p2_slope_regression([h, h], 4)
    assert two["slope"] == pytest.approx(one["slope"], rel=1e-9) and two["se"] == pytest.approx(one["se"] / math.sqrt(2), rel=1e-9)


def _dead_zone_histories(rng, tau, ak, sale_extra=0.0, n_hist=3, T=4000, f=0.003, X=1e4):
    """Series where the exchange moves by a k times the gap in the next step,
    only when the gap after sales is outside the dead zone. `sale_extra` adds
    a separate channel for the sale, which P2 says does not exist."""
    hist = []
    for _ in range(n_hist):
        sold = np.where(rng.random(T) < 0.2, rng.exponential(30.0, T), 0.0)
        s = -np.array([M.pool_impact(v, X, f) if v > 0 else 0.0 for v in sold])
        other = rng.normal(0, 0.006, T)
        gap = other + s
        A = np.abs(gap) > tau
        ret = rng.normal(0, 2e-4, T)
        ret[1:] += (ak * gap * A)[:-1] + sale_extra * s[:-1]
        hist.append({"sold": sold, "ret": ret, "reserve": np.full(T + 1, X), "gap": gap})
    return hist


def test_p2_dead_zone_regression_recovers_a_k_outside_and_zero_inside():
    rng = np.random.default_rng(91)
    tau, ak = 0.004, 0.2
    r = M.p2_dead_zone_regression(_dead_zone_histories(rng, tau, ak), tau, horizon=1)
    for k in ("sale_active", "rest_active"):
        assert abs(r[k] - ak) < 4 * r[k + "_se"], k
    for k in ("sale_inactive", "rest_inactive"):
        assert abs(r[k]) < 4 * r[k + "_se"] + 1e-3, k
    assert abs(r["equal_wald_z"]) < 3
    assert 0 < r["active_share_of_sales"] < 1 and r["n_active_sales"] > 100


def test_p2_dead_zone_regression_detects_a_separate_sale_channel():
    rng = np.random.default_rng(92)
    r = M.p2_dead_zone_regression(_dead_zone_histories(rng, 0.004, 0.2, sale_extra=0.6), 0.004, horizon=1)
    assert r["equal_wald_z"] > 4                 # the sale's coefficient exceeds the rest's
    # the same series without the dead zone in the regression mixes the regimes
    plain = M.p2_slope_regression(_dead_zone_histories(np.random.default_rng(92), 0.004, 0.2), horizon=1, control_gap=True)
    assert abs(plain["gap_coef"] - 0.2) > 0.01


def test_p2_dead_zone_regression_edges():
    r = M.p2_dead_zone_regression([{"sold": np.zeros(50), "ret": np.zeros(50), "reserve": np.ones(51), "gap": np.zeros(50)}], 0.004)
    assert math.isnan(r["sale_active"]) and r["n_active_sales"] == 0
    # every gap outside the zone: the inactive columns are dropped, not fitted
    rng = np.random.default_rng(93)
    h = _dead_zone_histories(rng, 0.0, 0.2, n_hist=1, T=1500)
    r = M.p2_dead_zone_regression(h, 0.0)
    assert math.isnan(r["sale_inactive"]) and math.isnan(r["rest_inactive"]) and abs(r["rest_active"] - 0.2) < 0.02


# ---- P3 -----------------------------------------------------------------------------------
def test_fit_dead_zone_brackets_the_threshold_and_narrows_with_data():
    rng = np.random.default_rng(13)
    tau, widths = 0.004, []
    for n in (50, 500, 5000):
        gap = rng.normal(0, 0.006, n)
        trade = np.where(np.abs(gap) > tau, -np.sign(gap) * rng.uniform(1, 5, n), 0.0)
        d = M.fit_dead_zone(gap, trade)
        assert d["separated"] and d["bracket"][0] <= tau <= d["bracket"][1] and d["misclassified_share"] == 0.0
        assert d["tau"] == pytest.approx(0.5 * sum(d["bracket"])) and d["n_trades"] == int((trade != 0).sum())
        assert d["bracket"][0] == pytest.approx(np.abs(gap)[trade == 0].max()) and d["bracket"][1] == pytest.approx(np.abs(gap)[trade != 0].min())
        widths.append(d["bracket"][1] - d["bracket"][0])
    assert widths[0] > widths[1] > widths[2] and widths[2] < 2e-5


def test_fit_dead_zone_with_noise_and_degenerate_series():
    rng = np.random.default_rng(14)
    tau, n = 0.004, 4000
    gap = rng.normal(0, 0.006, n)
    traded = np.abs(gap) > tau
    flip = rng.random(n) < 0.05                               # five percent of steps break the rule
    d = M.fit_dead_zone(gap, np.where(traded ^ flip, 1.0, 0.0))
    assert not d["separated"] and abs(d["tau"] - tau) < 4e-4 and 0.03 < d["misclassified_share"] < 0.07
    none = M.fit_dead_zone(gap, np.zeros(n))                  # never trades: tau is at least the largest gap seen
    assert math.isnan(none["tau"]) and none["bracket"] == (pytest.approx(np.abs(gap).max()), float("inf"))
    every = M.fit_dead_zone(gap, np.ones(n))                  # always trades: tau is below the smallest
    assert math.isnan(every["tau"]) and every["bracket"] == (0.0, pytest.approx(np.abs(gap).min()))
    assert math.isnan(M.fit_dead_zone([], [])["tau"])
    g = np.array([0.001, np.nan, 0.01, 0.002, 0.02])
    assert M.fit_dead_zone(g, np.array([0.0, 1.0, 1.0, 0.0, 2.0]))["bracket"] == (0.002, 0.01)        # a missing gap is dropped


def test_fit_dead_zone_on_the_true_worlds_series_and_against_the_trainers_rule(crisis):
    gap = np.array([l.dex_gap for l in crisis["logs"]]); arb = np.array([l.arb_trade for l in crisis["logs"]])
    d = M.fit_dead_zone(gap, arb)
    assert d["separated"] and d["bracket"][0] <= 0.004 <= d["bracket"][1] and abs(d["tau"] - 0.004) < 3e-4
    # the joint trainer sets the threshold to the smallest traded gap, which is the top of the bracket
    assert d["bracket"][1] == pytest.approx(np.abs(gap[arb != 0]).min())


@pytest.mark.parametrize("seed", range(5))
def test_p3_cascade_bound_holds_and_the_parts_add_up(seed):
    rng = np.random.default_rng(400 + seed)
    n_sub, worst = 0, 0.0
    for _ in range(12):
        m = _book(rng, int(rng.integers(10, 50)))
        m[:, 1] *= 20.0 / m[:, 1].sum()                                           # 20 units of collateral in the book
        m_model = m[rng.random(len(m)) > 0.15].copy()                             # the model misses some positions
        m_model[:, 0] += rng.normal(0, 0.003, len(m_model))                       # and misplaces the rest a little
        X = float(10 ** rng.uniform(1.6, 3.5))                                    # the book is 0.6% to 50% of the pool
        pool = {"X": X, "Y": X * 2000.0, "f": 0.003, "psi": 0.5, "X0": X, "a": 0.8, "tau": float(rng.choice([0.0, 0.004]))}
        pm = {"X": X * float(rng.uniform(0.9, 1.1)), "f": 0.003, "psi": float(rng.uniform(0.3, 0.7)), "X0": X}
        c = M.p3_cascade_case(m, m_model, float(rng.uniform(0.02, 0.4)), pool, pm, h=0.01)
        assert c["arbitrage_unresolved"] == 0 and c["middle_converged"]
        # eps_slope is the largest gap between the two P2 maps over the model book's sales: check it at the total
        tot_m = float(m_model[:, 1].sum())
        assert c["eps_slope"] >= abs(M.p2_impact(0.5, 0.003, X, X)[0](tot_m) - M.p2_impact(pm["psi"], 0.003, pm["X"], X)[0](tot_m)) * (1 - 1e-12)
        if pool["tau"] == 0.0:
            assert c["eps_dead_zone_pure"] == 0.0 and c["D_world"] == c["D_resolved_no_dead_zone"]
        else:
            assert c["dead_zone_pure_over_first_order"] <= 1.02
        if c["subcritical"] and c["phi_tilde_monotone"]:
            n_sub += 1
            assert c["error"] <= c["bound"] * (1 + 1e-9) + 1e-12
            worst = max(worst, c["error"] / c["bound"])
    assert n_sub >= 6 and worst > 0.02


def test_p3_cascade_isolates_the_dead_zone_and_vanishes_without_one():
    rng = np.random.default_rng(15)
    m = _book(rng, 40)
    m[:, 1] *= 10.0 / m[:, 1].sum()
    deep = {"X": 2e4, "Y": 4e7, "f": 0.003, "psi": 0.5, "X0": 2e4, "a": 0.8, "tau": 0.0}
    c = M.p3_cascade_case(m, m, 0.2, deep)                     # no dead zone, sales tiny against the pool: P2 is the resolved impact
    assert c["eps_slope"] == 0.0 and c["eps_dead_zone_pure"] == 0.0 and c["error"] < 1e-6 and c["eps_linearization"] < 1e-6
    assert c["D_model"] == c["D_p2_true_book"]
    dz = M.p3_cascade_case(m, m, 0.2, dict(deep, tau=0.004))
    k = M.transmission_k(0.5, 0.003, 2e4, 2e4)
    assert dz["eps_first_order"] == pytest.approx(k * 0.004 / (1 + k))
    assert dz["eps_dead_zone_pure"] <= 1.02 * dz["eps_first_order"]
    assert dz["D_world"] <= dz["D_resolved_no_dead_zone"] + 1e-12            # a dead zone only holds impact back here
    assert dz["error_dead_zone_pure"] <= dz["eps_first_order"] / (1 - dz["lambda_hat"]) * 1.02
    assert dz["bound"] >= dz["error"] and dz["subcritical"] and dz["phi_tilde_monotone"]
    empty = M.p3_cascade_case(m, np.zeros((0, 2)), 0.2, dict(deep, tau=0.004))      # a model with no positions predicts the shock
    assert empty["D_model"] == 0.2 and empty["eta2"] == pytest.approx(float(m[:, 1].sum()), rel=1e-6)
    assert empty["error"] <= empty["bound"]
    shared = {}                                                # a shared cache changes nothing
    again = [M.p3_cascade_case(m, m, sh, dict(deep, tau=0.004), cache=shared) for sh in (0.2, 0.3)]
    assert again[0] == dz and len(shared["dead_zone"]) == len(m) and again[1] == M.p3_cascade_case(m, m, 0.3, dict(deep, tau=0.004))


# ---- P4 -----------------------------------------------------------------------------------
def test_p4_capacity_is_where_the_marginal_price_meets_the_bonus_adjusted_oracle():
    from wmcredit.agents.liquidator import optimal_sale
    rng = np.random.default_rng(16)
    for _ in range(200):
        X, p, f = float(10 ** rng.uniform(2, 5)), float(rng.uniform(100, 4000)), float(rng.choice([0.0005, 0.003, 0.01]))
        b, oracle = float(rng.uniform(0.02, 0.15)), p * float(rng.uniform(0.85, 1.1))
        cs = M.capacity_c_star(X, X * p, f, b, oracle)
        pool = ConstantProductPool(X, X * p, f)
        assert cs == pytest.approx(optimal_sale(pool, oracle, b, float("inf")), rel=1e-12, abs=1e-12)
        if cs > 0:
            assert M.marginal_sell_price(X, X * p, f, cs) * (1 + b) / oracle == pytest.approx(1.0, rel=1e-9)
            eps = 1e-6 * cs                                   # the marginal price is the derivative of the pool's proceeds
            fd = (pool.quote_sell(cs + eps) - pool.quote_sell(cs - eps)) / (2 * eps)
            assert fd == pytest.approx(M.marginal_sell_price(X, X * p, f, cs), rel=1e-6)
            # profit is highest there: selling a little more or less earns less
            profit = lambda c: pool.quote_sell(c) - c * oracle / (1 + b)
            assert profit(cs) >= profit(0.9 * cs) and profit(cs) >= profit(1.1 * cs)
        else:
            assert M.marginal_sell_price(X, X * p, f, 0.0) * (1 + b) <= oracle * (1 + 1e-12)
    assert np.allclose(M.capacity_c_star(np.array([1e4, 1e4]), np.array([2e7, 2e7]), 0.003, 0.05, np.array([2000.0, 2200.0])),
                       [M.capacity_c_star(1e4, 2e7, 0.003, 0.05, 2000.0), 0.0])


def test_capacity_check_counts_violations():
    X, Y, f, b, p = 1e4, 2e7, 0.003, 0.05, 2000.0
    cs = M.capacity_c_star(X, Y, f, b, p)
    ok = M.capacity_check([0.1 * cs, cs, 0.5 * cs], X, Y, f, b, p, cap=[0.1 * cs, 2 * cs, 0.5 * cs])
    assert ok["n"] == 3 and ok["violations"] == 0 and ok["max_sale_over_c_star"] == pytest.approx(1.0)
    assert ok["min_marginal_ratio"] == pytest.approx(1.0, rel=1e-9)
    assert ok["depth_binding_share"] == pytest.approx(1 / 3) and ok["cap_binding_share"] == pytest.approx(2 / 3)
    bad = M.capacity_check([1.2 * cs, 0.5 * cs], X, Y, f, b, p)
    assert bad["violations"] == 1 and bad["violation_share"] == 0.5 and bad["min_marginal_ratio"] < 1 and math.isnan(bad["cap_binding_share"])
    # a pool already below the oracle by more than the bonus has no room: any sale there is a violation
    none = M.capacity_check([1.0], X, Y * 0.9, f, b, p)
    assert none["violations"] == 1 and none["max_sale_over_c_star"] == float("inf")
    empty = M.capacity_check([], X, Y, f, b, p)
    assert empty["n"] == 0 and empty["violations"] == 0


def _instrumented_crisis(world, st0, X, seed, depth=1.0, liquidator=None, record_pool=True):
    from wmcredit.data.synthetic_world import world_in_regime
    from wmcredit.sim.exogenous import DEFAULT_REGIMES
    from wmcredit.sim.simulator import Simulator
    w = world_in_regime(world, DEFAULT_REGIMES["crisis"])
    cfg = dataclasses.replace(w.cfg, dex_eth_reserve=w.cfg.dex_eth_reserve * depth)
    sim = Simulator(cfg, w.borrower, liquidator or w.liquidator, w.arbitrageur, w.price, w.gate)
    st = st0.copy()
    st.dex = ConstantProductPool(st.dex.x * depth, st.dex.y * depth, st.dex.fee)
    if record_pool:
        rec = M.instrument(sim, st)
    else:
        rec = M.RecordingLiquidator(sim.liquidator); sim.liquidator = rec
    rng = np.random.default_rng(seed)
    return rec, [sim.step(st, X[t], rng) for t in range(len(X))], st


def test_recorder_does_not_change_the_run_and_sees_every_liquidation(crisis):
    world, st0, X = crisis["world"], crisis["st0"], crisis["X"]
    # the fixture drew X from generator 12 and kept using it, so replay that stream
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    from wmcredit.data.synthetic_world import world_in_regime
    rng = np.random.default_rng(12)
    assert np.array_equal(sample_inputs(DEFAULT_REGIMES["crisis"], 400, rng), X)
    sim = world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator()
    st = st0.copy()
    rec = M.instrument(sim, st)
    logs = [sim.step(st, X[t], rng) for t in range(len(X))]
    ref_logs = crisis["logs"]
    assert [l.cex_price for l in logs] == [l.cex_price for l in ref_logs]              # identical, not merely close
    assert [l.liq_collateral for l in logs] == [l.liq_collateral for l in ref_logs]
    assert [l.n_liq for l in logs] == [l.n_liq for l in ref_logs] and st.dex.x == crisis["end"].dex.x
    tab = rec.table()
    assert len(tab["sale"]) == sum(l.n_liq for l in logs) > 20
    assert rec.eligible_calls == sum(int(l.eligible.sum()) for l in logs)
    for l in logs:                                                                     # per step, the recorded sales are the logged collateral sold
        assert tab["sale"][tab["t"] == l.t - 1].sum() == pytest.approx(l.liq_collateral, rel=1e-12, abs=1e-12)
    assert np.allclose(tab["sale"], tab["implied_sale"], rtol=1e-10, atol=1e-12)
    assert np.all(tab["sale"] <= tab["cap"] * (1 + 1e-12))
    c = M.capacity_check(tab["sale"], tab["X"], tab["Y"], tab["f"], tab["bonus"], tab["p_oracle"], tab["cap"])
    assert c["violations"] == 0 and c["min_marginal_ratio"] >= 1 - 1e-9 and c["n"] == len(tab["sale"])
    assert rec.fitted == world.liquidator.fitted


def test_recorded_reserves_are_the_ones_each_sale_saw(crisis):
    """Several liquidations can land in one step. Each must be checked against
    the pool after the sales before it, not the pool at the start of the step."""
    rec, logs, _ = _instrumented_crisis(crisis["world"], crisis["st0"], crisis["X"], seed=21, depth=0.05)
    rows = [r for r in rec.rows if "sale" in r]
    multi = 0
    for a, b in zip(rows[:-1], rows[1:]):
        assert a["X_at_sale"] == a["X"] and a["Y_at_sale"] == a["Y"]                   # nothing traded between the decision and the sale
        if a["t"] == b["t"]:
            multi += 1
            assert b["X"] == pytest.approx(a["X"] + a["sale"], rel=1e-12)              # the next liquidator saw the pool after this sale
    assert multi > 5


def test_p4_holds_in_a_shallow_pool_and_the_blind_control_breaks_it(crisis):
    sys.path.insert(0, EXPERIMENTS)
    from run_m3_learned import SlippageBlindLiquidator
    world, st0, X = crisis["world"], crisis["st0"], crisis["X"]
    out = {}
    for name, liq in (("gated", None), ("blind", SlippageBlindLiquidator())):
        rec, _, _ = _instrumented_crisis(world, st0, X, seed=22, depth=0.02, liquidator=liq)
        t = rec.table()
        out[name] = M.capacity_check(t["sale"], t["X"], t["Y"], t["f"], t["bonus"], t["p_oracle"], t["cap"])
    assert out["gated"]["n"] > 20 and out["gated"]["violations"] == 0 and out["gated"]["min_marginal_ratio"] >= 1 - 1e-9
    assert out["gated"]["depth_binding_share"] > 0                 # pool depth, not the close factor, stops some sales
    assert out["blind"]["violations"] > 10 and out["blind"]["min_marginal_ratio"] < 1
    # with a plain pool the recorder falls back to the sale implied by the debt covered
    rec, logs, _ = _instrumented_crisis(world, st0, X, seed=22, depth=1.0, record_pool=False)
    t = rec.table()
    assert len(t["sale"]) == sum(l.n_liq for l in logs) and np.array_equal(t["sale"], t["implied_sale"])


# ======================================================================== the experiment
def test_m3_config_is_frozen_with_the_multiseed_protocol(tmp_path):
    sys.path.insert(0, EXPERIMENTS)
    import m3_config
    from protocol_config import CONFIG, MULTISEED_SECTIONS
    h = m3_config.freeze_m3(str(tmp_path))
    assert h == m3_config.m3_hash() and m3_config.freeze_m3(str(tmp_path)) == h         # a second call with the same protocol is fine
    saved = json.load(open(tmp_path / "config_frozen.json"))
    assert saved["hash"] == h and saved["config"]["m3"] == json.loads(json.dumps(m3_config.M3))
    assert all(saved["config"][k] == json.loads(json.dumps(CONFIG[k])) for k in MULTISEED_SECTIONS)
    assert set(m3_config.M3["pass_rules"]) >= {"S1", "S3", "S2_via_M1", "S4", "P2_impulse", "P3_impulse", "P3_cascade", "P4"}
    old = m3_config.M3["tolerances"]["p2_slope_rel"]
    try:                                                                                 # any change to the protocol changes the hash
        m3_config.M3["tolerances"]["p2_slope_rel"] = old * 2
        assert m3_config.m3_hash() != h
        with pytest.raises(SystemExit):
            m3_config.freeze_m3(str(tmp_path))
    finally:
        m3_config.M3["tolerances"]["p2_slope_rel"] = old
    assert m3_config.m3_hash() == h


def test_experiment_runs_end_to_end_and_every_verdict_passes(tmp_path, monkeypatch):
    """The whole script on a small world, with the true agents standing in for
    trained arms so no training is needed. Every M3 statement must pass."""
    sys.path.insert(0, EXPERIMENTS)
    import m3_config
    import pipeline as P
    import run_m3_learned as R

    class _Arm:                                    # what pipeline.make_model reads from a trained arm
        def __init__(self, world):
            self.borrower, self.liquidator, self.arbitrageur = world.borrower, world.liquidator, world.arbitrageur
            self.price, self.gate = world.price, world.gate

        def types(self):
            return None

    small = {"n": 40, "T_train": 200, "T_crisis": 160, "H": 48, "em_rounds": 1, "seq_steps": 50, "n_samples": 2, "n_placebo": 2, "n_crisis": 2}
    monkeypatch.setattr(P, "sizes", lambda quick: small)
    monkeypatch.setattr(P, "load_or_train", lambda smoke, cache, sz, seed, data, k1_modes=("sparse",):
                        ({g: _Arm(data["world"]) for g in ("sparse", "dense", "none")}, {"sparse": _Arm(data["world"])}))
    for key, val in (("n_shocks", 4), ("horizons", [0, 24]), ("lambda_targets", [0.7]), ("impulse_reps", 1),
                     ("impulse_sale_shares", [0.003, 0.03]), ("regression_horizons", [1, 6]), ("depth_scales", [1.0, 0.02])):
        monkeypatch.setitem(m3_config.M3, key, val)
    res = [R.seed_job((seed, True, None, str(tmp_path))) for seed in (0, 1)]
    lines, verdicts = R.report(res, [0, 1], "test", "quick")
    assert len(verdicts) == 12
    failed = [(n, d) for n, ok, d in verdicts if not ok]
    assert not failed, failed
    # the verdicts can fail: break one number at a time and the matching rule must turn
    import copy as _copy

    def broken(path, value):
        bad = _copy.deepcopy(res)
        node = bad[0]["summary"]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        return {n for n, ok, _ in R.report(bad, [0, 1], "test", "quick")[1] if not ok}

    assert broken(("smoothing", "one_shot", "0.01", "violations"), 1) == {"S1"}
    assert broken(("smoothing", "map", "0.01", "floor_violations"), 1) == {"S3"}
    assert broken(("smoothing", "cascade", "native", "0.01", "violations"), 2) == {"S2 through M1 Theorem 1"}
    assert broken(("smoothing", "s4_ratio", "native"), float("nan")) == {"S4, native pool"}
    assert broken(("impulse", "wm_sparse", "p2_pass"), 0.0) == {"P2, simulator against formula"}
    assert broken(("impulse", "wm_sparse", "p3_pass"), 0.0) == {"P3, shortfall in the simulator"}
    assert "Fitted psi has the sign of an impact" in broken(("impulse", "wm_dense"), {"skipped_wrong_sign": 1.0})
    assert broken(("p3_cascade", "wm_none", "0.7", "violations"), 1) == {"P3, cascade bound"}
    assert broken(("p4", "wm_sparse", "violations"), 3) == {"P4, profit-gated liquidators"}
    assert broken(("p4", "instrumented_run_identical"), 0.0) == {"P4, the recorder leaves the run unchanged"}
    assert broken(("p4", "blind_control_depth_0.02", "violations"), 0) == {"P4, slippage-blind control must exceed c*"}
    assert R._strict_max([1e-4, float("nan")]) != R._strict_max([1e-4, float("nan")]) and math.isnan(R._strict_max([]))       # nan, so a rule on it fails
    S = res[0]["summary"]
    assert S["params"]["wm_sparse"]["psi"] == -0.5 and S["params"]["truth"]["k"] == pytest.approx(0.5 * 0.997 / 1.997)
    assert S["p4"]["instrumented_run_identical"] == 1.0 and S["p4"]["truth_depth_1"]["n"] > 0
    assert S["smoothing"]["cascade"]["native"]["0.02"]["n"] == 2 * 2 * 4 and S["smoothing"]["cascade"]["0.7"]["0.0001"]["n"] == 2 * 2 * 2
    text = "\n".join(lines)
    assert "## Verdicts" in text and "FAIL" not in text and chr(8212) not in text
    json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))       # the results serialise
