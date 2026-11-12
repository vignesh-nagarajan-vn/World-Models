"""Metric identities and the cascade utilities, including a cross-check of
the fixed-point solver against the repository's own cascade_checks.lfp."""
import math
import os
import sys

import numpy as np
import pytest

from wmcredit.eval.metrics import crps, hill, cvar, ks_upper, jump_frequency
from wmcredit.eval.cascades import cluster_cascades, cascade_counts, forced_sale_curve, map_error, least_fixed_point, lambda_hat


def test_crps_gaussian_closed_form():
    rng = np.random.default_rng(0)
    mu, sd, y = 1.0, 2.0, 2.5
    s = rng.normal(mu, sd, 200_000)
    z = (y - mu) / sd
    from math import erf, sqrt, pi, exp
    Phi = 0.5 * (1 + erf(z / sqrt(2))); phi = exp(-0.5 * z * z) / sqrt(2 * pi)
    closed = sd * (z * (2 * Phi - 1) + 2 * phi - 1 / sqrt(pi))
    assert abs(crps(s, y) - closed) < 0.01


def test_crps_zero_for_point_mass_at_truth():
    assert crps(np.full(100, 3.0), 3.0) == 0.0
    assert crps(np.full(100, 3.0), 4.0) == pytest.approx(1.0)


def test_hill_recovers_pareto_index():
    rng = np.random.default_rng(1)
    for alpha in (1.5, 3.0):
        x = (1 - rng.random(200_000)) ** (-1 / alpha)        # Pareto(alpha)
        assert abs(hill(x, 20_000) - alpha) / alpha < 0.05


def test_cvar_uniform():
    x = np.linspace(0, 1, 100_001)
    assert abs(cvar(x, 0.99) - 0.995) < 1e-3


def test_ks_upper_identity_and_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(size=50_000)
    assert ks_upper(a, a) == 0.0
    assert ks_upper(a, a + 1.0) > 0.1
    assert jump_frequency(np.array([0, 1, 2, 3]), 1.5) == 0.5


def test_cluster_cascades_by_quiet_gap():
    ev = np.array([[1, 1.0], [2, 2.0], [3, 3.0], [20, 5.0], [22, 1.0], [40, 7.0]])
    assert cluster_cascades(ev, quiet_gap=6).tolist() == [6.0, 6.0, 7.0]
    assert cascade_counts(ev, quiet_gap=6).tolist() == [3, 2, 1]
    assert cluster_cascades(ev, quiet_gap=100).tolist() == [19.0]


def test_forced_sale_curve_and_map_error():
    m = np.array([[0.1, 1.0], [0.3, 2.0]])
    assert forced_sale_curve(m, np.array([0.0, 0.1, 0.2, 0.3, 1.0])).tolist() == [0.0, 1.0, 1.0, 3.0, 3.0]
    m2 = np.array([[0.1, 1.0], [0.3, 2.5]])
    assert map_error(m, m2) == pytest.approx(0.5)
    assert lambda_hat(m, 1.0, 0.0, 0.5, h=0.05) > 0


# tests/ sits at ml-contributions/w1-w2-b1/tests, three levels below the repository root.
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "math-derivations"))


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "cascade_checks.py")), reason="repo not available")
def test_least_fixed_point_matches_repo_solver():
    """The experiments' D* must equal the repo's exact lfp on atomic books with
    linear impact (phi(v) = L v)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cascade_checks_mod", os.path.join(REPO, "cascade_checks.py"))
    src = open(os.path.join(REPO, "cascade_checks.py")).read()
    # import only the Book/lfp definitions (the module runs its checks on import)
    ns = {}
    exec(src.split("results = []")[0], ns)
    Book, lfp = ns["Book"], ns["lfp"]
    rng = np.random.default_rng(3)
    for _ in range(100):
        n = int(rng.integers(3, 40))
        drops = rng.uniform(0, 2, n); masses = rng.exponential(0.05, n)
        L, delta = float(rng.uniform(0.2, 2.0)), float(rng.uniform(0.0, 1.0))
        book = Book(drops, masses)
        ours = least_fixed_point(np.stack([drops, masses], 1), delta, lambda v: L * v)
        assert abs(ours - lfp(book, delta, L)) < 1e-9


# ---- added after the adversarial review -------------------------------------
def test_map_error_with_lower_limit_counts_offset_below_lo():
    ma = np.array([[0.1, 1.0]]); mb = np.array([[0.1, 2.0]])
    assert map_error(ma, mb, lo=0.5) == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    for _ in range(50):
        a = np.stack([rng.uniform(0, 2, 7), rng.exponential(1, 7)], 1); b = np.stack([rng.uniform(0, 2, 5), rng.exponential(1, 5)], 1)
        lo = float(rng.uniform(0, 2))
        grid = np.linspace(lo, 2.5, 20001)
        brute = np.max(np.abs(forced_sale_curve(a, grid) - forced_sale_curve(b, grid)))
        assert map_error(a, b, lo=lo) >= brute - 1e-9


def test_least_fixed_point_raises_when_cap_binds():
    m = np.array([[0.1, 0.2], [0.2, 0.2], [0.3, 0.2]])
    phi = lambda v: 1.0 * v
    assert least_fixed_point(m, 0.15, phi) > 0.3
    with pytest.raises(RuntimeError):
        least_fixed_point(m, 0.15, phi, max_rounds=1)


def test_corollary1_bound_holds_on_random_books():
    from wmcredit.eval.cascades import corollary1_bound
    rng = np.random.default_rng(6)
    checked = 0
    for _ in range(60):
        n = int(rng.integers(20, 80))
        drops = rng.uniform(0, 1.5, n); mass = rng.exponential(0.01, n)
        m_true = np.stack([drops, mass], 1)
        keep = rng.random(n) > 0.15
        m_model = m_true[keep]
        L = float(rng.uniform(0.2, 1.5)); shock = float(rng.uniform(0.02, 0.5))
        phi = lambda v: L * v
        err = abs(least_fixed_point(m_true, shock, phi) - least_fixed_point(m_model, shock, phi))
        c1 = corollary1_bound(m_true, m_model, shock, L, h=0.01)
        if c1["subcritical"]:
            assert err <= c1["bound"] + 1e-9
            checked += 1
    assert checked >= 10
