from wmcredit.protocol.smooth import smooth_checks, outcome_error, outcome_error_bound, smooth_indicator, exact_indicator
import numpy as np


def test_smooth_bounds_hold():
    r = smooth_checks(n_cases=40)
    assert r["pass"], r


def test_smooth_converges_to_exact():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 0.5, 3000)
    w = rng.exponential(1.0, 3000)
    errs = [outcome_error(x, w, h) for h in (1e-1, 1e-2, 1e-3)]
    assert errs[0] > errs[1] > errs[2]
    assert np.allclose(smooth_indicator(x, 1e-6), exact_indicator(x), atol=1e-6)
