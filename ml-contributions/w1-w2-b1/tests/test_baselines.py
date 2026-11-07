"""B1 baselines: parameter recovery for Hawkes and GARCH on simulated data,
and shape/finite checks plus training-loss decrease for the sequence models."""
import numpy as np
import pytest
import torch

from wmcredit.baselines.hawkes import HawkesBaseline, HawkesFit
from wmcredit.baselines.garch import GARCHBaseline, GARCHFit
from wmcredit.baselines.rssm import RSSMBaseline, RSSMConfig
from wmcredit.baselines.transformer_wm import TransformerBaseline, TWMConfig
from wmcredit.baselines.abm import ABMBaseline
from wmcredit.baselines.common import aggregate_series, outcomes_from_y, Y_DIM
from wmcredit.data.synthetic_world import make_true_world, run_regime, build_book
from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
from wmcredit.world_model import OUTCOMES


def test_hawkes_recovers_parameters_from_its_own_simulation():
    h = HawkesBaseline()
    h.fit_ = HawkesFit(mu=0.05, alpha=0.6, beta=1.0, gamma=0.0, branching_ratio=0.6)
    h.marks = np.ones(10)
    ev = h.simulate(T=20_000.0, rng=np.random.default_rng(0))
    assert len(ev) > 1500
    f = HawkesBaseline().fit(ev, T=20_000.0).fit_
    assert abs(f.mu - 0.05) / 0.05 < 0.3
    assert abs(f.branching_ratio - 0.6) < 0.12
    assert abs(f.beta - 1.0) < 0.35


def test_garch_recovers_parameters_from_its_own_simulation():
    g = GARCHBaseline()
    g.fit_ = GARCHFit(mu=0.0, omega=2e-6, a=0.1, b=0.85, nu=5.0, k=1.0, c=0.0, q=1.0)
    g.s2_last = 2e-6 / 0.05
    r, v = g.simulate(20_000, 1.0, np.random.default_rng(1))
    f = GARCHBaseline().fit(r, v, np.ones_like(r)).fit_
    assert abs(f.a - 0.1) < 0.05 and abs(f.b - 0.85) < 0.08
    assert 3.0 < f.nu < 9.0
    assert abs(f.a + f.b - 0.95) < 0.05


@pytest.fixture(scope="module")
def synthetic_series():
    world, state = make_true_world(120, seed=4)
    logs, st = run_regime(world, state, DEFAULT_REGIMES["calm_2021"], 500, seed=5)
    y, u = aggregate_series(logs, state.params)
    return world, state, logs, y, u


def test_rssm_trains_and_predicts(synthetic_series):
    world, state, logs, y, u = synthetic_series
    m = RSSMBaseline(RSSMConfig(steps=60, seq_len=24, batch=16, hidden=32, groups=4, classes=4, embed=32))
    m.fit([(y, u)])
    out = m.predict_outcomes(y[:100], u[:100], u[100:160], debt0=float(np.exp(y[99, 4])), n_samples=5)
    assert out.shape == (5, len(OUTCOMES)) and np.isfinite(out).all()
    # the training loss falls over a few hundred steps
    losses = []
    Yt, Ut = [], []
    from wmcredit.baselines.common import make_windows, symlog
    a, b = make_windows(m.std.y(symlog(y)), m.std.u(u), 24)
    Yt, Ut = torch.tensor(a), torch.tensor(b)
    Zt = torch.tensor(m.std.is_zero(Yt.numpy()))
    with torch.no_grad():
        l0, _ = m.model.loss(Yt[:16], Ut[:16], Zt[:16])
    m.cfg.steps = 150
    m.fit([(y, u)])
    with torch.no_grad():
        l1, _ = m.model.loss(Yt[:16], Ut[:16], Zt[:16])
    assert float(l1) < float(l0)


def test_transformer_trains_and_predicts(synthetic_series):
    world, state, logs, y, u = synthetic_series
    m = TransformerBaseline(TWMConfig(steps=80, seq_len=24, batch=16, d_model=32, n_layers=1))
    m.fit([(y, u)])
    out = m.predict_outcomes(y[:100], u[:100], u[100:160], debt0=float(np.exp(y[99, 4])), n_samples=5)
    assert out.shape == (5, len(OUTCOMES)) and np.isfinite(out).all()


def test_abm_calibrates_and_rolls_out(synthetic_series):
    world, state, logs, y, u = synthetic_series
    X = sample_inputs(DEFAULT_REGIMES["calm_2021"], 300, np.random.default_rng(7))
    abm = ABMBaseline().calibrate(logs, state, X, seed=0)
    out = abm.rollout(state, X[:120], n_samples=3)
    assert out.shape == (3, len(OUTCOMES)) and np.isfinite(out).all()


def test_outcomes_from_y_roundtrip(synthetic_series):
    world, state, logs, y, u = synthetic_series
    from wmcredit.world_model import outcomes_of
    direct = outcomes_of(logs, state.debt[:, 1].sum())       # note: state was stepped in place by run_regime
    via_y = outcomes_from_y(y, state.debt[:, 1].sum())
    assert np.allclose(direct[[0, 2, 4]], via_y[[0, 2, 4]], rtol=1e-5, atol=1e-6)


# ---- added after the adversarial review -------------------------------------
def test_standardizer_constant_columns_scale_one():
    from wmcredit.baselines.common import Standardizer
    y = np.random.default_rng(0).normal(size=(100, 11)).astype(np.float32)
    u = np.random.default_rng(1).normal(size=(100, 9)).astype(np.float32); u[:, 6:] = [0.825, 0.8, 0.05]
    s = Standardizer(y, u)
    assert np.all(s.us[6:] == 1.0)
    assert abs(s.u(np.array([[0] * 6 + [0.80, 0.775, 0.05]], dtype=np.float32))[0, 6] + 0.025) < 1e-6


def test_outcomes_bad_debt_increment(synthetic_series):
    world, state, logs, y, u = synthetic_series
    from wmcredit.world_model import outcomes_of
    half = len(logs) // 2
    bad0 = logs[half - 1].bad_debt
    o = outcomes_of(logs[half:], state.debt[:, 1].sum(), bad0)
    assert o[1] == pytest.approx(logs[-1].bad_debt - bad0)
    assert np.allclose(o[[0, 2, 4]], outcomes_from_y(y[half:], state.debt[:, 1].sum())[[0, 2, 4]], rtol=1e-5, atol=1e-6)
