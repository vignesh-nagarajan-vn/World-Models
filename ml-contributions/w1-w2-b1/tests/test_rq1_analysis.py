"""G1 outcome check, E1 split and overlap diagnostic (items 3 and 4), on
series and synthetic proposals whose effects are known."""
import math

import numpy as np
import pytest

from wmcredit.eval.outcome_check import (Proposal, daily_outcomes, outcome_check, placebo_days, proposals_from_param_events,
                                         proposals_from_schedule, window_effect)
from wmcredit.eval.intervention import (Window, across_events, density_ratio_chi2, evaluate_event, placebo_p,
                                        reference_observations, window_overlap)
from wmcredit.eval.stats import (aggregate, benjamini_hochberg, flatten, fmt, paired_summary, summarize, t_interval)

G1 = {"pre_days": 30, "post_days": 30, "buffer_days": 5, "alpha": 0.10, "bh_q": 0.10, "outcomes": ["a", "b"],
      "pass_min_bh": 3, "pass_binomial_alpha": 0.05, "max_placebos": 200, "min_placebos": 19}


# ---- stats helpers ---------------------------------------------------------------------
def test_t_interval_and_summaries():
    m, lo, hi = t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and math.isclose(hi - m, 2.7764451 * math.sqrt(2.5 / 5), rel_tol=1e-6) and math.isclose(m - lo, hi - m)
    s = summarize([1.0, float("nan"), 3.0, None])
    assert s["n"] == 2 and s["n_missing"] == 2 and s["mean"] == 2.0
    assert math.isnan(t_interval([4.2])[1]) and "n=1" in fmt(summarize([4.2]))
    p = paired_summary([2.0, 3.1, 4.0, 5.2, 6.1], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert p["excludes_zero"] and abs(p["mean"] - 1.08) < 1e-9
    assert not paired_summary([1.0, 2.0, 3.0], [1.5, 1.5, 3.2])["excludes_zero"]


def test_flatten_aggregate_and_bh():
    tree = {"a": {"b": 1.0, "c": [1, 2, 3], "d": "skip", "e": [{"x": 1}]}, "f": True}
    f = flatten(tree, names={3: ["u", "v", "w"]})
    assert f == {"a/b": 1.0, "a/c/u": 1.0, "a/c/v": 2.0, "a/c/w": 3.0, "f": 1.0}
    agg = aggregate([{"m": 1.0, "k": 2.0}, {"m": 3.0}])
    assert agg["m"]["mean"] == 2.0 and agg["k"]["n"] == 1 and agg["k"]["n_missing"] == 1
    # BH by hand: sorted p 0.001, 0.02, 0.04, 0.5 against 0.025, 0.05, 0.075, 0.1 -> three rejections
    assert benjamini_hochberg([0.5, 0.001, 0.04, 0.02], 0.10).tolist() == [False, True, True, True]
    assert benjamini_hochberg([0.2, float("nan"), 0.9], 0.10).tolist() == [False, False, False]


# ---- G1 ----------------------------------------------------------------------------------
def ar_series(T, rng, rho=0.6, sd=1.0):
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + sd * rng.standard_normal()
    return x


def test_daily_outcomes_by_hand():
    y = np.zeros((48, 11))
    y[:, 0] = np.log1p(100.0)                 # 100 USD liquidated every hour
    y[:, 3] = 0.5
    y[:24, 4], y[24:, 4] = np.log(1000.0), np.log(1100.0)
    y[:, 6] = np.r_[np.full(24, 1.2), np.full(24, 1.1)]
    d = daily_outcomes(y, 24)
    assert np.allclose(d["liq_volume"], [2400.0, 2400.0]) and np.allclose(d["utilization"], 0.5)
    assert np.allclose(d["borrow_growth"], [0.0, np.log(1.1)]) and np.allclose(d["hf_q05"], [1.2, 1.1])
    assert len(daily_outcomes(y[:47], 24)["liq_volume"]) == 1          # whole days only


def test_window_effect_and_placebo_days():
    x = np.r_[np.zeros(40), np.ones(40)]
    assert window_effect(x, 40, 30, 30) == 1.0 and window_effect(x, 45, 30, 30) == pytest.approx(1 - 5 / 30)
    assert math.isnan(window_effect(x, 10, 30, 30)) and math.isnan(window_effect(x, 60, 30, 30))
    pl = placebo_days(400, [200], 30, 30, 5, 10**6)
    assert pl.min() == 30 and pl.max() == 370
    assert not np.any((pl > 200 - 35) & (pl < 200 + 35)) and 165 in pl and 235 in pl
    assert len(placebo_days(400, [200], 30, 30, 5, 50)) == 50


def test_outcome_check_detects_known_shifts_and_controls_false_passes():
    days = [150, 300, 450, 600, 750]
    passed_null = passed_alt = 0
    reps = 40
    for r in range(reps):
        rng = np.random.default_rng(r)
        null = {"a": ar_series(900, rng), "b": ar_series(900, rng)}
        props = [Proposal(f"p{i}", d) for i, d in enumerate(days)]
        res0 = outcome_check(null, props, G1)
        passed_null += res0["summary"]["passed"]
        alt = {k: v.copy() for k, v in null.items()}
        for i, d in enumerate(days):
            alt["a"][d:] += 2.5 * (1 if i % 2 == 0 else -1)          # a level shift of 2.5 innovation sd, alternating sign
        res1 = outcome_check(alt, props, G1)
        passed_alt += res1["summary"]["passed"]
        if r == 0:
            assert res1["summary"]["n_tested"] == 5 and res1["summary"]["can_pass"]
            eff = [p["outcomes"]["a"]["effect"] for p in res1["proposals"]]
            assert np.all(np.abs(np.abs(eff) - 2.5) < 1.6) and np.sign(eff).tolist() == [1, -1, 1, -1, 1]
            assert sum(p["bh_reject"] for p in res1["proposals"]) >= 3
    assert passed_null <= 2                   # the rule needs 3 BH rejections of 5 under the null
    assert passed_alt >= 36


def test_outcome_check_refuses_what_it_cannot_assess():
    rng = np.random.default_rng(0)
    series = {"a": ar_series(300, rng), "b": ar_series(300, rng)}
    # proposals 40 days apart: every window overlaps another, and no placebo date is left
    res = outcome_check(series, [Proposal(f"p{i}", d) for i, d in enumerate([60, 100, 140, 180, 220])], G1)
    assert res["summary"]["n_tested"] == 0 and not res["summary"]["passed"]
    assert {p["reason"] for p in res["proposals"]} == {"window overlaps another proposal"}
    # one proposal near the start, one unclean, one fine but with too few placebo dates for alpha
    res = outcome_check(series, [Proposal("early", 10), Proposal("dirty", 150, clean=False)], {**G1, "min_placebos": 5})
    reasons = {p["id"]: p.get("reason") for p in res["proposals"]}
    assert reasons == {"early": "window leaves the series", "dirty": "not a clean proposal"}
    res = outcome_check(series, [Proposal("p", 150)], {**G1, "max_placebos": 8, "min_placebos": 5})
    assert res["summary"]["n_tested"] == 1 and not res["summary"]["can_pass"] and "cannot be assessed" in res["summary"]["decision"]
    with pytest.raises(ValueError):
        outcome_check({"zzz": series["a"]}, [Proposal("p", 150)], G1)


def test_outcome_check_anticipation_window():
    rng = np.random.default_rng(1)
    x = ar_series(900, rng, sd=0.3)
    x[400:] += 3.0                              # the shift starts at the announcement, 10 days before execution
    res = outcome_check({"a": x, "b": ar_series(900, rng)}, [Proposal("p", 410, announce_day=400)], G1)
    ant = res["proposals"][0]["anticipation"]["a"]
    assert ant["days"] == 10 and ant["effect"] > 2.0 and ant["p"] < 0.05


def test_proposals_from_schema_events_and_schedule():
    t0 = 1_600_000_000
    evs = [{"protocol": "aave_v2", "type": "param", "timestamp": t0 + 86400 * 12 + 5, "tx": "0xaa", "asset": "WETH", "parameter": "ltv", "new": 1},
           {"protocol": "aave_v2", "type": "param", "timestamp": t0 + 86400 * 12 + 5, "tx": "0xaa", "asset": "WETH", "parameter": "liquidation_threshold", "new": 1},
           {"protocol": "aave_v2", "type": "deposit", "timestamp": t0, "user": "u", "asset": "WETH", "amount": 1},
           {"protocol": "compound_v2", "type": "param", "timestamp": t0 + 86400 * 3, "symbol": "cETH", "parameter": "collateral_factor", "new": 1}]
    ps = proposals_from_param_events(evs, t0)
    assert [(p.day, p.market, p.parameters) for p in ps] == [(3, "cETH", ("collateral_factor",)), (12, "WETH", ("liquidation_threshold", "ltv"))]
    from wmcredit.protocol.params import ParamChange, ParameterSchedule
    sch = ParameterSchedule([ParamChange(t0 + 86400 * 7, 1, "compound_v2", "0xc", "cETH", "collateral_factor", 0.75, 0.7, "0x1", "prop 9", True),
                             ParamChange(t0 + 86400 * 7, 1, "compound_v2", "0xd", "cDAI", "collateral_factor", 0.75, 0.7, "0x1", "prop 9", True),
                             ParamChange(t0 + 86400 * 20, 2, "compound_v2", "0xc", "cETH", "reserve_factor", 0.1, 0.2, "0x2", "", False)])
    ps = proposals_from_schedule(sch, t0, "compound_v2")
    assert len(ps) == 1 and ps[0].id == "prop 9" and ps[0].day == 7
    assert len(proposals_from_schedule(sch, t0, clean_only=False)) == 2


# ---- chi-squared by classifier (Proposition 4) -------------------------------------------------
def test_density_ratio_chi2_gaussian_closed_form():
    rng = np.random.default_rng(0)
    d = 4
    ref = rng.standard_normal((8000, d))
    for shift, tol in ((0.0, 0.05), (0.5, 0.12), (1.0, 0.6)):
        m = np.zeros(d); m[0] = shift
        tgt = rng.standard_normal((4000, d)) + m
        r = density_ratio_chi2(ref, tgt, {"max_ref": 8000, "max_target": 4000}, seed=1)
        truth = math.exp(shift ** 2) - 1.0            # chi2(N(m, I) || N(0, I))
        assert abs(r["chi2"] - truth) <= tol + 0.25 * truth, (shift, r["chi2"], truth)
        assert r["chi2_clipped"] <= r["chi2"] + 1e-12
        assert r["off_support_share"] < 0.01 and r["shifted_constant_features"] == []
    assert density_ratio_chi2(ref, rng.standard_normal((4000, d)) + 1.0, seed=2)["auc"] > 0.8


def test_density_ratio_flags_what_chi2_cannot_express():
    rng = np.random.default_rng(1)
    ref = np.concatenate([rng.standard_normal((3000, 2)), np.full((3000, 1), 0.825)], 1)
    tgt = np.concatenate([rng.standard_normal((1000, 2)), np.full((1000, 1), 0.80)], 1)
    r = density_ratio_chi2(ref, tgt, names=["x", "y", "lt"])
    assert r["shifted_constant_features"] == ["lt"] and r["constant_features"] == ["lt"]
    assert r["chi2"] < 0.2                                       # the classifier does not see the constant column
    same = density_ratio_chi2(ref, np.concatenate([rng.standard_normal((1000, 2)), np.full((1000, 1), 0.825)], 1), names=["x", "y", "lt"])
    assert same["shifted_constant_features"] == []
    far = tgt.copy(); far[:300, 0] += 12.0                       # 30% of the target far outside the reference range
    r = density_ratio_chi2(ref, far, names=["x", "y", "lt"])
    assert 0.25 < r["off_support_share"] < 0.35 and r["off_support_by_feature"]["x"] > 0.25
    assert math.isnan(density_ratio_chi2(ref, tgt[:5])["chi2"])


def test_window_overlap_blocks_and_factor():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal((6000, 3))
    H = 40
    step = np.repeat(np.arange(H), 60)
    same = rng.standard_normal((H * 60, 3))
    moved = same.copy(); moved[step >= 20, 0] += 1.5              # the second half of the window drifts away
    a = window_overlap(ref, same, step, H, {"blocks": 4})
    b = window_overlap(ref, moved, step, H, {"blocks": 4})
    assert a["factor"] < 1.15 and len(a["chi2_blocks"]) == 4
    assert b["factor"] > 1.5 * a["factor"] and max(b["chi2_blocks"][2:]) > 5 * max(max(b["chi2_blocks"][:2]), 0.05)


def test_placebo_p_formula():
    assert placebo_p(5.0, np.array([1.0, -2.0, 3.0, -4.0])) == 1 / 5
    assert placebo_p(3.0, np.array([1.0, -2.0, 3.0, -4.0])) == 3 / 5          # ties count against rejection
    assert placebo_p(0.0, np.array([1.0, 2.0])) == 1.0


# ---- E1 on synthetic events with known effects ---------------------------------------------------
@pytest.fixture(scope="module")
def small_events():
    from wmcredit.data.synthetic_events import Scenario, SCENARIOS, simulate_event
    kw = dict(n=40, H=24, n_placebo=39, n_truth=12)
    return {"null": simulate_event(Scenario("null"), seed=3, **kw),
            "strong": simulate_event(Scenario("strong", level_post=4.0), seed=3, **kw),
            "poor": simulate_event(SCENARIOS["poor_overlap"], seed=3, **kw)}


@pytest.fixture(scope="module")
def small_evals(small_events):
    """Each event evaluated once; the tests below read these."""
    from wmcredit.data.synthetic_events import OBS_NAMES
    from wmcredit.world_model import OUTCOMES
    out = {}
    for k, ed in small_events.items():
        out[k] = evaluate_event(ed.model, ed.event, ed.placebos, ed.ref_obs, OUTCOMES, n_samples=5, seed=0, obs_names=OBS_NAMES,
                                n_overlap_placebos=5, obs_col_variants={"policy_inputs": [0, 1, 9]})
    return out


def test_event_generator_truth_is_consistent(small_events):
    null, strong = small_events["null"], small_events["strong"]
    assert np.allclose(null.truth["behavioral"], 0) and np.allclose(null.truth["behavioral_causal"], 0)
    assert np.allclose(null.truth["total"], null.truth["composition"])
    assert np.allclose(strong.truth["total"], strong.truth["composition"] + strong.truth["behavioral"])
    assert strong.truth["behavioral"][3] < 0 and np.allclose(strong.truth["behavioral"], strong.truth["behavioral_causal"])
    assert len(null.placebos) == 39 and null.event.X.shape == (24, 6) and null.ref_obs.shape[1] == 15
    assert null.event.params_new.lt[0] == 0.80 and null.placebos[0].params_new is None
    # the windows tile the history without overlap, ending at the event
    assert null.t_event == 12 + 39 * 24 and null.level.max() == 0 and strong.level[strong.t_event:].min() == 4.0


def test_confounded_scenarios_separate_what_happened_from_what_was_caused():
    from wmcredit.data.synthetic_events import SCENARIOS, simulate_event
    ed = simulate_event(SCENARIOS["confounder_at_event"], n=30, H=12, n_placebo=4, seed=1, n_truth=6)
    assert not ed.scenario.causal_behavior_change
    assert np.allclose(ed.truth["behavioral_causal"], 0) and abs(ed.truth["behavioral"][3]) > 0     # behavior moved, the change did not move it
    assert ed.level[: ed.t_event].max() == 0 and ed.level[ed.t_event:].min() == 1.0
    per = simulate_event(SCENARIOS["confounder_persistent"], n=30, H=12, n_placebo=4, seed=1, n_truth=2)
    assert per.meta["mean_hidden_level_event"] >= per.level[: per.t_event].mean()                   # governance acted when the hidden variable was high
    ant = simulate_event(SCENARIOS["invariance_broken_anticipated"], n=30, H=12, n_placebo=10, seed=1, n_truth=2)
    assert ant.level[ant.t_event - 96] == 1.0 and ant.level[ant.t_event - 97] == 0.0
    lim = simulate_event(SCENARIOS["poor_overlap"], n=30, H=12, n_placebo=4, seed=1, n_truth=2)
    assert type(lim.model.borrower).__name__ == "SupportLimitedBorrower" and set(np.unique(lim.model.borrower.types)) <= {0, 1}


def test_e1_recovers_composition_and_detects_a_known_behavior_shift(small_events, small_evals):
    null, strong = small_evals["null"], small_evals["strong"]
    for ev, ed in ((null, small_events["null"]), (strong, small_events["strong"])):
        for j in (0, 3):                                           # liquidated volume, borrow volume
            # both sides are Monte Carlo means of a heavy-tailed outcome over a few paths, so the
            # check is loose here; run_rq1_checks.py measures the error over seeds
            err = abs(ev["composition"][j] - ed.truth["composition"][j])
            assert err <= 6.0 * ev["composition_se"][j] + 2.0 * ev["placebo_residual_sd"][j]
        assert ev["n_placebo"] == 39 and ev["smallest_attainable_p"] == pytest.approx(2 / 40)
        assert "unidentified_directions" in ev["flags"]            # the liquidation threshold never varied before the event
        assert any("never varied in training" in w for w in ev["warnings"])
        assert set(ev["placebo_p_studentized"]) == set(ev["placebo_p"]) and 0 < ev["p_bonferroni_studentized"] <= 1
    # the oracle model has no error, so the residual is the behavior plus noise
    assert abs(null["behavioral"][3]) < 0.5 * abs(strong["behavioral"][3])
    assert strong["placebo_p"]["borrow_volume"] <= 0.05 and strong["p_bonferroni"] <= 0.10
    sd = strong["placebo_residual_sd"][3]
    assert abs(strong["behavioral"][3] - small_events["strong"].truth["behavioral"][3]) < 3.0 * sd
    assert strong["behavioral"][3] < -2.0 * sd
    # the verdict is the test's answer unless an overlap flag withholds it
    for ev in (null, strong):
        blocked = {"off_support", "poor_overlap"} & set(ev["flags"])
        assert ev["verdict"].startswith("not assessable") == bool(blocked) and ev["assessable"] == (not blocked)
    if strong["assessable"]:
        assert strong["verdict"] == "behavior change detected"


def test_e1_verdict_without_overlap_and_with_too_few_placebos(small_events):
    from wmcredit.world_model import OUTCOMES
    ed = small_events["strong"]
    few = evaluate_event(ed.model, ed.event, ed.placebos[-6:], None, OUTCOMES, n_samples=4)
    assert few["verdict"] == "not assessable: too few placebos" and not few["assessable"]
    assert few["smallest_attainable_p"] == pytest.approx(2 / 7)
    assert few["flags"] == ["overlap_not_checked", "too_few_placebos"] and few["overlap"] is None
    assert any("not checked" in w for w in few["warnings"])
    # with enough placebos and the overlap check skipped, the verdict is the test's and says what it assumed
    ok = evaluate_event(ed.model, ed.event, ed.placebos[-19:], None, OUTCOMES, n_samples=4)
    assert ok["flags"] == ["overlap_not_checked"] and ok["verdict"] in ("behavior change detected", "no behavior change detected")


def test_e1_withholds_the_verdict_under_poor_overlap(small_events, small_evals):
    """The model is wrong where it has no data, the change pushes the book
    there, and no behavior changed. The analysis must not report a change."""
    ed, ev = small_events["poor"], small_evals["poor"]
    assert np.allclose(ed.truth["behavioral_causal"], 0)
    assert ev["verdict"].startswith("not assessable") and not ev["assessable"]
    assert {"off_support", "poor_overlap"} & set(ev["flags"])
    assert ev["overlap"]["event"]["off_support_share"] > ev["overlap"]["placebo_off_support_max"]
    assert set(ev["overlap_variants"]) == {"policy_inputs"} and ev["overlap_variants"]["policy_inputs"]["overlap"]["columns"] == ["log_hf", "borrow_rate", "gas"]
    assert ed.event.params_new.lt[0] == 0.45 and "model_min_log_hf" in ed.meta


def test_across_events_counts_and_rank_test(small_evals):
    evs = list(small_evals.values())
    a = across_events(evs)
    assert a["n_events"] == 3 and a["n_assessable"] == sum(e["assessable"] for e in evs)
    assert sum(a["verdicts"].values()) == 3 and a["verdicts"].get("behavior change detected", 0) == a["n_detected_single"]
    assert len(a["bh_reject"]) == a["n_assessable"] and a["n_detected_bh"] <= a["n_assessable"]
    assert a["residual_vs_overlap_spearman"]["n"] == 3
    # synthetic evals where the residual grows with the overlap factor
    fake = [{"assessable": True, "verdict": "no behavior change detected", "p_bonferroni": 0.5, "outcomes": ["liq_volume"],
             "residual": [float(k)], "placebo_residual_sd": [1.0], "overlap": {"event": {"factor": 1.0 + k}}} for k in range(6)]
    assert across_events(fake)["residual_vs_overlap_spearman"]["rho"] == pytest.approx(1.0)


def test_reference_observations_from_the_schema_dataset(small_events):
    ed = small_events["null"]
    assert np.array_equal(reference_observations(ed.actions, range(6)), ed.ref_obs)
    assert reference_observations(ed.actions, []).shape[1] == 9
