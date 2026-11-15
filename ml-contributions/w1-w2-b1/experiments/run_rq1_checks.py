"""RQ1 analysis checks on synthetic proposals with known effects.

  g1            the outcome check (eval/outcome_check.py) on long synthetic
                histories whose proposals have no effect, a composition effect
                only, or a behavior shift of known size; and, from the repo's
                event CSV, how many placebo dates the real proposal calendar
                leaves for a few window lengths
  e1            the composition / behavioral split with placebo tests and the
                overlap diagnostic (eval/intervention.py) on events with a
                known behavior shift, using the true pre-event policies as the
                model, so that the estimators are tested and not the training
  misspecified  the same analysis on worlds that break its assumptions
                (data/synthetic_events.py), classified by whether the answer is
                right, visibly withheld, or confidently wrong

Output: experiments/results/rq1_checks/{g1_e1,misspecified}.{json,md}.
Run:  python experiments/run_rq1_checks.py [--part g1_e1 misspecified] [--jobs 10]

Synthetic world only (except the calendar count, which reads event dates and
no outcomes). Nothing here is a paper result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from protocol_config import CONFIG, E1_SECTIONS, MISSPEC_SECTIONS, config_hash, freeze
from wmcredit.eval.stats import fmt, summarize

OUT = os.path.join(HERE, "results", "rq1_checks")
LEVEL = CONFIG["ci"]["level"]
POLICY_INPUTS = [0, 1, 9]          # log_hf, borrow_rate, gas: the inputs with nonzero weight in the true borrower
LIQ, BOR = 0, 3                    # indices of liq_volume and borrow_volume in world_model.OUTCOMES


def _event_job(args):
    name, sc_kwargs, seed, cfg = args
    import torch
    torch.set_num_threads(1)
    from wmcredit.data.synthetic_events import OBS_NAMES, SCENARIOS, Scenario, simulate_event
    from wmcredit.eval.intervention import evaluate_event
    from wmcredit.world_model import OUTCOMES
    sc = SCENARIOS[name] if sc_kwargs is None else Scenario(name, **sc_kwargs)
    t0 = time.time()
    ed = simulate_event(sc, n=cfg["n"], H=cfg["H"], n_placebo=cfg["n_placebo"], seed=seed)
    ev = evaluate_event(ed.model, ed.event, ed.placebos, ed.ref_obs, OUTCOMES, CONFIG["rq1_test"], CONFIG["rq1_overlap"],
                        cfg["n_samples"], seed, OBS_NAMES, cfg.get("n_overlap_placebos"),
                        obs_col_variants={"policy_inputs": POLICY_INPUTS})
    ev.pop("placebo_residuals")
    return {"world": name, "seed": seed, "causal_change": sc.causal_behavior_change, "truth": {k: v.tolist() for k, v in ed.truth.items()},
            "eval": ev, "meta": ed.meta, "seconds": time.time() - t0}


def _g1_job(args):
    label, level, lt_step, seed, cfg = args
    import torch
    torch.set_num_threads(1)
    from wmcredit.data.synthetic_events import simulate_proposal_history
    from wmcredit.eval.outcome_check import Proposal, daily_outcomes, outcome_check
    y, _, pdays, _ = simulate_proposal_history(n=cfg["g1_n"], days=cfg["g1_days"], n_proposals=cfg["g1_proposals"], seed=seed,
                                               effect_level=level, lt_step=lt_step)
    res = outcome_check(daily_outcomes(y, 24), [Proposal(f"p{i}", d) for i, d in enumerate(pdays)], CONFIG["g1"])
    return {"label": label, "seed": seed, "summary": res["summary"],
            "p": [r.get("p_bonferroni") for r in res["proposals"]],
            "effects": [{o: v["effect_over_noise"] for o, v in r["outcomes"].items()} for r in res["proposals"] if r["tested"]]}


def classify(causal_change: bool, verdict: str) -> str:
    if verdict.startswith("not assessable"):
        return "withheld"
    detected = verdict == "behavior change detected"
    if causal_change:
        return "right" if detected else "missed"
    return "false detection" if detected else "right"


def calendar_feasibility():
    """Placebo dates left by the real proposal calendar (dates only)."""
    csv = os.path.normpath(os.path.join(HERE, "..", "..", "rq1-governance-events", "out", "risk_parameter_changes.csv"))
    if not os.path.exists(csv):
        return None
    from wmcredit.protocol.params import ParameterSchedule
    from wmcredit.eval.outcome_check import placebo_days, proposals_from_schedule
    import datetime as dt
    t0 = int(dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    t1 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    T = (t1 - t0) // 86400
    rows = []
    for proto in ("aave_v2_main", "compound_v2"):
        sch = ParameterSchedule.from_csv(csv, [proto])
        clean = [p for p in proposals_from_schedule(sch, t0, proto) if 0 <= p.day < T]
        every = [p for p in proposals_from_schedule(sch, t0, proto, clean_only=False) if 0 <= p.day < T]
        first = min(p.day for p in every)
        for pre, post, buf in ((30, 30, 5), (14, 14, 3), (7, 7, 2)):
            # dates after the protocol's first recorded change, away from clean proposals / from any change
            a = placebo_days(T, [p.day for p in clean], pre, post, buf, 10**9)
            b = placebo_days(T, [p.day for p in every], pre, post, buf, 10**9)
            iso = sum(all(abs(q.day - p.day) >= pre + post for q in clean if q is not p) for p in clean)
            rows.append({"protocol": proto, "pre": pre, "post": post, "buffer": buf, "clean_proposals": len(clean), "all_change_dates": len(every),
                         "clean_with_no_other_clean_window_overlap": int(iso),
                         "placebo_days_clear_of_clean": int((a >= first).sum()), "placebo_days_clear_of_all": int((b >= first).sum())})
    return rows


def run_g1_e1(jobs: int):
    cfg = CONFIG["e1_synthetic"]
    h = freeze(OUT, E1_SECTIONS, "config_frozen_g1_e1.json")
    seeds = cfg["seeds"]
    e_jobs = [(f"level_{lv:g}", {"level_post": lv}, s, cfg) for lv in cfg["behavior_levels"] for s in seeds]
    g_jobs = [(f"behavior_level_{lv:g}", lv, 0.0, s, cfg) for lv in cfg["g1_levels"] for s in seeds[:5]]
    g_jobs += [("composition_only", 0.0, cfg["g1_lt_step"], s, cfg) for s in seeds[:5]]
    with Pool(jobs) as pool:
        e_res = pool.map(_event_job, e_jobs, chunksize=1)
        g_res = pool.map(_g1_job, g_jobs, chunksize=1)
    cal = calendar_feasibility()
    with open(os.path.join(OUT, "g1_e1.json"), "w") as f:
        json.dump({"protocol_hash": h, "e1": e_res, "g1": g_res, "calendar": cal}, f, indent=1)
    alpha = CONFIG["rq1_test"]["placebo_alpha"]
    L = ["# G1 and E1 on synthetic proposals with known effects", "",
         f"Protocol hash `{h}`. Synthetic world; these numbers test the analysis code and are not paper results.", "",
         "## E1: composition and behavioral split", "",
         f"{cfg['n']} addresses, window of {cfg['H']} hourly steps, {cfg['n_placebo']} placebo windows, {len(seeds)} seeds per row. The model is the true pre-event policy, "
         "so any error is the estimator's. A behavior level of s adds s times a fixed shift to the borrowers' action logits at execution.",
         f"Cells are means over seeds with {int(100 * LEVEL)}% t-intervals. Errors are estimate minus truth. The test detects when the Bonferroni placebo p over "
         f"{CONFIG['rq1_test']['primary_outcomes']} is at or below {alpha}.", "",
         "| Behavior level | Composition error / MC se (liq. volume) | Composition error / MC se (borrow volume) | Behavioral error / placebo sd (liq. volume) | Behavioral error / placebo sd (borrow volume) | True behavioral effect / placebo sd (borrow volume) | Test detects (overlap ignored) | Studentized test detects (exploratory) | Verdict: detected | Verdict: none | Verdict: not assessable |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lv in cfg["behavior_levels"]:
        rs = [r for r in e_res if r["world"] == f"level_{lv:g}"]
        def col(fn):
            return fmt(summarize([fn(r) for r in rs], LEVEL))
        ce = lambda j: (lambda r: (r["eval"]["composition"][j] - r["truth"]["composition"][j]) / r["eval"]["composition_se"][j]
                        if r["eval"]["composition_se"][j] > 0 else float("nan"))
        be = lambda j: (lambda r: (r["eval"]["behavioral"][j] - r["truth"]["behavioral"][j]) / r["eval"]["placebo_residual_sd"][j])
        det = np.mean([r["eval"]["p_bonferroni"] <= alpha for r in rs])
        v = [r["eval"]["verdict"] for r in rs]
        L.append(f"| {lv:g} | {col(ce(LIQ))} | {col(ce(BOR))} | {col(be(LIQ))} | {col(be(BOR))} | "
                 f"{col(lambda r: r['truth']['behavioral'][BOR] / r['eval']['placebo_residual_sd'][BOR])} | {det:.2f} | {np.mean([r['eval']['p_bonferroni_studentized'] <= alpha for r in rs]):.2f} | "
                 f"{np.mean([x == 'behavior change detected' for x in v]):.2f} | {np.mean([x == 'no behavior change detected' for x in v]):.2f} | "
                 f"{np.mean([x.startswith('not assessable') for x in v]):.2f} |")
    L += ["", "Overlap diagnostic on the same events (well specified by construction, so every flag here is a false alarm):", "",
          "| Behavior level | Off-support share | Ratio of overlap factor to placebo median | Flag: off support | Flag: poor overlap | Flag: unidentified directions | Not assessable, policy-input variant |",
          "|---|---|---|---|---|---|---|"]
    for lv in cfg["behavior_levels"]:
        rs = [r for r in e_res if r["world"] == f"level_{lv:g}"]
        fl = lambda k: np.mean([k in r["eval"]["flags"] for r in rs])
        L.append(f"| {lv:g} | {fmt(summarize([r['eval']['overlap']['event']['off_support_share'] for r in rs], LEVEL))} | "
                 f"{fmt(summarize([r['eval']['overlap']['ratio_to_placebo'] for r in rs], LEVEL))} | {fl('off_support'):.2f} | {fl('poor_overlap'):.2f} | "
                 f"{fl('unidentified_directions'):.2f} | {np.mean([r['eval']['overlap_variants']['policy_inputs']['verdict'].startswith('not assessable') for r in rs]):.2f} |")
    L += ["", "The policy-input variant runs the diagnostic on the three inputs the true borrower uses (log health factor, borrow rate, gas). "
          "It is outside M2, which defines the diagnostic on the whole observation, and is shown for comparison only.", "",
          "## G1: outcome check", "",
          f"{cfg['g1_n']} addresses, {cfg['g1_days']} days, {cfg['g1_proposals']} proposals per history, 5 seeds per row. Windows of {CONFIG['g1']['pre_days']} days before and "
          f"{CONFIG['g1']['post_days']} after, outcomes {CONFIG['g1']['outcomes']}. Pass rule: {CONFIG['g1']['pass_rule']}.", "",
          "| Proposals | Histories passing | Proposals with Bonferroni p <= alpha (of 5) | Proposals passing BH (of 5) | Median abs effect / noise, borrow growth | Placebo dates |", "|---|---|---|---|---|---|"]
    for label in dict.fromkeys(r["label"] for r in g_res):
        rs = [r for r in g_res if r["label"] == label]
        L.append(f"| {label} | {sum(r['summary']['passed'] for r in rs)} of {len(rs)} | {fmt(summarize([r['summary']['n_p_below_alpha'] for r in rs], LEVEL))} | "
                 f"{fmt(summarize([r['summary']['n_bh_reject'] for r in rs], LEVEL))} | "
                 f"{fmt(summarize([r['summary']['median_abs_effect_over_noise']['borrow_growth'] for r in rs], LEVEL))} | {rs[0]['summary']['n_placebo_dates']} |")
    if cal:
        L += ["", "### Placebo dates in the real proposal calendar", "",
              "From the event dates in `rq1-governance-events/out/risk_parameter_changes.csv`, 2020 to 2024. No outcomes are used. A placebo date needs its whole window, "
              "plus the buffer, free of proposals. This is a count of calendar days, a fact about the event set and not a result.", "",
              "| Protocol | Window (pre, post, buffer days) | Clean proposals | Clean proposals whose window overlaps no other clean one | Placebo days clear of clean proposals | Placebo days clear of every recorded change |",
              "|---|---|---|---|---|---|"]
        for r in cal:
            L.append(f"| {r['protocol']} | {r['pre']}, {r['post']}, {r['buffer']} | {r['clean_proposals']} | {r['clean_with_no_other_clean_window_overlap']} | "
                     f"{r['placebo_days_clear_of_clean']} | {r['placebo_days_clear_of_all']} |")
    with open(os.path.join(OUT, "g1_e1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def run_misspecified(jobs: int):
    cfg = CONFIG["misspecified"]
    h = freeze(OUT, MISSPEC_SECTIONS, "config_frozen_misspecified.json")
    m_jobs = [(w, None, s, cfg) for w in cfg["worlds"] for s in cfg["seeds"]]
    with Pool(jobs) as pool:
        res = pool.map(_event_job, m_jobs, chunksize=1)
    alpha = CONFIG["rq1_test"]["placebo_alpha"]
    for r in res:
        r["class"] = classify(r["causal_change"], r["eval"]["verdict"])
        r["class_policy_inputs"] = classify(r["causal_change"], r["eval"]["overlap_variants"]["policy_inputs"]["verdict"])
        r["class_test_alone"] = classify(r["causal_change"], "behavior change detected" if r["eval"]["p_bonferroni"] <= alpha else "no behavior change detected")
        r["class_studentized"] = classify(r["causal_change"], "behavior change detected" if r["eval"]["p_bonferroni_studentized"] <= alpha else "no behavior change detected")
    with open(os.path.join(OUT, "misspecified.json"), "w") as f:
        json.dump({"protocol_hash": h, "runs": res}, f, indent=1)
    n = len(cfg["seeds"])
    L = ["# Misspecified worlds: does the RQ1 analysis fail visibly?", "",
         f"Protocol hash `{h}`. {cfg['n']} addresses, window of {cfg['H']} steps, {cfg['n_placebo']} placebo windows, {n} seeds per world. Synthetic; not paper results.", "",
         "Each run is classified against what the parameter change caused:", "",
         "- **right**: a caused behavior change was detected, or none was caused and none was reported",
         "- **withheld**: the analysis said the event is not assessable (the visible failure)",
         "- **missed**: a caused behavior change was not detected, with no warning",
         "- **false detection**: a behavior change was reported that the parameter change did not cause, with no warning", "",
         "Four analyses per world: the full analysis as pre-registered (overlap on the whole observation); the placebo test alone with the overlap "
         "diagnostic ignored; the variant that runs the diagnostic on the true policy's inputs only; and the placebo test on residuals divided by the "
         "model's predictive spread, overlap ignored. The last two are exploratory and outside M2.", "",
         "| World | Change caused a behavior shift | Full analysis: right / withheld / missed / false detection | Placebo test alone: right / missed / false detection | Policy-input variant: right / withheld / missed / false detection | Studentized test alone: right / missed / false detection | Behavioral estimate minus caused effect, in placebo sd (borrow volume) | Predictive sd, event over placebo median (liq. volume) |",
         "|---|---|---|---|---|---|---|---|"]
    count = lambda rs, key, c: sum(r[key] == c for r in rs)
    for w in cfg["worlds"]:
        rs = [r for r in res if r["world"] == w]
        err = summarize([(r["eval"]["behavioral"][BOR] - r["truth"]["behavioral_causal"][BOR]) / r["eval"]["placebo_residual_sd"][BOR] for r in rs], LEVEL)
        L.append(f"| {w} | {'yes' if rs[0]['causal_change'] else 'no'} | "
                 f"{count(rs, 'class', 'right')} / {count(rs, 'class', 'withheld')} / {count(rs, 'class', 'missed')} / {count(rs, 'class', 'false detection')} | "
                 f"{count(rs, 'class_test_alone', 'right')} / {count(rs, 'class_test_alone', 'missed')} / {count(rs, 'class_test_alone', 'false detection')} | "
                 f"{count(rs, 'class_policy_inputs', 'right')} / {count(rs, 'class_policy_inputs', 'withheld')} / {count(rs, 'class_policy_inputs', 'missed')} / {count(rs, 'class_policy_inputs', 'false detection')} | "
                 f"{count(rs, 'class_studentized', 'right')} / {count(rs, 'class_studentized', 'missed')} / {count(rs, 'class_studentized', 'false detection')} | "
                 f"{fmt(err)} | {np.median([r['eval']['predictive_sd_event_over_placebo_median']['liq_volume'] for r in rs]):.3g} (median) |")
    L += ["", "Diagnostics per world (means over seeds):", "",
          "| World | Off-support share | Overlap ratio to placebo median | Flags raised (share of seeds) | Placebo p, liq. volume | Placebo p, borrow volume |", "|---|---|---|---|---|---|"]
    for w in cfg["worlds"]:
        rs = [r for r in res if r["world"] == w]
        flags = sorted({f for r in rs for f in r["eval"]["flags"]})
        fs = ", ".join(f"{f} {np.mean([f in r['eval']['flags'] for r in rs]):.1f}" for f in flags)
        L.append(f"| {w} | {np.mean([r['eval']['overlap']['event']['off_support_share'] for r in rs]):.3f} | "
                 f"{np.median([r['eval']['overlap']['ratio_to_placebo'] for r in rs]):.2f} (median) | {fs} | "
                 f"{np.mean([r['eval']['placebo_p']['liq_volume'] for r in rs]):.2f} | {np.mean([r['eval']['placebo_p']['borrow_volume'] for r in rs]):.2f} |")
    with open(os.path.join(OUT, "misspecified.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["g1_e1", "misspecified"], choices=["g1_e1", "misspecified"])
    ap.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 4))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if "g1_e1" in a.part:
        run_g1_e1(a.jobs)
    if "misspecified" in a.part:
        run_misspecified(a.jobs)
