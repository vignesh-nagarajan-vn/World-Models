"""E1, the RQ1 analysis: split a governance event's effect into composition
and behavior, test the behavioral part against placebo windows, and say
whether the event can be assessed at all (overlap diagnostic).

Every formula is from math-derivations/intervention-evaluation.md (M2) and is
cited technique; nothing here is a new claim.

  density_ratio_chi2(ref, tgt)   Proposition 4: chi-squared divergence of the
                                 target observations from the training ones,
                                 from a probabilistic classifier
  window_overlap(...)            Proposition 3's overlap term for one window
  evaluate_event(...)            C-hat, R_e, B-hat, placebo p-values
                                 (Proposition 5), overlap of the event against
                                 its placebos (Proposition 6), and a verdict
  across_events(evals)           multiple-testing correction over events and
                                 the rank test Proposition 3 predicts

The verdict is one of
  "behavior change detected"
  "no behavior change detected"
  "not assessable: poor overlap"            the event's observations are far
                                            from the training ones, absolutely
                                            or relative to its placebos
  "not assessable: off support"             too many observations lie outside
                                            the training range
  "not assessable: too few placebos"        the smallest attainable p-value
                                            is above alpha
so a result that should not be trusted is labelled as such instead of being
returned as a number.

Interface. The model is any object with `with_price_path(eps)`,
`rollout(state, X, n_samples, seed, params)`, `composition_and_behavior(...)`
and `simulator()` (the WorldModel and every simulator baseline). A window is
a state snapshot, the exogenous path, the realised innovations, the observed
outcomes and the parameters before and after. On real data these come from
the replayed chain state and the series of docs/data_schema.md, section 2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .stats import benjamini_hochberg

OVERLAP_DEFAULTS = {"chi2_abs_max": None, "ratio_to_placebo_max": 2.0, "off_support_max": 0.02, "support_margin": 0.05,
                    "weight_clip": 50.0, "blocks": 4, "holdout_fraction": 0.3, "max_ref": 8000, "max_target": 4000, "l2": 1e-3}
TEST_DEFAULTS = {"placebo_alpha": 0.10, "bh_q": 0.10, "primary_outcomes": ["liq_volume", "borrow_volume"]}


# ---- Proposition 4: classifier estimate of chi-squared ---------------------------------
def _design(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = (X - mean) / std
    return np.concatenate([np.ones((len(Z), 1)), Z, Z * Z], 1)          # quadratic log ratio: exact for Gaussian shifts in mean and scale


def _fit_logistic(F: np.ndarray, y: np.ndarray, l2: float, iters: int = 60) -> np.ndarray:
    """Penalised logistic regression by Newton steps (intercept not penalised)."""
    n, k = F.shape
    w = np.zeros(k)
    P = np.eye(k) * l2 * n
    P[0, 0] = 0.0
    for _ in range(iters):
        s = np.clip(F @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-s))
        g = F.T @ (p - y) + P @ w
        Hm = (F * (p * (1 - p))[:, None]).T @ F + P + 1e-9 * np.eye(k)
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _auc(score0: np.ndarray, score1: np.ndarray) -> float:
    allv = np.concatenate([score0, score1])
    r = np.argsort(np.argsort(allv, kind="stable"), kind="stable") + 1.0
    n0, n1 = len(score0), len(score1)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1)) if n0 and n1 else float("nan")


def density_ratio_chi2(ref: np.ndarray, tgt: np.ndarray, cfg: Optional[dict] = None, seed: int = 0,
                       names: Optional[Sequence[str]] = None) -> dict:
    """chi-squared(target || reference) by Proposition 4 of M2.

    A classifier is trained to tell target rows (label 1) from reference rows
    (label 0); w = (n0 / n1) eta / (1 - eta) estimates the density ratio and
    chi2 = mean of w over held-out target rows, minus 1. The clipped value is
    reported next to it (clipping biases chi2 down). Two things the estimate
    cannot express are returned as flags instead:
      off_support_share            share of target rows outside the reference
                                   range (widened by `support_margin`) on some
                                   feature, where chi2 is infinite
      shifted_constant_features    features that never varied in the reference
                                   sample and take a different value in the
                                   target. The classifier cannot use them, and
                                   no data say how a policy responds to them."""
    c = dict(OVERLAP_DEFAULTS); c.update(cfg or {})
    rng = np.random.default_rng(seed)
    ref, tgt = np.asarray(ref, float), np.asarray(tgt, float)
    if len(ref) > c["max_ref"]:
        ref = ref[rng.choice(len(ref), c["max_ref"], replace=False)]
    if len(tgt) > c["max_target"]:
        tgt = tgt[rng.choice(len(tgt), c["max_target"], replace=False)]
    d = ref.shape[1]
    names = list(names) if names is not None else [str(j) for j in range(d)]
    mean, std = ref.mean(0), ref.std(0)
    scale = np.maximum(np.abs(mean), 1.0)
    const = std < 1e-9 * scale
    shifted = [names[j] for j in range(d) if const[j] and np.max(np.abs(tgt[:, j] - mean[j])) > 1e-9 * scale[j]]
    use = ~const
    out = {"n_ref": int(len(ref)), "n_target": int(len(tgt)), "shifted_constant_features": shifted,
           "constant_features": [names[j] for j in range(d) if const[j]]}
    if not use.any() or len(tgt) < 20 or len(ref) < 20:
        out.update({"chi2": float("nan"), "chi2_clipped": float("nan"), "chi2_from_ref": float("nan"), "off_support_share": float("nan"),
                    "auc": float("nan"), "max_weight": float("nan"), "ess_share": float("nan")})
        return out
    R, T = ref[:, use], tgt[:, use]
    lo, hi = R.min(0), R.max(0)
    m = c["support_margin"] * (hi - lo)
    outside = ((T < lo - m) | (T > hi + m))
    out["off_support_share"] = float(outside.any(1).mean())
    out["off_support_by_feature"] = {n: float(s) for n, s in zip([names[j] for j in range(d) if use[j]], outside.mean(0)) if s > 0}
    # train / hold-out split of both samples
    pr, pt = rng.permutation(len(R)), rng.permutation(len(T))
    hr, ht = max(int(c["holdout_fraction"] * len(R)), 5), max(int(c["holdout_fraction"] * len(T)), 5)
    Rtr, Rho, Ttr, Tho = R[pr[hr:]], R[pr[:hr]], T[pt[ht:]], T[pt[:ht]]
    mu, sd = Rtr.mean(0), np.maximum(Rtr.std(0), 1e-12)
    F = _design(np.concatenate([Rtr, Ttr]), mu, sd)
    y = np.concatenate([np.zeros(len(Rtr)), np.ones(len(Ttr))])
    w = _fit_logistic(F, y, c["l2"])
    prior = np.log(len(Rtr) / len(Ttr))                               # log(n0 / n1)
    lw_t = np.clip(_design(Tho, mu, sd) @ w + prior, -700, 700)
    lw_r = np.clip(_design(Rho, mu, sd) @ w + prior, -700, 700)
    wt, wr = np.exp(lw_t), np.exp(lw_r)
    chi2 = float(max(wt.mean() - 1.0, 0.0))
    out.update({"chi2": chi2, "chi2_clipped": float(max(np.minimum(wt, c["weight_clip"]).mean() - 1.0, 0.0)),
                "chi2_from_ref": float(max((wr ** 2).mean() - 1.0, 0.0)), "max_weight": float(wt.max()),
                "auc": _auc(lw_r, lw_t), "ess_share": float(1.0 / (1.0 + chi2))})
    return out


# ---- observations a model visits -------------------------------------------------------------
def borrower_input_columns(model) -> List[int]:
    """Exogenous inputs the model's borrower policy reads (its open gates)."""
    g = getattr(model, "gate", None)
    if g is None:
        return []
    return list(g.selection()["borrower"])


def reference_observations(actions, x_cols: Sequence[int]) -> np.ndarray:
    """Training observations from an ActionDataset: z and the inputs the policy reads."""
    return np.concatenate([actions.z, actions.x[:, list(x_cols)]], 1) if len(x_cols) else np.asarray(actions.z)


def rollout_observations(model, state, X: np.ndarray, params=None, n_rollouts: int = 2, seed: int = 0, x_cols: Sequence[int] = ()):
    """Observations (z, read inputs) of every position at every step of the
    model's own rollouts over the window. Returns (obs [N, d], step [N])."""
    sim = model.simulator()
    obs, steps = [], []
    for r in range(n_rollouts):
        st = state.copy()
        if params is not None:
            st.params = params.copy()
        logs = sim.run(st, X, np.random.default_rng(seed + 7919 * (r + 1)))
        for t, l in enumerate(logs):
            xx = np.repeat(l.x[list(x_cols)][None], l.z.shape[0], 0) if len(x_cols) else np.zeros((l.z.shape[0], 0))
            obs.append(np.concatenate([l.z, xx], 1)); steps.append(np.full(l.z.shape[0], t))
    return np.concatenate(obs), np.concatenate(steps)


def window_overlap(ref_obs: np.ndarray, obs: np.ndarray, step: np.ndarray, H: int, cfg: Optional[dict] = None, seed: int = 0,
                   names: Optional[Sequence[str]] = None) -> dict:
    """Overlap of one window with the training data. The window is cut into
    `blocks` runs of steps; each gets its own chi-squared, because Proposition
    3 sums sqrt(1 + chi2_t) over steps and pooling the steps would understate
    it (chi-squared is convex in its first argument).

    `factor` is the mean of sqrt(1 + chi2) over blocks, so Proposition 3's
    overlap term is n_agents x H x factor. A window that looks like the
    training data has factor near 1."""
    c = dict(OVERLAP_DEFAULTS); c.update(cfg or {})
    B = max(1, min(int(c["blocks"]), H))
    edges = np.linspace(0, H, B + 1).round().astype(int)
    blocks = []
    for b in range(B):
        m = (step >= edges[b]) & (step < edges[b + 1])
        blocks.append(density_ratio_chi2(ref_obs, obs[m], c, seed + b, names))
    chi = np.array([b["chi2"] for b in blocks]); chic = np.array([b["chi2_clipped"] for b in blocks])
    off = np.array([b["off_support_share"] for b in blocks])
    shifted = sorted(set().union(*[set(b["shifted_constant_features"]) for b in blocks]))
    return {"factor": float(np.nanmean(np.sqrt(1.0 + chi))), "factor_clipped": float(np.nanmean(np.sqrt(1.0 + chic))),
            "chi2_max": float(np.nanmax(chi)), "chi2_mean": float(np.nanmean(chi)), "chi2_blocks": chi.tolist(),
            "off_support_share": float(np.nanmax(off)), "auc_max": float(np.nanmax([b["auc"] for b in blocks])),
            "shifted_constant_features": shifted}


# ---- one event -----------------------------------------------------------------------------------
@dataclass
class Window:
    """One evaluation window: the event's, or a placebo's (params_new None)."""
    state: object                    # WorldState at the window start
    X: np.ndarray                    # exogenous path over the window [H, 6]
    eps: np.ndarray                  # realised exogenous innovations of the exchange price [H]
    observed: np.ndarray             # observed outcomes over the window (world_model.OUTCOMES)
    params_old: object
    params_new: Optional[object] = None
    users: Optional[Sequence[str]] = None     # addresses and date of the window's positions, for a borrower with types
    date: Optional[str] = None                # and history per address (data/real_world.RealBorrower)
    agents: Optional[tuple] = None            # the types and history drawn for this window, set by place_agents


def place_agents(model, w: Window) -> None:
    """Give the borrower the types and history of this window's positions. The first call draws them; later calls
    restore the same draw, so every rollout of a window, factual or counterfactual, starts from the same agents."""
    b = getattr(model, "borrower", None)
    if w.users is None or not hasattr(b, "set_positions"):
        return
    if w.agents is None:
        b.set_positions(list(w.users), w.date)
        w.agents = b._init
    else:
        b._init = w.agents
        b.reset()


def placebo_p(event_residual: float, placebo_residuals: np.ndarray) -> float:
    """Proposition 5: (1 + #{|R_p| >= |R_e|}) / (n + 1)."""
    pr = np.asarray(placebo_residuals, float)
    return float((1 + np.sum(np.abs(pr) >= abs(event_residual))) / (len(pr) + 1))


def evaluate_event(model, event: Window, placebos: Sequence[Window], ref_obs: Optional[np.ndarray], outcome_names: Sequence[str],
                   test_cfg: Optional[dict] = None, overlap_cfg: Optional[dict] = None, n_samples: int = 8, seed: int = 0,
                   obs_names: Optional[Sequence[str]] = None, n_overlap_placebos: Optional[int] = None,
                   obs_cols: Optional[Sequence[int]] = None,
                   obs_col_variants: Optional[Dict[str, Sequence[int]]] = None, active_rows=None) -> dict:
    """M2's estimators for one event, with the checks that decide whether the
    behavioral estimate may be read at all. `ref_obs` None skips the overlap
    diagnostic (the verdict then says so). `obs_cols` restricts the overlap
    diagnostic to some columns of the observation; M2 defines it on the whole
    observation, so a restricted run is a variant and should be labelled.
    `obs_col_variants` maps a label to a column subset and adds, for each, the
    overlap and the verdict it would give, without repeating the rollouts.
    `active_rows(obs, window)` -> bool mask adds the variant "active" on the rows it keeps: Proposition 3 sums over active
    agents, and a position that closed during the rollout takes no further decision."""
    tc = dict(TEST_DEFAULTS); tc.update(test_cfg or {})
    oc = dict(OVERLAP_DEFAULTS); oc.update(overlap_cfg or {})
    names = list(outcome_names)
    H = event.X.shape[0]
    # placebo residuals R_p = Y_p - mu(theta_p, pi_hat)
    pres, psd = [], []
    for p in placebos:
        place_agents(model, p)
        sp = model.with_price_path(p.eps).rollout(p.state, p.X, n_samples, seed, p.params_old)
        pres.append(np.asarray(p.observed, float) - sp.mean(0))
        psd.append(sp.std(0, ddof=1) if n_samples > 1 else np.zeros(len(names)))
    pres = np.array(pres).reshape(len(placebos), len(names))
    psd = np.array(psd).reshape(len(placebos), len(names))
    m = model.with_price_path(event.eps)
    place_agents(model, event)
    est = m.composition_and_behavior(event.state, event.X, event.params_old, event.params_new, np.asarray(event.observed, float),
                                     pres if len(pres) else None, n_samples, seed)
    out = {"composition": est["composition"].tolist(), "composition_se": est["composition_se"].tolist(),
           "residual": est["residual"].tolist(), "behavioral": est["behavioral"].tolist(), "mu_old": est["mu_old"].tolist(),
           "mu_new": est["mu_new"].tolist(), "observed": np.asarray(event.observed, float).tolist(),
           "placebo_residual_mean": pres.mean(0).tolist() if len(pres) else None,
           "placebo_residual_sd": pres.std(0, ddof=1).tolist() if len(pres) > 1 else None,
           "placebo_residuals": pres.tolist(), "n_placebo": len(placebos), "outcomes": names}
    # ---- Proposition 5 on the pre-registered outcomes, Bonferroni across them
    prim = [o for o in tc["primary_outcomes"] if o in names]
    pv = {o: placebo_p(est["residual"][names.index(o)], pres[:, names.index(o)]) if len(pres) else float("nan") for o in names}
    out["placebo_p"] = pv
    p_bonf = float(min(1.0, len(prim) * min(pv[o] for o in prim))) if prim and len(pres) else float("nan")
    min_p = len(prim) / (len(placebos) + 1) if len(placebos) and prim else float("nan")
    out.update({"p_bonferroni": p_bonf, "smallest_attainable_p": float(min(1.0, min_p)) if np.isfinite(min_p) else float("nan"),
                "primary_outcomes": prim})
    # ---- exploratory, not in M2: residuals divided by the model's own predictive spread for
    # that window, so that a window the model expects to be noisy (a threshold cut that sets
    # off liquidations) is not compared on the raw scale with calm placebo windows
    if len(pres) and n_samples > 1:
        esd = m.rollout(event.state, event.X, n_samples, seed, event.params_new).std(0, ddof=1)
        allsd = np.concatenate([psd, esd[None]], 0)
        floor = np.array([0.1 * np.median(c[c > 0]) if (c > 0).any() else 1.0 for c in allsd.T])
        t_e = est["residual"] / np.maximum(esd, floor)
        t_p = pres / np.maximum(psd, floor)
        pvs = {o: placebo_p(t_e[names.index(o)], t_p[:, names.index(o)]) for o in names}
        out["placebo_p_studentized"] = pvs
        out["p_bonferroni_studentized"] = float(min(1.0, len(prim) * min(pvs[o] for o in prim))) if prim else float("nan")
        out["predictive_sd_event_over_placebo_median"] = {
            o: float(esd[names.index(o)] / max(np.median(psd[:, names.index(o)]), floor[names.index(o)])) for o in names}
    else:
        out["placebo_p_studentized"], out["p_bonferroni_studentized"] = None, float("nan")
        out["predictive_sd_event_over_placebo_median"] = None
    # ---- overlap: the event against the training data and against its placebos
    few = not (np.isfinite(min_p) and min_p <= tc["placebo_alpha"])

    def verdict_of(flags):
        if "off_support" in flags:
            return "not assessable: off support"
        if "poor_overlap" in flags:
            return "not assessable: poor overlap"
        if "too_few_placebos" in flags:
            return "not assessable: too few placebos"
        return "behavior change detected" if p_bonf <= tc["placebo_alpha"] else "no behavior change detected"

    out["overlap_variants"] = {}
    if ref_obs is not None:
        x_cols = borrower_input_columns(model)
        o_e, s_e = rollout_observations(m, event.state, event.X, event.params_new, 2, seed, x_cols)
        k = len(placebos) if n_overlap_placebos is None else min(n_overlap_placebos, len(placebos))
        pick = np.linspace(0, len(placebos) - 1, k).round().astype(int) if k else np.zeros(0, int)
        obs_p = []
        for j in pick:
            p = placebos[int(j)]
            place_agents(model, p)
            obs_p.append(rollout_observations(model.with_price_path(p.eps), p.state, p.X, p.params_old, 2, seed, x_cols) + (p.X.shape[0],))

        def diagnose(cols):
            cols = list(range(ref_obs.shape[1])) if cols is None else list(cols)
            nm = [obs_names[j] for j in cols] if obs_names is not None else None
            ref = ref_obs[:, cols]
            ov_e = window_overlap(ref, o_e[:, cols], s_e, H, oc, seed, nm)
            ov_p = [window_overlap(ref, o[:, cols], st, hp, oc, seed, nm) for o, st, hp in obs_p]
            med = float(np.median([o["factor"] for o in ov_p])) if ov_p else float("nan")
            ratio = ov_e["factor"] / med if ov_p and med > 0 else float("nan")
            ov = {"event": ov_e, "placebo_factors": [o["factor"] for o in ov_p], "placebo_index": [int(j) for j in pick],
                  "placebo_factor_median": med, "ratio_to_placebo": float(ratio),
                  "placebo_off_support_max": float(max([o["off_support_share"] for o in ov_p])) if ov_p else float("nan"),
                  "columns": nm if nm is not None else cols}
            fl = []
            if ov_e["off_support_share"] > oc["off_support_max"]:
                fl.append("off_support")
            too_far = oc["chi2_abs_max"] is not None and ov_e["chi2_max"] > oc["chi2_abs_max"]
            if too_far or (np.isfinite(ratio) and ratio > oc["ratio_to_placebo_max"]):
                fl.append("poor_overlap")
            if ov_e["shifted_constant_features"]:
                fl.append("unidentified_directions")
            if few:
                fl.append("too_few_placebos")
            return ov, fl
        out["overlap"], flags = diagnose(obs_cols)
        for vname, vcols in (obs_col_variants or {}).items():
            ov, fl = diagnose(vcols)
            out["overlap_variants"][vname] = {"overlap": ov, "flags": fl, "verdict": verdict_of(fl)}
        if active_rows is not None:
            keep = active_rows(o_e, event)
            share = float(keep.mean())
            o_e, s_e = o_e[keep], s_e[keep]
            cut = [active_rows(o, placebos[int(j)]) for (o, _, _), j in zip(obs_p, pick)]
            obs_p = [(o[c], s[c], hp) for (o, s, hp), c in zip(obs_p, cut)]
            ov, fl = diagnose(obs_cols)
            out["overlap_variants"]["active"] = {"overlap": ov, "flags": fl, "verdict": verdict_of(fl), "active_share": share}
    else:
        out["overlap"] = None
        flags = ["overlap_not_checked"] + (["too_few_placebos"] if few else [])
    out["flags"] = flags
    verdict = verdict_of(flags)
    out["verdict"] = verdict
    out["assessable"] = not verdict.startswith("not assessable")
    out["warnings"] = []
    if "unidentified_directions" in flags:
        out["warnings"].append("protocol quantities that never varied in training changed in this event ("
                               + ", ".join(out["overlap"]["event"]["shifted_constant_features"])
                               + "): the model's response to them is an extrapolation no data constrain")
    if "overlap_not_checked" in flags:
        out["warnings"].append("overlap was not checked: the verdict assumes it is good")
    return out


# ---- across events -------------------------------------------------------------------------------
def across_events(evals: Sequence[dict], test_cfg: Optional[dict] = None, outcome: str = "liq_volume") -> dict:
    """Benjamini-Hochberg over the assessable events, and Proposition 3's
    prediction: across events, the absolute residual (in placebo standard
    deviations) should rise with the overlap factor."""
    tc = dict(TEST_DEFAULTS); tc.update(test_cfg or {})
    ok = [e for e in evals if e["assessable"]]
    pv = np.array([e["p_bonferroni"] for e in ok])
    rej = benjamini_hochberg(pv, tc["bh_q"]) if len(pv) else np.zeros(0, bool)
    res = {"n_events": len(evals), "n_assessable": len(ok), "n_detected_single": int(sum(e["verdict"] == "behavior change detected" for e in evals)),
           "n_detected_bh": int(rej.sum()), "bh_reject": [bool(b) for b in rej],
           "verdicts": {v: int(sum(e["verdict"] == v for e in evals)) for v in sorted({e["verdict"] for e in evals})}}
    xs, ys = [], []
    for e in evals:
        if e.get("overlap") and e["placebo_residual_sd"]:
            j = e["outcomes"].index(outcome)
            sd = e["placebo_residual_sd"][j]
            if sd and sd > 0:
                xs.append(e["overlap"]["event"]["factor"]); ys.append(abs(e["residual"][j]) / sd)
    if len(xs) >= 4:
        from scipy.stats import spearmanr
        r = spearmanr(xs, ys)
        res["residual_vs_overlap_spearman"] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(xs)}
    else:
        res["residual_vs_overlap_spearman"] = {"rho": float("nan"), "p": float("nan"), "n": len(xs)}
    return res
