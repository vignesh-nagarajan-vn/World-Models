"""How large a response could G1 have detected? A placebo-based power analysis
of the per-position G1 check (`run_g1_positions.py`).

    python experiments/run_g1_power.py [--window 7] [--curve crisis] [--sims 500] [--seed 0]

G1 found no effect above noise on its primary reading. A null result is only
informative next to the effect size the check could have caught, so this
script measures that size on the same data, events and rule.

Method. Take the events G1 tested, each with its asset's series and its own
placebo days. In one simulated run, every tested event is replaced by one of
its own placebo days drawn at random, a day with no parameter change and so no
true effect, and a known shift is added to the window statistic of one
outcome (or of all four). The shift is `delta` times that event's placebo
standard deviation for the outcome, so it is in the same units G1 reports
("effect over noise"). The event's p-value is its rank among its remaining
placebo days, exactly as in G1, then Bonferroni over outcomes, then the pooled
rule (Benjamini-Hochberg at q 0.10, at least 3 rejections and a binomial p of
at most 0.05). Power at `delta` is the share of simulated runs that pass. The
minimum detectable effect (MDE) is the smallest `delta` on the grid with power
of at least 0.8. It is converted back to the outcome's own units with the
median placebo standard deviation over the events.

This is the usual placebo-in-time power check (as in the synthetic-control
literature that G1's placebo test follows). It uses the real noise of each
asset, including its heavy tails, rather than a Gaussian approximation. It
assumes every tested event carries the same shift in noise units, which is
the most favourable case for the rule; a response in only some events needs a
larger shift.

Nothing here is a claim. It tells the authors how to word G1's null.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_g1_positions import (CRISIS_HALF_WIDTH, CURVE_EXPLOIT, PRIMARY, READINGS, WINDDOWN_PCT, asset_series,  # noqa: E402
                              load_events, placebo_days_for, test_event)
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.outcome_check import G1_DEFAULTS, window_effect  # noqa: E402
from wmcredit.eval.stats import benjamini_hochberg  # noqa: E402

DELTAS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
POOLED_DELTAS = tuple(round(0.1 * i, 1) for i in range(0, 21))
UNITS = {"borrow_growth": "daily log growth of the debt the asset backs (window mean difference)",
         "liq_volume": "share of the posted collateral liquidated per day (window mean difference)",
         "position": "collateral value over debt, 5% quantile (window mean difference)",
         "utilization": "borrowed over supplied (window mean difference)"}


def tested_events(panel_dir: str, events_csv: str, window: int, curve_is_crisis: bool, reading: str = "collateral_ratio"):
    """The events G1 tests under these settings, each with its placebo window statistics per outcome."""
    cfg = dict(G1_DEFAULTS, pre_days=window, post_days=window)
    market = pd.read_csv(os.path.join(panel_dir, "aave_v2_daily_market.csv"))
    assets = pd.read_csv(os.path.join(panel_dir, "aave_v2_daily_assets.csv.gz"))
    dates = market.date.tolist()
    index = {d: i for i, d in enumerate(dates)}
    symbol_of = {r.underlying: r.symbol for r in d1_spec.build().aave_reserves}
    eth_usd = market.eth_usd.to_numpy(float)
    prim, v2 = load_events(events_csv)
    curve = index.get(CURVE_EXPLOIT)
    day_of = lambda ts: index.get(pd.Timestamp(int(ts), unit="s").strftime("%Y-%m-%d"))
    out, cache = [], {}
    for _, ev in prim.iterrows():
        sym = symbol_of.get(ev.market, ev.symbol)
        d = day_of(ev.timestamp)
        if d is None or (curve_is_crisis and curve is not None and abs(d - curve) <= CRISIS_HALF_WIDTH):
            continue
        if sym not in cache:
            cache[sym] = asset_series(assets, sym, dates, eth_usd, READINGS[reading])
        s = cache[sym]
        if s is None:
            continue
        changes = sorted({x for x in (day_of(t) for t in v2[v2.market == ev.market].timestamp) if x is not None})
        row = test_event(s, d, changes, cfg)
        if not row.get("tested"):
            continue
        pl = placebo_days_for(s, changes, cfg)
        null = {}
        for o in PRIMARY:
            if o not in row["outcomes"]:
                continue
            w = np.array([window_effect(s[o], int(u), window, window) for u in pl])
            null[o] = w[np.isfinite(w)]
        out.append({"date": ev.date, "asset": sym, "wind_down": bool(ev.new_pct <= WINDDOWN_PCT), "null": null,
                    "sign": float(np.sign(ev.new_pct - ev.old_pct)),
                    "observed": {o: row["outcomes"][o]["effect_over_noise"] for o in row["outcomes"]},
                    "effect": {o: row["outcomes"][o]["effect"] for o in row["outcomes"]}})
    return out, cfg


# Direction in which each outcome is expected to move when a threshold or LTV is raised (sign +1); a cut flips it.
# A raise lets the same collateral back more debt: borrowing grows, utilization rises, borrowers can hold less
# collateral per unit of debt (the collateral ratio falls), and fewer positions are liquidated.
EXPECTED_DIRECTION = {"borrow_growth": +1.0, "liq_volume": -1.0, "position": -1.0, "utilization": +1.0}


def _score(w_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rank-based normal score of each x among an event's placebo statistics: the probit of its mid-rank
    percentile. Bounded (about 2.6 in absolute value with 200 placebo days), so one event with heavy-tailed
    noise cannot dominate a mean over events the way an effect over noise in standard deviations can."""
    from scipy.stats import norm
    lo = np.searchsorted(w_sorted, x, side="left")
    hi = np.searchsorted(w_sorted, x, side="right")
    return norm.ppf((0.5 * (lo + hi) + 0.5) / (len(w_sorted) + 1))


def pooled_tests(events, sims: int, rng, deltas=POOLED_DELTAS) -> dict:
    """Two pooled statistics per outcome, over the tested events, with randomization p-values and power.

    mean_abs_score     mean over events of |normal score|: a response in either direction
    directional_score  mean over events of the normal score times the expected direction of the change
                       (`EXPECTED_DIRECTION` times the sign of the parameter move): the response the rules predict
    An event's normal score ranks its window statistic among its own placebo days (`_score`).
    The null draws, per event, one of its own placebo days. p is one-sided (large values).
    Power at `delta` adds `delta` placebo standard deviations of the raw window statistic, in the expected
    direction, to every event, so MDEs are in the same units as the per-event analysis above."""
    res = {}
    for o in PRIMARY:
        evs = [e for e in events if o in e["null"] and o in e["effect"] and np.isfinite(e["effect"][o])]
        if len(evs) < 3:
            continue
        sgn = np.array([EXPECTED_DIRECTION[o] * e["sign"] for e in evs])
        obs = np.array([float(_score(np.sort(e["null"][o]), np.array([e["effect"][o]]))[0]) for e in evs])
        draws = []
        for j, e in enumerate(evs):
            w = e["null"][o]
            draws.append((np.sort(w), w[rng.integers(0, len(w), size=sims)], w.std(ddof=1)))
        null_s = np.column_stack([_score(ws, x) for ws, x, _ in draws])
        null_abs, null_dir = np.abs(null_s).mean(1), (null_s * sgn).mean(1)
        obs_abs, obs_dir = float(np.abs(obs).mean()), float((obs * sgn).mean())
        crit_abs, crit_dir = float(np.quantile(null_abs, 0.95)), float(np.quantile(null_dir, 0.95))
        pw_abs, pw_dir = [], []
        for d in deltas:
            sh = np.column_stack([_score(ws, x + d * sd * sgn[j]) for j, (ws, x, sd) in enumerate(draws)])
            pw_abs.append(float((np.abs(sh).mean(1) > crit_abs).mean()))
            pw_dir.append(float(((sh * sgn).mean(1) > crit_dir).mean()))
        mde = lambda pw: next((d for d, p in zip(deltas, pw) if p >= 0.8), None)
        res[o] = {"n_events": len(evs), "event_scores": [{"date": e["date"], "asset": e["asset"], "score": float(v)} for e, v in zip(evs, obs)],
                  "mean_abs_score": {"observed": obs_abs, "p": float((1 + (null_abs >= obs_abs).sum()) / (sims + 1)),
                                     "power": pw_abs, "mde80": mde(pw_abs)},
                  "directional_score": {"observed": obs_dir, "p": float((1 + (null_dir >= obs_dir).sum()) / (sims + 1)),
                                        "power": pw_dir, "mde80": mde(pw_dir)}}
    return res


def _rank_p_vec(stat: np.ndarray, null: np.ndarray) -> np.ndarray:
    """G1's two-sided placebo rank p for many statistics against one null (as `outcome_check._rank_p`)."""
    c = np.median(null)
    dev = np.sort(np.abs(null - c))
    ge = len(dev) - np.searchsorted(dev, np.abs(stat - c), side="left")
    return (1 + ge) / (len(null) + 1)


def simulate(events, cfg, shifted, delta: float, sims: int, rng) -> dict:
    """Share of simulated runs that pass the rule, and the mean per-event rejection rate (Bonferroni p at most alpha)."""
    from scipy.stats import binomtest
    m = len(events)
    pb = np.ones((sims, m))
    for j, e in enumerate(events):
        outs = list(e["null"])
        p_min = np.ones(sims)
        n_any = len(next(iter(e["null"].values())))
        pick = rng.integers(0, n_any, size=sims)
        for o in outs:
            w = e["null"][o]
            k = pick % len(w)
            sd = w.std(ddof=1)
            stat = w[k] + (delta * sd if o in shifted else 0.0)
            # the remaining placebo days are the null: drop the drawn one
            ps = np.empty(sims)
            for i in range(sims):
                ps[i] = _rank_p_vec(np.array([stat[i]]), np.delete(w, k[i]))[0]
            p_min = np.minimum(p_min, ps)
        pb[:, j] = np.minimum(1.0, len(outs) * p_min)
    passed = np.zeros(sims, bool)
    for i in range(sims):
        rej = benjamini_hochberg(pb[i], cfg["bh_q"])
        k = int((pb[i] <= cfg["alpha"]).sum())
        passed[i] = rej.sum() >= cfg["pass_min_bh"] and binomtest(k, m, cfg["alpha"], alternative="greater").pvalue <= cfg["pass_binomial_alpha"]
    return {"power": float(passed.mean()), "per_event_rejection": float((pb <= cfg["alpha"]).mean())}


def run(panel_dir: str, events_csv: str, window: int, curve_is_crisis: bool, sims: int, seed: int) -> dict:
    events, cfg = tested_events(panel_dir, events_csv, window, curve_is_crisis)
    rng = np.random.default_rng(seed)
    scenarios = {o: (o,) for o in PRIMARY}
    scenarios["all_four"] = tuple(PRIMARY)
    subsets = {"all_tested": events, "ordinary_changes": [e for e in events if not e["wind_down"]]}
    res = {"settings": {"window_days": window, "curve_exploit_is_crisis": curve_is_crisis, "sims": sims, "seed": seed,
                        "deltas": list(DELTAS), "pooled_deltas": list(POOLED_DELTAS), "reading": "collateral_ratio", "config": cfg},
           "subsets": {}}
    for sname, evs in subsets.items():
        block = {"n_events": len(evs), "scenarios": {}, "noise_sd_median": {}, "observed_abs_effect_over_noise_median": {}}
        for o in PRIMARY:
            sds = [e["null"][o].std(ddof=1) for e in evs if o in e["null"]]
            obs = [abs(e["observed"][o]) for e in evs if o in e["observed"] and np.isfinite(e["observed"][o])]
            block["noise_sd_median"][o] = float(np.median(sds)) if sds else None
            block["observed_abs_effect_over_noise_median"][o] = float(np.median(obs)) if obs else None
        for scen, shifted in scenarios.items():
            curve = []
            for dlt in DELTAS:
                r = simulate(evs, cfg, shifted, dlt, sims, rng)
                curve.append({"delta": dlt, **r})
            mde = next((c["delta"] for c in curve if c["power"] >= 0.8), None)
            row = {"curve": curve, "mde80_noise_units": mde}
            if scen in PRIMARY and mde is not None and block["noise_sd_median"][scen] is not None:
                row["mde80_natural_units"] = mde * block["noise_sd_median"][scen]
                row["natural_units"] = UNITS[scen]
            block["scenarios"][scen] = row
        block["pooled"] = pooled_tests(evs, 4000, rng)
        res["subsets"][sname] = block
    return res


def _md(res: dict) -> str:
    s = res["settings"]
    L = [f"# G1 power: the smallest response the per-position check could detect", "",
         f"Generated by `experiments/run_g1_power.py`: {s['window_days']}-day windows, Curve exploit "
         f"{'a crisis window' if s['curve_exploit_is_crisis'] else 'an ordinary period'}, primary reading (collateral ratio), "
         f"{s['sims']} simulated runs per point, seed {s['seed']}. The method is in the script's docstring.", "",
         "Power is the share of simulated runs in which G1's fixed rule passes when every tested event carries a shift of `delta` "
         "placebo standard deviations in the named outcome. MDE is the smallest `delta` on the grid with power of at least 0.8.", ""]
    for sname, b in res["subsets"].items():
        L += [f"## {sname.replace('_', ' ').capitalize()} ({b['n_events']} events)", "",
              "| Shift in | MDE (noise units) | MDE (own units) | Median noise SD | Observed median abs. effect over noise |",
              "| --- | --- | --- | --- | --- |"]
        for scen, r in b["scenarios"].items():
            sd = b["noise_sd_median"].get(scen)
            ob = b["observed_abs_effect_over_noise_median"].get(scen)
            mde = "above 8" if r["mde80_noise_units"] is None else f"{r['mde80_noise_units']:g}"
            nat = f"{r['mde80_natural_units']:.4g}" if "mde80_natural_units" in r else ("n/a" if scen == "all_four" else "above grid")
            L.append(f"| {scen.replace('_', ' ')} | {mde} | {nat} | {'' if sd is None else format(sd, '.4g')} | {'' if ob is None else format(ob, '.2f')} |")
        L += ["", "| delta | " + " | ".join(k.replace('_', ' ') for k in b["scenarios"]) + " |",
              "| --- | " + " | ".join("---" for _ in b["scenarios"]) + " |"]
        for i, dlt in enumerate(s["deltas"]):
            L.append(f"| {dlt:g} | " + " | ".join(f"{b['scenarios'][k]['curve'][i]['power']:.2f}" for k in b["scenarios"]) + " |")
        L += ["", f"Pooled tests, exploratory on this sample (defined after G1's result was known; see the README):", "",
              "| Outcome | Events | Mean abs. score | p | MDE | Directional score | p | MDE |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for o, r in b["pooled"].items():
            a, d = r["mean_abs_score"], r["directional_score"]
            f = lambda m: "above 2" if m is None else f"{m:g}"
            L.append(f"| {o.replace('_', ' ')} | {r['n_events']} | {a['observed']:.2f} | {a['p']:.3f} | {f(a['mde80'])} | "
                     f"{d['observed']:+.2f} | {d['p']:.3f} | {f(d['mde80'])} |")
        L.append("")
    L += ["Own units: " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in UNITS.items()) + ".", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--curve", choices=("crisis", "ordinary"), default="crisis")
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--panel", default=os.path.join(HERE, "results", "g1_positions"))
    ap.add_argument("--events", default=os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.panel, a.events, a.window, a.curve == "crisis", a.sims, a.seed)
    out = a.out or os.path.join(a.panel, f"g1_power_window{a.window}_curve_{a.curve}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "g1_power.json"), "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(out, "g1_power.md"), "w") as fh:
        fh.write(_md(res))
    for sname, b in res["subsets"].items():
        print(sname, b["n_events"], {k: v["mde80_noise_units"] for k, v in b["scenarios"].items()})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
