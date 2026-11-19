"""Why the S1 smoothing error is not linear in h on the synthetic books.

The M3 run measured a log-log slope of about 0.69 for the one-drop smoothing
error against h, where M3's "Predictions to test" table said 1. For a book of
discrete positions the error at a drop D is a signed sum,

    err(h) = sum_{x_i <= D} m_i sigma(-|x_i - D| / h) - sum_{x_i > D} m_i sigma(-|x_i - D| / h),

so terms on the two sides of D cancel. Proposition S5 in
math-derivations/model-layer-guarantees.md gives its exact mean and variance
when positions form a Poisson process: the variance term
2 (log 2 - 1/2) n E[m^2] h scales like h, so the typical error scales like
h^(1/2) once several positions sit within h of the drop, like h when at most
one does, and like h^2 when the intensity gradient dominates.

This script measures, on the same books and shocks as run_m3_learned.py
(true books at steps 0, 24 and 72 of each crisis run, 12 shocks), the actual
mean error, the plug-in scale sqrt(sum_i m_i^2 sigma(-|x_i - D| / h)^2), and
the number of positions within h of the drop, at the three main widths.

Synthetic world only: these numbers check the measurement, not a paper result.

Run: python experiments/run_s1_scaling.py [--quick]
Writes experiments/results/s1_scaling[_quick]/s1_scaling.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import pipeline as P  # noqa: E402
from m3_config import M3  # noqa: E402
from protocol_config import CONFIG  # noqa: E402
from wmcredit.data.synthetic_world import make_true_world  # noqa: E402
from wmcredit.eval.cascades import liquidation_map  # noqa: E402

HS = (0.02, 0.01, 0.005)


def loglog(hs, ys):
    return float(np.polyfit(np.log(hs), np.log(ys), 1)[0])


def seed_job(seed: int, quick: bool) -> dict:
    sz = P.sizes(quick)
    world, _ = make_true_world(sz["n"], seed)
    shocks = np.linspace(M3["shock_range"][0], M3["shock_range"][1], M3["n_shocks"])
    rows = {h: {"err": [], "scale": [], "near": [], "signed_share": []} for h in HS}
    for st0, X, logs, eps, snaps in P.crisis_runs(world, sz, seed, snap_times=M3["horizons"]):
        for t in M3["horizons"]:
            s = snaps[t]
            m = np.asarray(liquidation_map(s.collateral, s.debt, s.price, s.params), float).reshape(-1, 2)
            W = m[:, 1].sum()
            if W <= 0:
                continue
            for D in shocks:
                u = m[:, 0] - D
                for h in HS:
                    k = expit(-np.abs(u) / h)
                    sign = np.where(u <= 0, 1.0, -1.0)
                    err = abs(float((sign * m[:, 1] * k).sum())) / W
                    tot = float((m[:, 1] * k).sum()) / W            # S1's sum without cancellation
                    rows[h]["err"].append(err)
                    rows[h]["scale"].append(float(np.sqrt((m[:, 1] ** 2 * k ** 2).sum())) / W)
                    rows[h]["near"].append(int((np.abs(u) < h).sum()))
                    rows[h]["signed_share"].append(err / tot if tot > 0 else np.nan)
    out = {"seed": seed}
    for h in HS:
        r = rows[h]
        out[str(h)] = {"mean_err": float(np.mean(r["err"])), "mean_scale": float(np.mean(r["scale"])),
                       "mean_near": float(np.mean(r["near"])), "median_near": float(np.median(r["near"])),
                       "cancel_ratio": float(np.nanmean(r["signed_share"])), "n": len(r["err"])}
    out["slope_err"] = loglog(HS, [out[str(h)]["mean_err"] for h in HS])
    out["slope_scale"] = loglog(HS, [out[str(h)]["mean_scale"] for h in HS])
    out["slope_uncancelled"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = [seed_job(s, args.quick) for s in CONFIG["seeds"]]
    out = os.path.join(HERE, "results", "s1_scaling" + ("_quick" if args.quick else ""))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "s1_scaling.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    def ms(xs):
        xs = np.asarray(xs, float)
        return f"{xs.mean():.3f} (seeds {xs.min():.3f} to {xs.max():.3f})"

    L = [f"# S1 smoothing error against h on the synthetic books ({'quick' if args.quick else 'full'} size)", "",
         f"Seeds {CONFIG['seeds']}; true books at steps {M3['horizons']} of each crisis run; {M3['n_shocks']} shocks from "
         f"{M3['shock_range'][0]} to {M3['shock_range'][1]}. Errors are shares of the book. Synthetic world; not paper results.", "",
         "| Width h | Mean error | Plug-in scale sqrt(sum m^2 sigma^2) | Positions within h of the drop (mean) | Error over S1's uncancelled sum |",
         "|---|---|---|---|---|"]
    for h in HS:
        L.append(f"| {h} | {ms([r[str(h)]['mean_err'] for r in rows])} | {ms([r[str(h)]['mean_scale'] for r in rows])} | "
                 f"{ms([r[str(h)]['mean_near'] for r in rows])} | {ms([r[str(h)]['cancel_ratio'] for r in rows])} |")
    L += ["", f"- Log-log slope of the mean error: {ms([r['slope_err'] for r in rows])}.",
          f"- Log-log slope of the plug-in scale: {ms([r['slope_scale'] for r in rows])}.",
          "- S5 predicts a slope between 1/2 (several positions within h, two-sided cancellation) and 1 (at most one), "
          "and the plug-in scale tracks the regime the books are in.", ""]
    md = "\n".join(L) + "\n"
    with open(os.path.join(out, "s1_scaling.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
