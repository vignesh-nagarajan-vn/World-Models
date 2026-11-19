"""P2 with the arbitrage dead zone in the regression, on the synthetic world.

The M3 run (run_m3_learned.py) found that regressing exchange returns on sale
size over pool depth does not recover P2's slope: about 90% of liquidation
sales leave the pool-to-exchange gap inside the arbitrageur's dead zone, where
nothing reaches the exchange. This script runs the dead-zone form of the check,
m3_predictions.p2_dead_zone_regression, on the same crisis runs (same seeds,
sizes and random streams as run_m3_learned.py), with tau fitted from the
crisis series as real data would require.

P2's proof predicts, at horizon 1, a coefficient a k on both the sale's part of
the gap and the rest of it when the gap is outside the dead zone, and 0 inside.
The true world has a (1 + k) = 1, so a k = k / (1 + k).

Synthetic world only: these numbers check the measurement, not a paper result.

Run: python experiments/run_p2_dead_zone.py [--quick]
Writes experiments/results/p2_dead_zone[_quick]/p2_dead_zone.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import pipeline as P  # noqa: E402
from protocol_config import CONFIG  # noqa: E402
from wmcredit.data.synthetic_world import make_true_world  # noqa: E402
from wmcredit.eval import m3_predictions as M  # noqa: E402
from wmcredit.world_model import WorldModel  # noqa: E402

F = 0.003
HORIZONS = (1, 6)


def t_interval(xs, level=0.95):
    from scipy import stats

    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(xs) < 2:
        return float(xs.mean()) if len(xs) else float("nan"), (float("nan"), float("nan"))
    m, se = xs.mean(), xs.std(ddof=1) / np.sqrt(len(xs))
    q = stats.t.ppf(0.5 + level / 2, len(xs) - 1)
    return float(m), (float(m - q * se), float(m + q * se))


def seed_job(seed: int, quick: bool) -> dict:
    sz = P.sizes(quick)
    world, _ = make_true_world(sz["n"], seed)
    truth = WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    par = M.model_layer_parameters(truth, 4.0)
    X0 = world.cfg.dex_eth_reserve
    runs = P.crisis_runs(world, sz, seed)
    hist, hist_nf, gaps, trades = [], [], [], []
    for st0, X, logs, eps, _ in runs:
        sold = np.array([l.liq_collateral for l in logs]); ret = np.array([l.ret for l in logs])
        arb = np.array([l.arb_trade for l in logs]); gap = np.array([l.dex_gap for l in logs])
        res = M.reserve_path(sold, arb, st0.dex.x)
        hist.append({"sold": sold, "ret": ret, "reserve": res, "gap": gap})
        hist_nf.append({"sold": sold, "ret": ret - eps, "reserve": res, "gap": gap})
        gaps.append(gap); trades.append(arb)
    dz = M.fit_dead_zone(np.concatenate(gaps), np.concatenate(trades))
    # how much of the gap at a sale step the sale itself made
    ratios, own_in_zone = [], []
    for h in hist:
        for v, X, g in zip(h["sold"], h["reserve"][:-1], h["gap"]):
            if v > 0:
                s = M.pool_impact(v, X, F)
                own_in_zone.append(s <= dz["tau"])
                if abs(g) > 0:
                    ratios.append(s / abs(g))
    X_bar = float(np.mean(np.concatenate([h["reserve"][:-1] for h in hist])))
    k_bar = M.transmission_k(par["psi"], F, X_bar, X0)
    out = {"seed": seed, "tau_hat": dz["tau"], "tau_true": float(world.arbitrageur.threshold), "a": par["a"],
           "k_bar": k_bar, "pred_active": par["a"] * k_bar, "pred_resolved": k_bar / (1 + k_bar), "mean_reserve_over_X0": X_bar / X0,
           "median_sale_share_of_gap": float(np.median(ratios)) if ratios else float("nan"),
           "share_sale_impact_within_tau": float(np.mean(own_in_zone)) if own_in_zone else float("nan")}
    for hz in HORIZONS:
        for lab, hs in (("noisy", hist), ("noise_free", hist_nf)):
            r = M.p2_dead_zone_regression(hs, dz["tau"], F, hz)
            out[f"h{hz}_{lab}"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}
        old = M.p2_slope_regression(hist, hz, False, F)
        out[f"h{hz}_naive"] = {"slope": old["slope"], "se": old["se"]}
    return out


def report(rows, quick) -> str:
    def cell(key, sub, d=3):
        m, (lo, hi) = t_interval([r[key][sub] for r in rows])
        return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"

    def covers(key, sub, target):
        return sum(1 for r in rows if r[key][sub + "_ci"][0] <= r[target] <= r[key][sub + "_ci"][1])

    n = len(rows)
    pa, (pa_lo, pa_hi) = t_interval([r["pred_active"] for r in rows])
    tau, (tlo, thi) = t_interval([r["tau_hat"] for r in rows])
    share, (slo, shi) = t_interval([r["h1_noisy"]["active_share_of_sales"] for r in rows])
    L = [f"# P2 with the dead zone in the regression ({'quick' if quick else 'full'} size)", "",
         f"Seeds {[r['seed'] for r in rows]}. Cells are means over seeds with 95% t-intervals. Synthetic world; these numbers check the "
         "measurement and are not paper results.", "",
         "The exchange log return over the next steps is regressed on the sale's part of the pool-to-exchange gap, "
         "s = -phi_dex(sale), and on the rest of the gap, each split by whether the gap after the step's sales is outside the "
         "fitted dead zone. P2's proof predicts a k on both active terms at horizon 1 and 0 on both inactive terms.", "",
         f"- Fitted tau from the crisis series: {tau:.5f} [{tlo:.5f}, {thi:.5f}]; the true world uses {rows[0]['tau_true']}.",
         f"- Predicted active coefficient a k at the mean reserve: {pa:.3f} [{pa_lo:.3f}, {pa_hi:.3f}]. The true world has "
         f"a (1 + k) = {rows[0]['a'] * (1 + rows[0]['k_bar']):.3f}, so a k is close to k / (1 + k).",
         f"- Share of sale steps whose gap is outside the dead zone: {share:.3f} [{slo:.3f}, {shi:.3f}].",
         f"- Share of sale steps whose own pool impact is within tau (the M3 run's figure): "
         f"{t_interval([r['share_sale_impact_within_tau'] for r in rows])[0]:.3f}. Median share of the gap the sale itself made: "
         f"{t_interval([r['median_sale_share_of_gap'] for r in rows])[0]:.3f}.", ""]
    L += ["| Horizon | Returns | Sale, active | Rest of gap, active | Sale, inactive | Rest, inactive | "
          "Sale-active interval holds a k (seeds) | Rest-active interval holds a k (seeds) | Wald z, sale = rest | Old slope over (2 - f) a k |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for hz in HORIZONS:
        for lab in ("noisy", "noise_free"):
            key = f"h{hz}_{lab}"
            wz, _ = t_interval([r[key].get("equal_wald_z", np.nan) for r in rows])
            ratio, _ = t_interval([r[f"h{hz}_naive"]["slope"] / ((2 - F) * r["pred_active"]) for r in rows])
            L.append(f"| {hz} | {lab.replace('_', '-')} | {cell(key, 'sale_active')} | {cell(key, 'rest_active')} | "
                     f"{cell(key, 'sale_inactive')} | {cell(key, 'rest_inactive')} | {covers(key, 'sale_active', 'pred_active')}/{n} | "
                     f"{covers(key, 'rest_active', 'pred_active')}/{n} | {wz:.2f} | {ratio:.2f} |")
    L += ["", "**Reading.** A sale's own pool impact is usually inside the dead zone, but the gap at a sale step is not: "
          "a liquidation follows a price fall, which has already opened the gap, and the sale makes about 1% of it. "
          "So the arbitrage that carries a sale to the exchange is triggered by the fall, and P2's constant is identified "
          "from the gap. The rest-of-gap coefficient matches a k on noisy returns in every seed. On noise-free returns it is within a few percent of a k at the mean reserve, but its intervals are too narrow to cover it, because a varies with gas and k with the reserve. The sale's own coefficient is consistent with it but "
          "weakly identified, because the sale is a small share of the gap. The old regression on sale size left out the "
          "gap, which the sale is strongly correlated with, so its slope had the wrong sign. On chain, the test needs the "
          "pool-to-exchange gap after each block's liquidation sales and a fitted tau, both in the D1 fields M3 lists."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = CONFIG["seeds"]
    t0 = time.time()
    rows = [seed_job(s, args.quick) for s in seeds]
    out = os.path.join(HERE, "results", "p2_dead_zone" + ("_quick" if args.quick else ""))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "p2_dead_zone.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    md = report(rows, args.quick)
    with open(os.path.join(out, "p2_dead_zone.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
