"""Run the RQ1 to RQ3 protocols of run_smoke.py over several seeds and report
every metric with a confidence interval.

One seed is one replication: its own draw of borrower types, books, exogenous
paths, crisis and event histories, and its own training runs. The frozen
protocol (experiments/protocol_config.py) is written to the output directory
before the first seed starts. Seeds already finished under the same protocol
hash are reused; seeds from another hash stop the run.

Output (default experiments/results/multiseed_quick or multiseed_full):
  config_frozen.json   the protocol and its hash
  seed_<k>/            the single-seed output of run_smoke.py
  multiseed.json       n, mean, sd and Student-t interval for every scalar metric
  multiseed.md         headline tables

Run:  python experiments/run_multiseed.py --quick [--seeds 0 1 2 3 4] [--jobs 5]

Synthetic world only. These numbers check the pipeline and are not paper results.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from protocol_config import CONFIG, MULTISEED_SECTIONS, SMOKE_SECTIONS, config_hash, freeze
from wmcredit.eval.stats import aggregate, flatten, fmt, paired_summary
from wmcredit.world_model import OUTCOMES

LEVEL = CONFIG["ci"]["level"]


def run_seeds(out: str, seeds, quick: bool, jobs: int) -> None:
    h = config_hash(SMOKE_SECTIONS)
    todo = []
    for s in seeds:
        d = os.path.join(out, f"seed_{s}")
        rj = os.path.join(d, "results.json")
        if os.path.exists(rj):
            with open(rj) as f:
                got = json.load(f)["config"].get("protocol_hash")
            if got != h:
                raise SystemExit(f"{rj} was produced under protocol {got}, current is {h}")
            continue
        todo.append(s)
    threads = max(1, (os.cpu_count() or 4) // max(1, min(jobs, len(todo) or 1)))
    running = []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < jobs:
            s = todo.pop(0)
            d = os.path.join(out, f"seed_{s}")
            os.makedirs(d, exist_ok=True)
            env = dict(os.environ, WM_OUT=d, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONIOENCODING="utf-8")
            cmd = [sys.executable, os.path.join(HERE, "run_smoke.py"), "--seed", str(s)] + (["--quick"] if quick else [])
            logf = open(os.path.join(d, "run.log"), "w", encoding="utf-8")
            running.append((s, subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT), logf))
            print(f"[{time.time() - t0:6.0f}s] started seed {s}", flush=True)
        time.sleep(2.0)
        for item in list(running):
            s, proc, logf = item
            if proc.poll() is not None:
                logf.close()
                running.remove(item)
                if proc.returncode != 0:
                    raise SystemExit(f"seed {s} failed (exit {proc.returncode}); see {os.path.join(out, f'seed_{s}', 'run.log')}")
                print(f"[{time.time() - t0:6.0f}s] finished seed {s}", flush=True)


def derived(R: dict) -> dict:
    """Per-seed quantities that need two entries of the results tree."""
    d = {}
    for variant, row in R["rq1"].items():
        tr = row["truth"]
        for name, m in row["models"].items():
            if "behavioral" not in m:
                continue
            for j, o in enumerate(OUTCOMES):
                d[f"rq1/{variant}/{name}/composition_error/{o}"] = m["composition"][j] - tr["composition"][j]
                d[f"rq1/{variant}/{name}/behavioral_error/{o}"] = m["behavioral"][j] - tr["behavioral"][j]
            se = m["composition_se"][0]
            d[f"rq1/{variant}/{name}/composition_error_in_se/liq_volume"] = (m["composition"][0] - tr["composition"][0]) / se if se > 0 else float("nan")
            d[f"rq1/{variant}/{name}/placebo_rejects"] = float(m["placebo_p_liq_volume"] <= CONFIG["rq1_test"]["placebo_alpha"])
    for name, t in R["rq3"]["tails_own_prices"].items():
        d[f"rq3/own/{name}/hill_gap"] = t["hill_model"] - t["hill_real"]
        d[f"rq3/own/{name}/cvar_ratio"] = t["cvar_model"] / t["cvar_real"] if t["cvar_real"] else float("nan")
        d[f"rq3/own/{name}/jump_freq_gap"] = t["jump_freq_model"] - t["jump_freq_real"]
    for name, t in R["rq3"]["tails"].items():
        d[f"rq3/given/{name}/hill_gap"] = t["hill_model"] - t["hill_real"]
        d[f"rq3/given/{name}/cvar_ratio"] = t["cvar_model"] / t["cvar_real"] if t["cvar_real"] else float("nan")
    return d


def collect(out: str, seeds):
    runs, raw = [], []
    for s in seeds:
        with open(os.path.join(out, f"seed_{s}", "results.json")) as f:
            R = json.load(f)
        raw.append(R)
        flat = flatten({k: v for k, v in R.items() if k != "config"}, names={len(OUTCOMES): OUTCOMES})
        flat.update(derived(R))
        runs.append(flat)
    return runs, raw


def vals(runs, key):
    return [r.get(key, float("nan")) for r in runs]


def write_report(out: str, seeds, runs, raw, quick: bool) -> None:
    agg = aggregate(runs, LEVEL)
    A = lambda k: fmt(agg.get(k))
    cfg = raw[0]["config"]
    L = [f"# Multi-seed results (synthetic world, {'quick' if quick else 'full'} size)", "",
         f"Seeds {list(seeds)}, protocol hash `{config_hash(MULTISEED_SECTIONS)}`, sizes {{n: {cfg['n']}, T_train: {cfg['T_train']}, T_crisis: {cfg['T_crisis']}, H: {cfg['H']}}}.",
         f"Each cell is the mean over seeds with a {int(100 * LEVEL)}% Student-t interval in brackets (n = {len(seeds)} seeds).",
         "All numbers are on the synthetic world. They check the pipeline and the estimators and are not paper results.", ""]
    if quick:
        L += ["The quick size under-trains the latent types and is a pipeline check only.", ""]
    # ---- W2
    L += ["## W2 recovery", "", "| Arm | Type accuracy | Liquidator slope | Gas units | Price sigma0 | Impact psi |", "|---|---|---|---|---|---|"]
    for arm in ["sparse", "dense", "none"]:
        L.append(f"| {arm} | {A(f'w2/{arm}/type_accuracy')} | {A(f'w2/{arm}/liquidator/alpha')} | {A(f'w2/{arm}/liquidator/gas_units')} | "
                 f"{A(f'w2/{arm}/price/sigma0')} | {A(f'w2/{arm}/price/psi')} |")
    # ---- RQ1
    L += ["", "## RQ1: held-out governance change", "",
          "Liquidated volume over the post-event window (USD). Errors are estimate minus truth, so an interval that covers 0 means no detected bias.",
          f"The placebo test rejects when p <= {CONFIG['rq1_test']['placebo_alpha']}. With {CONFIG['sizes']['quick' if quick else 'full']['n_placebo']} placebo windows the smallest "
          f"possible p is {1 / (CONFIG['sizes']['quick' if quick else 'full']['n_placebo'] + 1):.3f}, so this run cannot reject at that level.", ""]
    for variant in raw[0]["rq1"]:
        L += [f"### {variant}", "", "| Model | Composition error | Composition error / MC se | Behavioral error | Placebo p | Share of seeds rejecting | CRPS post-event (given innovations) | CRPS post-event (own prices) |", "|---|---|---|---|---|---|---|---|"]
        t = f"rq1/{variant}"
        L.append(f"| truth (level) | C = {A(t + '/truth/composition/liq_volume')} | | B = {A(t + '/truth/behavioral/liq_volume')} | | | | |")
        for name in raw[0]["rq1"][variant]["models"]:
            b = f"{t}/models/{name}"
            L.append(f"| {name} | {A(f'{t}/{name}/composition_error/liq_volume') if f'{t}/{name}/composition_error/liq_volume' in agg else ''} | "
                     f"{A(f'{t}/{name}/composition_error_in_se/liq_volume') if f'{t}/{name}/composition_error_in_se/liq_volume' in agg else ''} | "
                     f"{A(f'{t}/{name}/behavioral_error/liq_volume') if f'{t}/{name}/behavioral_error/liq_volume' in agg else ''} | "
                     f"{A(b + '/placebo_p_liq_volume') if b + '/placebo_p_liq_volume' in agg else ''} | "
                     f"{A(f'{t}/{name}/placebo_rejects') if f'{t}/{name}/placebo_rejects' in agg else ''} | "
                     f"{A(b + '/crps_post_event/liq_volume') if b + '/crps_post_event/liq_volume' in agg else ''} | "
                     f"{A(b + '/crps_post_event_own_prices/liq_volume') if b + '/crps_post_event_own_prices/liq_volume' in agg else ''} |")
        L.append("")
    # ---- RQ2
    L += ["## RQ2: held-out crisis", "", "Held-out negative log-likelihood per row (lower is better):", "",
          "| Arm | borrower | liquidator | arbitrageur | price |", "|---|---|---|---|---|"]
    for arm in raw[0]["rq2"]["held_out_nll"]:
        b = f"rq2/held_out_nll/{arm}"
        L.append(f"| {arm} | {A(b + '/borrower')} | {A(b + '/liquidator')} | {A(b + '/arbitrageur')} | {A(b + '/price')} |")
    for title, key in (("Rollout CRPS, every model on its own prices", "crps"), ("Rollout CRPS, simulators conditioned on the realised innovations", "crps_given_price_path")):
        L += ["", f"{title} (lower is better). The last column is the paired difference from wm_sparse on liquidated volume; an interval excluding 0 is marked.", "",
              "| Model | liq_volume | n_liq | bad_debt | utilization | minus wm_sparse (liq_volume) |", "|---|---|---|---|---|---|"]
        ref = vals(runs, f"rq2/{key}/wm_sparse/liq_volume")
        for name in raw[0]["rq2"][key]:
            b = f"rq2/{key}/{name}"
            pd_ = paired_summary(vals(runs, b + "/liq_volume"), ref, LEVEL)
            mark = " *" if pd_["excludes_zero"] else ""
            L.append(f"| {name} | {A(b + '/liq_volume')} | {A(b + '/n_liq')} | {A(b + '/bad_debt')} | {A(b + '/utilization')} | "
                     f"{'' if name == 'wm_sparse' else fmt(pd_) + mark} |")
    # ---- RQ3
    L += ["", "## RQ3: cascade tails in the crisis", "",
          f"Realised cascades per seed: {A('rq3/n_real_cascades')}. Realised Hill index: {A('rq3/tails_own_prices/wm_sparse/hill_real')}.", ""]
    for title, key, dk in (("Every model generates its own series", "tails_own_prices", "own"), ("Simulators conditioned on the realised innovations", "tails", "given")):
        L += [f"{title}. Hill gap is model minus realised, CVaR ratio is model over realised, KS is the upper-tail distance.", "",
              "| Model | n cascades | Hill gap | CVaR ratio | KS upper | Jump frequency | KS minus wm_sparse |", "|---|---|---|---|---|---|---|"]
        ref = vals(runs, f"rq3/{key}/wm_sparse/ks_upper")
        for name in raw[0]["rq3"][key]:
            b = f"rq3/{key}/{name}"
            pd_ = paired_summary(vals(runs, b + "/ks_upper"), ref, LEVEL)
            mark = " *" if pd_["excludes_zero"] else ""
            L.append(f"| {name} | {A(b + '/n_model')} | {A(f'rq3/{dk}/{name}/hill_gap')} | {A(f'rq3/{dk}/{name}/cvar_ratio')} | {A(b + '/ks_upper')} | "
                     f"{A(b + '/jump_freq_model')} | {'' if name == 'wm_sparse' else fmt(pd_) + mark} |")
        L.append("")
    L += ["### M1 check (Corollary 1 with a smoothed map)", "",
          f"Largest cascade error over the bound (must stay at or below 1): {A('rq3/m1_check/max_error_over_bound')}. "
          f"Correlation of the error with eta / (1 - lambda): {A('rq3/m1_check/corr_error_vs_eta_over_1_minus_lambda')}. "
          f"Subcritical cases per seed: {A('rq3/m1_check/n_subcritical')}.", "",
          "A missing value (n below the seed count) means the statistic was undefined for that seed, for example a Hill index on fewer than five cascades.", ""]
    with open(os.path.join(out, "multiseed.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "multiseed.json"), "w") as f:
        json.dump({"protocol_hash": config_hash(MULTISEED_SECTIONS), "seeds": list(seeds), "level": LEVEL, "quick": quick, "metrics": agg}, f, indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-only", action="store_true", help="rebuild the tables from finished seeds")
    a = ap.parse_args()
    if len(a.seeds) < 5:
        print(f"warning: {len(a.seeds)} seeds; the tracker asks for at least 5", flush=True)
    out = a.out or os.path.join(HERE, "results", "multiseed_quick" if a.quick else "multiseed_full")
    freeze(out, MULTISEED_SECTIONS)
    if not a.report_only:
        run_seeds(out, a.seeds, a.quick, a.jobs)
    runs, raw = collect(out, a.seeds)
    write_report(out, a.seeds, runs, raw, a.quick)


if __name__ == "__main__":
    main()
