"""E3 tails for the sequence baselines on real data: RSSM and transformer cascade statistics over the 30-day test rollouts.

    python experiments/run_real_e3_seq_tails.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR [--w2 results/w2_real]
                                                --seed S [--protocol aave_v2|compound_v2|both] [--out results/real_e3_seq_tails] [--quick]
    python experiments/run_real_e3_seq_tails.py --aggregate [--out results/real_e3_seq_tails]

run_real_e3.py scores the two sequence baselines on the 7-day outcomes only, so its tail table (Hill, upper-tail KS, CVaR,
cascade count against the realised cascades) has no RSSM or transformer row. This script fills them in. Per protocol and
seed it rebuilds the data, the validation and test windows, the training segments and the realised cascade sample exactly
as run_real_e3.run_protocol does, refits each sequence model with the configuration E3 selected for that seed
(results/real_e3_seed{S}/e3.json, the same fit call, steps and batch), rolls it 30 days from every test window with
n_rep sample draws (seed ROLL * S + r), turns column 0 of the series (log1p of liquidated USD, baselines/common.py) into
liquidated USD per day and applies the daily cascade definition (CONFIG real.e3.daily_cascade_definition). It also
re-scores the refit on the 7-day test windows under the harness convention (n_samples of the tuning budget, seed S) and
prints that scaled CRPS next to the one in e3.json, so the report can say how close the refit is to the selected model.

Protocol: CONFIG["real"] of protocol_config.py, frozen 2026-12-06 (the protocol hash is written next to the output). The
rows this script adds are not a selection step: the configurations come from E3's validation pick and nothing is tuned.
Outputs: results/real_e3_seq_tails/{seed{S}.json, seed{S}.md, config_frozen.json}; --aggregate writes seq_tails.json and
seq_tails.md over every seed{S}.json with the ci() and fmt() conventions of aggregate_real_e3_seeds.py. Real chain data;
not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
from aggregate_real_e3_seeds import DEGENERATE, ci, fmt  # noqa: E402
from protocol_config import CONFIG, REAL_SECTIONS, freeze  # noqa: E402
from run_real_e3 import ROLL, _json, _runs, daily_cascades  # noqa: E402
from wmcredit.baselines.harness import scaled_crps  # noqa: E402
from wmcredit.baselines.rssm import RSSMBaseline, RSSMConfig  # noqa: E402
from wmcredit.baselines.transformer_wm import TransformerBaseline, TWMConfig  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.metrics import tail_table  # noqa: E402

REAL = CONFIG["real"]; B = CONFIG["tuning_budget"]
OUT = os.path.join(HERE, "results", "real_e3_seq_tails")
MODELS = ("rssm", "transformer")
LIQ_COL = 0        # column 0 of the aggregate series is log1p of liquidated USD per day (common.outcomes_from_y)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots"); ap.add_argument("--prices"); ap.add_argument("--actions")
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="one of CONFIG seeds; the E3 run of the same seed supplies the configurations")
    ap.add_argument("--aggregate", action="store_true", help="combine the seed{S}.json files in --out instead of running")
    a = ap.parse_args(argv)
    if a.aggregate:
        return aggregate(a.out)
    if not (a.snapshots and a.prices and a.actions):
        ap.error("--snapshots, --prices and --actions are required unless --aggregate")
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 1))))
    os.makedirs(a.out, exist_ok=True)
    h = freeze(a.out, REAL_SECTIONS)
    results = {"seed": a.seed, "quick": bool(a.quick), "protocol_hash": h}
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        t0 = time.time()
        results[protocol] = run_protocol(protocol, a)
        results[protocol]["seconds"] = round(time.time() - t0)
        json.dump(results, open(os.path.join(a.out, f"seed{a.seed}.json"), "w"), indent=1, default=_json)
        print(f"[{protocol}] done in {results[protocol]['seconds']} s", flush=True)
    md = render_seed(results, h)
    open(os.path.join(a.out, f"seed{a.seed}.md"), "w", encoding="utf-8").write(md)
    print(md)
    return 0


def e3_selection(seed: int) -> tuple:
    """(path, e3.json contents) of the E3 run whose configurations this seed reuses."""
    p = os.path.join(HERE, "results", f"real_e3_seed{seed}", "e3.json")
    if not os.path.exists(p):
        if seed != 0:
            raise SystemExit(f"{p} is missing: run run_real_e3.py --seed {seed} first (only seed 0 falls back to results/real_e3)")
        p = os.path.join(HERE, "results", "real_e3", "e3.json")
    return p, json.load(open(p, encoding="utf-8"))


def fit_model(name: str, cfg: dict, seed: int, steps: int, ctx: int, train: dict):
    """The fit call of run_real_e3.run_protocol, with E3's selected configuration."""
    if name == "rssm":
        m = RSSMBaseline(RSSMConfig(steps=steps, seed=seed, lr=cfg["lr"], hidden=cfg["width"], seq_len=ctx, batch=16))
    else:
        m = TransformerBaseline(TWMConfig(steps=steps, seed=seed, lr=cfg["lr"], d_model=cfg["width"], seq_len=ctx, batch=16))
    return m.fit(train["seq"], val_series=train["seq_val"] or None)


def run_protocol(protocol: str, a) -> dict:
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    H, ctx, R = REAL["H_days"], REAL["context_days"], REAL["e3"]["rollout_days"]
    days = data.days; D = len(days)
    crisis = RC.crisis_mask(days)
    pbd = RC.params_by_day(data)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, pbd)
    train_end = data.day_index.get(REAL["train_end"], int(np.searchsorted(np.array(days), REAL["train_end"])))
    split = int(0.8 * train_end)
    # ---- windows, as run_real_e3.run_protocol builds them
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly")]
    pre_casc = [e for e in data.snapshots if e["why"].startswith("pre-cascade")]
    val_entries = [e for e in monthly if e["date"] in data.day_index and data.t(e["date"]) < train_end - H and not crisis[data.t(e["date"])]]
    val_entries = val_entries[-B["n_val_windows"]:]
    val_start = data.t(val_entries[0]["date"]) if val_entries else split
    test_entries = [e for e in monthly if e["date"] >= REAL["train_end"] and e["date"] in data.day_index
                    and crisis[min(data.t(e["date"]) + H, D - 1)] or (e["why"].startswith("monthly") and e["date"] >= REAL["train_end"]
                    and e["date"] in data.day_index and RC.crisis_of(e["date"]) is not None)]
    test_entries += [e for e in pre_casc if e["date"] >= REAL["train_end"]]
    seen = set(); tests = []
    for e in test_entries:
        if e["file"] not in seen:
            seen.add(e["file"]); tests.append(e)
    val_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in val_entries) if w]
    test_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in tests) if w]
    if a.quick:
        test_w = test_w[:4]
    if len(val_w) != B["n_val_windows"]:
        raise SystemExit(f"{protocol}: {len(val_w)} validation windows available, the budget needs {B['n_val_windows']}")
    print(f"[{protocol}] {len(val_w)} validation windows, {len(test_w)} test windows", flush=True)
    # ---- E3's selection and test scores for this seed
    e3_path, e3 = e3_selection(a.seed)
    if protocol not in e3 or "selected" not in e3[protocol]:
        raise SystemExit(f"{e3_path} has no {protocol} run; run run_real_e3.py --seed {a.seed} --protocol {protocol} first")
    e3p = e3[protocol]
    e3_tests = e3p["windows"]["test"]
    labels = [w["window"].label for w in test_w]
    if not a.quick and labels != e3_tests:
        raise SystemExit(f"{protocol}: test windows {labels} differ from {e3_path} {e3_tests}")
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    scale = RC.selection_scale(data, H, train_end)
    # ---- training data for the sequence baselines (run_real_e3: non-crisis days before the first validation window, validation after it)
    tr_mask = np.zeros(D, bool); tr_mask[:val_start] = True; tr_mask &= ~crisis
    va_mask = np.zeros(D, bool); va_mask[val_start:train_end] = True; va_mask &= ~crisis
    train = {"seq": RC.segments(y, u, tr_mask), "seq_val": RC.segments(y, u, va_mask, min_len=ctx + H)}
    seq_steps = 300 if a.quick else 1500
    n_rep = 2 if a.quick else 6
    ns = B["n_samples"]
    # ---- the realised cascade sample over the union of the covered test days, as run_real_e3
    covered = np.zeros(D, bool)
    for w in test_w:
        t0 = w["t0"]; covered[t0: min(R, D - t0) + t0] = True
    real_all = np.concatenate([daily_cascades(np.nan_to_num(liq_usd[a_: b_])) for a_, b_ in _runs(covered)]) if covered.any() else np.zeros(0)
    out = {"protocol": protocol, "seed": a.seed, "e3_source": os.path.relpath(e3_path, HERE), "windows": {"validation": [w["window"].label for w in val_w], "test": labels},
           "rollout_days": R, "n_rep": n_rep, "seq_steps": seq_steps, "n_samples_crps": ns, "scale": scale.tolist(),
           "n_train_segments": len(train["seq"]), "n_val_segments": len(train["seq_val"]), "n_real_cascades": int(len(real_all)), "models": {}}
    for name in MODELS:
        cfg = e3p["selected"][name]
        t_fit = time.time()
        m = fit_model(name, cfg, a.seed, seq_steps, ctx, train)
        t_fit = time.time() - t_fit
        # 7-day test CRPS under the harness convention (FairnessHarness._score: n_samples of the budget, seed = the harness seed)
        sc = []
        for w in test_w:
            ew = w["window"]
            s = m.predict_outcomes(ew.y_ctx, ew.u_ctx, ew.u_future, ew.debt0, ns, a.seed)[:, [0, 4]]
            sc.append(scaled_crps(s, ew.observed, scale))
        refit_crps = float(np.mean(sc))
        e3_crps = float(e3p["harness"][name]["test"]["selection_metric"])
        # 30-day rollouts: column 0 of the series is log1p of liquidated USD per day
        sizes, rows = [], []
        t_roll = time.time()
        for w in test_w:
            t0 = w["t0"]; Rw = min(R, D - t0)
            ew = w["window"]
            u_future = u[t0: t0 + Rw]
            series = np.concatenate([m.sample_series(ew.y_ctx, ew.u_ctx, u_future, 1, ROLL * a.seed + r) for r in range(n_rep)])
            liq = np.expm1(np.maximum(series[:, :, LIQ_COL], 0.0))        # [n_rep, Rw] liquidated USD per day
            sizes.append(np.concatenate([daily_cascades(row) for row in liq])); rows.extend(list(liq))
        t_roll = time.time() - t_roll
        all_sizes = np.concatenate(sizes) if sizes else np.zeros(0)
        tails = tail_table(all_sizes, real_all)
        out["models"][name] = {"config": cfg, "tails": tails, "n_cascades": int(len(all_sizes)), "refit_test_crps": refit_crps, "e3_test_crps": e3_crps,
                               "val_nll": getattr(m, "val_nll", None), "day_share_with_liquidation": float(np.mean(np.concatenate(rows) > 0)) if rows else None,
                               "fit_seconds": round(t_fit, 1), "rollout_seconds": round(t_roll, 1), "seconds": round(t_fit + t_roll, 1)}
        print(f"[{protocol}] {name} {cfg}: refit test scaled CRPS {refit_crps:.3f} (e3.json {e3_crps:.3f}); {len(all_sizes)} cascades, "
              f"Hill {_hill(tails['hill_model'])}, KS upper {tails['ks_upper']:.3f}, CVaR {tails['cvar_model']:.3g}; realised {len(real_all)} cascades, "
              f"Hill {tails['hill_real']:.2f}; fit {t_fit:.0f} s, rollouts {t_roll:.0f} s", flush=True)
    return out


def _hill(v) -> str:
    """A Hill index above DEGENERATE means every cascade has the same size (aggregate_real_e3_seeds)."""
    return "degenerate" if v is None or not np.isfinite(v) or v > DEGENERATE else f"{v:.2f}"


def render_seed(results: dict, h: str) -> str:
    L = [f"# E3 sequence-baseline tails on real data, seed {results['seed']}", "",
         f"Protocol hash {h} (protocol_config.CONFIG['real']). Generated by `experiments/run_real_e3_seq_tails.py`"
         f"{' with --quick (300 steps, 2 rollouts, 4 test windows)' if results.get('quick') else ''}. "
         "Real chain data; not a paper result until an author has checked it.", ""]
    for p, r in results.items():
        if not isinstance(r, dict) or "models" not in r:
            continue
        any_t = next(iter(r["models"].values()))["tails"]
        lvl = int(round(100 * any_t["cvar_level"]))
        L += [f"## {p}", "", f"Configurations from `{r['e3_source']}`. Test windows ({len(r['windows']['test'])}): {r['windows']['test']}. "
              f"{r['rollout_days']}-day rollouts, {r['n_rep']} per window, {r['seq_steps']} training steps. Realised cascades over the covered test days "
              f"{r['n_real_cascades']}: Hill {any_t['hill_real']:.2f} [{any_t['hill_real_ci'][0]:.2f}, {any_t['hill_real_ci'][1]:.2f}], CVaR{lvl} {any_t['cvar_real']:.3g}.", "",
              f"| Model | Config | n cascades | Hill | CVaR{lvl} | KS upper | jump freq | Refit test CRPS | e3.json test CRPS | Seconds |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, d in r["models"].items():
            t = d["tails"]
            L.append(f"| {name} | {d['config']} | {d['n_cascades']} | {_hill(t['hill_model'])} [{_hill(t['hill_model_ci'][0])}, {_hill(t['hill_model_ci'][1])}] | "
                     f"{t['cvar_model']:.3g} | {t['ks_upper']:.3f} | {t['jump_freq_model']:.3f} | {d['refit_test_crps']:.3f} | {d['e3_test_crps']:.3f} | {d['seconds']:.0f} |")
        L.append("")
    return "\n".join(L) + "\n"


def aggregate(out_dir: str) -> int:
    """Combine seed{S}.json files: mean and Student-t interval per protocol and model, as aggregate_real_e3_seeds.py."""
    paths = sorted(glob.glob(os.path.join(out_dir, "seed*.json")), key=lambda p: int(re.findall(r"seed(\d+)\.json$", p)[0]))
    runs = [json.load(open(p, encoding="utf-8")) for p in paths]
    if not runs:
        raise SystemExit(f"no seed*.json in {out_dir}")
    hashes = {r.get("protocol_hash") for r in runs}
    if len(hashes) > 1:
        raise SystemExit(f"seed files were written under different protocol hashes: {hashes}")
    out, L = {}, ["# E3 sequence-baseline tails on real data over seeds", "",
                  f"Generated by `experiments/run_real_e3_seq_tails.py --aggregate` from {len(runs)} runs ({', '.join(os.path.basename(p) for p in paths)}"
                  f"{'; quick runs included' if any(r.get('quick') for r in runs) else ''}). Each run refits the RSSM and the transformer with the configuration "
                  "E3 selected for that seed and rolls them 30 days from the E3 test states; the cascade statistics follow run_real_e3.py's daily definition. "
                  "Mean over seeds with a Student-t 95% interval (counts can show a negative lower end; read them as 0). Cascade counts pool six rollouts per test window, so they do not compare with the realised count; real_e3_seeds/exposure.md has both per window. A Hill index is degenerate when every "
                  "cascade has one size. Real chain data; not a paper result until an author has checked it.", ""]
    for proto in ("aave_v2", "compound_v2"):
        rs = [r[proto] for r in runs if proto in r and isinstance(r[proto], dict) and "models" in r[proto]]
        if not rs:
            continue
        seeds = [r["seed"] for r in rs]
        t0 = next(iter(rs[0]["models"].values()))["tails"]
        L += [f"## {proto}", "", f"Seeds: {seeds}. Realised cascades over the test days: {t0['n_real']}, Hill {t0['hill_real']:.2f}.", "",
              "| Model | Hill | KS upper | CVaR | Cascades | Refit test CRPS | e3.json test CRPS | Configurations |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        out[proto] = {"seeds": seeds, "n_real": t0["n_real"], "hill_real": t0["hill_real"], "cvar_real": t0["cvar_real"], "cvar_level": t0["cvar_level"]}
        for m in MODELS:
            ds = [r["models"].get(m) for r in rs]
            tl = [d["tails"] if d else None for d in ds]
            hv = [t["hill_model"] if t else None for t in tl]
            n_deg = sum(1 for v in hv if v is not None and np.isfinite(v) and v >= DEGENERATE)
            hill = ci([v if v is not None and v < DEGENERATE else None for v in hv]); ks = ci([t["ks_upper"] if t else None for t in tl])
            cv = ci([t["cvar_model"] if t else None for t in tl]); nc = ci([t["n_model"] if t else None for t in tl])
            refit = ci([d["refit_test_crps"] if d else None for d in ds]); e3c = ci([d["e3_test_crps"] if d else None for d in ds])
            sel = {}
            for d in ds:
                if d:
                    k = json.dumps(d["config"], sort_keys=True); sel[k] = sel.get(k, 0) + 1
            out[proto][m] = {"hill": hill, "hill_degenerate_seeds": n_deg, "ks_upper": ks, "cvar": cv, "n_cascades": nc,
                             "refit_test_crps": refit, "e3_test_crps": e3c, "selected": sel}
            deg = f" (degenerate in {n_deg})" if n_deg else ""
            L.append(f"| {m} | {fmt(hill)}{deg} | {fmt(ks)} | {_cvar(cv)} | {fmt(nc, 0)} | {fmt(refit)} | {fmt(e3c)} | {'; '.join(f'{k} x{v}' for k, v in sel.items())} |")
        L.append("")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(out_dir, "seq_tails.json"), "w"), indent=1, default=_json)
    open(os.path.join(out_dir, "seq_tails.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def _cvar(c) -> str:
    """fmt() in significant figures, for USD-sized CVaR."""
    if c is None:
        return "n/a"
    if c["lo"] is None:
        return f"{c['mean']:.3g} (1 seed)"
    return f"{c['mean']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}]"


if __name__ == "__main__":
    sys.exit(main())
