"""How much the CRPS comparison of Table 1 depends on which test windows it uses.

    python experiments/check_real_e3_windows.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR --protocol aave_v2
    python experiments/check_real_e3_windows.py --render

e3.json keeps the mean score over the test windows only, and its intervals cover rollout seeds. This check rescores the
simulators window by window with the saved configuration of each seed, and first requires that their mean equals the
number in e3.json. It then resamples windows. Test states cluster around a few crises, so the unit that is
resampled is a group of windows that start no more than 45 days apart.

Written 2026-12-22, after Table 1 had been seen and before any per-window score had been. It selects nothing. Real chain
data; not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from itertools import product

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
import run_real_ablations as AB  # noqa: E402
import run_real_e3 as E3  # noqa: E402
from wmcredit.baselines.abm import ABMBaseline, GBMPrice, RuleBorrower  # noqa: E402
from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline  # noqa: E402
from wmcredit.baselines.harness import scaled_crps  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.sim.simulator import WorldConfig  # noqa: E402

OUT = os.path.join(HERE, "results", "real_e3_windows")
SEEDS = (0, 1, 2, 3, 4)
GAP_DAYS = 45
MODELS = {"world_model": "World model (Table 1)", "world_model_rule_liquidator": "World model, ABM's liquidator", "abm": "Hand-coded ABM", "aggregate_borrower": "Aggregate borrower"}


def score(protocol: str, a) -> None:
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, os.path.join(HERE, "results", "w2_real"))
    H, ctx = AB.REAL["H_days"], AB.REAL["context_days"]
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, RC.params_by_day(data))
    val_w, test_w, _, train_end = AB.windows(data, H, y, u, ctx)
    scale = RC.selection_scale(data, H, train_end)
    ns = int(AB.B["n_samples"])
    # the ABM of run_real_e3.fit_abm: its price volatility and rule thresholds come from the training days
    mask = np.zeros(len(data.days), bool); mask[: data.t(val_w[0]["entry"]["date"])] = True; mask &= ~RC.crisis_mask(data.days)
    sigma = float(np.std(np.nan_to_num(data.extras["ret"][:train_end][mask[:train_end]])))
    abms = {}

    def abm(cfg):
        key = json.dumps(cfg, sort_keys=True)
        if key not in abms:
            m = ABMBaseline(WorldConfig(dt=1.0 / 365.0, dex_eth_reserve=float(np.median([v for k, v in data.eth_depth.items() if k < AB.REAL["train_end"]]))))
            m.borrower = RuleBorrower(topup_frac=cfg["topup_frac"], repay_frac=cfg["repay_frac"]); m.price = GBMPrice(sigma=sigma, psi=0.0)
            abms[key] = E3._calibrate_abm_real(m, data, val_w[0]["book"].state, {"tr_mask": mask})
        return abms[key]

    out = {"protocol": protocol, "windows": [w["window"].label for w in test_w], "scores": {m: [] for m in MODELS}}
    abl = json.load(open(os.path.join(HERE, "results", "real_ablations", f"ablations_{protocol}.json")))["seeds"]
    for seed in SEEDS:
        e = json.load(open(os.path.join(HERE, "results", f"real_e3_seed{seed}", "e3.json")))[protocol]
        assert e["windows"]["test"] == out["windows"]
        make = {"world_model": lambda: RC.build_world_model(data, e["selected"]["world_model"]["arm"]), "abm": lambda: abm(e["selected"]["abm"]),
                "world_model_rule_liquidator": lambda: AB.build(data, "rule_liquidator"),
                "aggregate_borrower": lambda: AggregateBorrowerBaseline(RC.build_world_model(data, e["selected"]["aggregate_borrower"]["arm"]))}
        for name in MODELS:
            t0 = time.time(); m = make[name]()
            for w in val_w:                                             # the harness scores validation first, which moves the type generator
                RC.prepare(m, w["window"])
            s = np.array([scaled_crps(RC.prepare(m, w["window"]).rollout(w["window"].state, w["window"].X, ns, seed)[:, [0, 4]], w["window"].observed, scale).mean() for w in test_w])
            want = abl[f"rule_liquidator/{seed}"]["test_metric"] if name == "world_model_rule_liquidator" else e["harness"][name]["test"]["selection_metric"]
            print(f"[{protocol}] seed {seed} {name}: {s.mean():.4f}, saved {want:.4f} ({time.time() - t0:.0f} s)", flush=True)
            if abs(s.mean() - want) > 1e-6:
                raise SystemExit("the rescored model does not reproduce the saved run")
            out["scores"][name].append(s.tolist())
    json.dump(out, open(os.path.join(OUT, f"windows_{protocol}.json"), "w"), indent=1)


def groups(labels) -> np.ndarray:
    """Group index per window: consecutive windows at most GAP_DAYS apart share a group."""
    d = [dt.date.fromisoformat(x.split("@")[1]) for x in labels]
    g, k = np.zeros(len(d), int), 0
    order = np.argsort([x.toordinal() for x in d])
    for a_, b_ in zip(order[:-1], order[1:]):
        k += (d[b_] - d[a_]).days > GAP_DAYS
        g[b_] = k
    return g


def compare(d: np.ndarray, g: np.ndarray, B: int = 20000) -> dict:
    """Paired differences per window: their mean, a group-bootstrap 95% interval and a sign-flip test over groups."""
    K = g.max() + 1
    tot, n = np.array([d[g == k].sum() for k in range(K)]), np.array([(g == k).sum() for k in range(K)])
    i = np.random.default_rng(0).integers(0, K, (B, K))
    lo, hi = np.quantile(tot[i].sum(1) / n[i].sum(1), [0.025, 0.975])
    flips = np.array(list(product((1, -1), repeat=K)))
    p = float((np.abs(flips @ tot) >= abs(tot.sum()) - 1e-12).mean())
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_sign_flip": p, "windows_better": int((d < 0).sum()), "windows": len(d), "groups": int(K),
            "groups_better": int((tot < 0).sum()), "largest_share": float(np.abs(d).max() / np.abs(d).sum())}


def render() -> str:
    L = ["# Table 1's CRPS comparison, window by window", "",
         "Generated by `experiments/check_real_e3_windows.py`. Scaled CRPS per test window, mean over the five seeds of Table 1; the mean over windows reproduces "
         "e3.json. Intervals resample groups of windows no more than 45 days apart, 20,000 draws; p is an exact two-sided sign-flip test over groups. Negative favors "
         "the first model. Written after Table 1 had been seen. Real chain data; not a paper result until an author has checked it.", ""]
    res = {}
    for p in ("aave_v2", "compound_v2"):
        path = os.path.join(OUT, f"windows_{p}.json")
        if not os.path.exists(path):
            continue
        r = json.load(open(path)); g = groups(r["windows"]); s = {m: np.mean(v, 0) for m, v in r["scores"].items()}
        pairs = [("world_model", "abm"), ("world_model_rule_liquidator", "abm"), ("world_model", "aggregate_borrower"), ("abm", "aggregate_borrower")]
        res[p] = {"groups": g.tolist(), "per_window": {m: v.tolist() for m, v in s.items()}, "pairs": {f"{x} - {z}": compare(s[x] - s[z], g) for x, z in pairs}}
        L += [f"## {p}", "", "| First | Second | Mean difference | 95% over window groups | p | Windows ahead | Groups ahead | Largest window's share of the total difference |", "| --- |" + " --- |" * 7]
        for x, z in pairs:
            c = res[p]["pairs"][f"{x} - {z}"]
            L.append(f"| {MODELS[x]} | {MODELS[z]} | {c['mean']:.2f} | [{c['lo']:.2f}, {c['hi']:.2f}] | {c['p_sign_flip']:.3f} | {c['windows_better']} of {c['windows']} | {c['groups_better']} of {c['groups']} | {c['largest_share']:.2f} |")
        pre = np.array([not x.endswith("-01") for x in r["windows"]])       # monthly snapshots fall on day 1, the others are the states before a large cascade
        res[p]["by_kind"] = {k: {"windows": int(q.sum()), "mean": {m: float(v[q].mean()) for m, v in s.items()},
                                 "world_model_ahead_of_abm": int((s["world_model"][q] < s["abm"][q]).sum())} for k, q in (("before a large cascade", pre), ("crisis months", ~pre))}
        L += ["", "| States | Windows | " + " | ".join(MODELS.values()) + " | World model ahead of the ABM |", "| --- | --- |" + " --- |" * (len(MODELS) + 1)]
        L += [f"| {k} | {v['windows']} | " + " | ".join(f"{v['mean'][m]:.2f}" for m in MODELS) + f" | {v['world_model_ahead_of_abm']} of {v['windows']} |" for k, v in res[p]["by_kind"].items()]
        L += ["", "| Window | Group | " + " | ".join(MODELS.values()) + " |", "| --- | --- |" + " --- |" * len(MODELS)]
        for j in np.argsort(r["windows"]):
            L.append(f"| {r['windows'][j].split('@')[1]} | {g[j]} | " + " | ".join(f"{s[m][j]:.2f}" for m in MODELS) + " |")
        L.append("")
    json.dump(res, open(os.path.join(OUT, "windows.json"), "w"), indent=1)
    text = "\n".join(L)
    open(os.path.join(OUT, "windows.md"), "w", encoding="utf-8", newline="\n").write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots"); ap.add_argument("--prices"); ap.add_argument("--actions"); ap.add_argument("--protocol", choices=("aave_v2", "compound_v2"))
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", 4)))
    os.makedirs(OUT, exist_ok=True)
    if a.render:
        print(render())
    else:
        score(a.protocol, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
