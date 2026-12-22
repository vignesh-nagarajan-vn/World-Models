"""Refit uncertainty of the learned agents in E3: the world-model row with the agents fitted on resampled addresses.

    python experiments/run_real_e3_refits.py --stage liquidator --actions ACT_DIR --work WORK
    python experiments/run_real_e3_refits.py --stage fit  --protocol aave_v2 --refits 0 1 2 --actions ACT_DIR --work WORK
    python experiments/run_real_e3_refits.py --stage roll --protocol aave_v2 --refits frozen 0 1 2 --actions ACT_DIR --work WORK
                                             --snapshots SNAP_DIR --prices PRICES_DIR
    python experiments/run_real_e3_refits.py --stage render

Protocol: refit_protocol.json, written before the first refit; its hash is stored with the output. A sensitivity outside
the frozen protocol: it changes no table and selects nothing. The fitted layers of each refit go to WORK/bNN, outside
the repository, laid out like results/w2_real so that real_common.build_world_model loads them unchanged. Rollouts
resume from results/real_e3_refits/refits_<protocol>.json. Real chain data; not a paper result until an author has
checked it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
import run_real_ablations as AB  # noqa: E402
import run_real_e3 as E3  # noqa: E402
import run_w2_borrower_real as WB  # noqa: E402
import run_w2_calibration_real as WC  # noqa: E402
import run_w2_liquidator_real as WL  # noqa: E402
import run_w2_sizes_real as WS  # noqa: E402
from wmcredit.agents.borrower_em import BorrowerEM  # noqa: E402
from wmcredit.agents.calibration import fit_offsets, size_group  # noqa: E402
from wmcredit.agents.flow_sizes import DEBT_EDGES, FlowSizes  # noqa: E402
from wmcredit.agents.train import TrainConfig  # noqa: E402
from wmcredit.baselines.harness import FairnessHarness  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.action_panel import build_exogenous  # noqa: E402
from wmcredit.eval.metrics import tail_table  # noqa: E402

PROTOCOLS = ("aave_v2", "compound_v2")
OUT = os.path.join(HERE, "results", "real_e3_refits")
W2 = os.path.join(HERE, "results", "w2_real")
K, TAG, SEEDS = 6, "_history", (0, 1, 2, 3, 4)
ENTROPY = 20261222


def protocol_hash() -> str:
    with open(os.path.join(HERE, "refit_protocol.json"), "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def folder(work: str, b: int) -> str:
    return os.path.join(work, f"b{b:02d}")


def draw(n: int, b: int, protocol: str, sub: int = 0) -> np.ndarray:
    """How often each of n addresses enters refit b; refit 0 takes every address once."""
    if b == 0:
        return np.ones(n, int)
    rng = np.random.default_rng([ENTROPY, b, PROTOCOLS.index(protocol)] + ([sub] if sub else []))
    return np.bincount(rng.integers(0, n, n), minlength=n)


def expand(address: np.ndarray, times: np.ndarray):
    """Rows and new address ids of a resample. `address` [N] is sorted and compact; address i enters times[i] times, each
    copy as an address of its own with all its rows in order."""
    start = np.searchsorted(address, np.arange(len(times) + 1))
    copies = np.repeat(np.arange(len(times)), times)
    length = (start[1:] - start[:-1])[copies]
    first = np.repeat(start[copies] - np.concatenate([[0], np.cumsum(length)[:-1]]), length)
    return first + np.arange(length.sum()), np.repeat(np.arange(len(copies)), length)


# ---- fits --------------------------------------------------------------------------------------------------------
def fit_liquidators(actions: str, work: str, refits) -> None:
    """The Aave v2 primary slippage fit (run_w2_liquidator_real.run) with the addresses of its training rows resampled."""
    path = os.path.join(actions, "aave_v2_actions.npz")
    r = WL.load_rows("aave_v2", path)
    with np.load(path, allow_pickle=False) as a:
        days, day, z0, user = a["days"], a["day"], a["z"][:, 0], a["user"]
        gas = WL.gas_gwei_by_day()
        ok_day = np.array([np.isfinite(gas.get(d, np.nan)) for d in days]) & np.isfinite(a["eth_usd"]) & (days >= WL.LONDON) & ~WB.crisis_mask(days)
        i = np.where((z0 < 0.0) & ok_day[day])[0]
    if len(i) != len(r["y"]) or not np.allclose(np.exp(z0[i]), r["hf"]):
        raise SystemExit("the eligible rows do not match load_rows")
    tr = ~r["test"]
    uniq, addr = np.unique(user[i][tr], return_inverse=True)
    net, gu, y = r["net"][tr], r["gas_unit"][tr], r["y"][tr]
    base = json.load(open(os.path.join(W2, "w2_liquidator_real.json")))
    primary = next(x for x in base if WL.is_primary(x, "aave_v2"))
    for b in refits:
        for sub in range(1000):
            t = draw(len(uniq), b, "aave_v2", sub)
            w = np.repeat(np.arange(len(y)), t[addr])
            pol, coef = WL.fit(net[w], gu[w], y[w])
            if coef["consistent_with_profit_gate"] or b == 0:
                break
        row = {**primary, "fitted": {k: v for k, v in pol.fitted.items() if k != "wx"}, "coef": {k: v for k, v in coef.items() if k != "exact_logit"},
               "refit": {"b": b, "redraws": sub, "rows": int(len(w)), "liquidated": int(y[w].sum())}}
        for k in ("nll", "by_profit"):                                  # belong to the original fit
            row.pop(k, None)
        os.makedirs(folder(work, b), exist_ok=True)
        json.dump([row] + [x for x in base if x["protocol"] != "aave_v2"], open(os.path.join(folder(work, b), "w2_liquidator_real.json"), "w"), indent=1)
        print(f"liquidator {b}: {row['fitted']} redraws {sub}", flush=True)
    print("frozen", primary["fitted"], flush=True)


class Panel:
    """The training and held-out rows of one protocol, as run_w2_borrower_real.run builds them."""

    def __init__(self, protocol: str, path: str):
        with np.load(path, allow_pickle=False) as f:
            a = {k: f[k] for k in ("days", "users", "eth_usd", "usdc_usd", "day", "user", "z", "action", "frac", "days_since_action", "age_days")}
        days, self.n_users = a["days"], len(a["users"])
        self.names, self.x_raw = build_exogenous(days, a["eth_usd"], a["usdc_usd"], WB.GAS_CSV)
        half = np.array([int(s[:4]) * 2 + (int(s[5:7]) > 6) for s in days]); self.env = half - half.min()
        held = np.array([WB._held_out(str(u)) for u in a["users"]])[a["user"]]
        base = (days < WB.TEST_START)[a["day"]] & ~WB.crisis_mask(days)[a["day"]]
        self.train, self.val = (self._part(a, np.flatnonzero(base & m)) for m in (~held, held))

    @staticmethod
    def _part(a: dict, rows: np.ndarray) -> dict:
        rows = rows[np.lexsort((a["day"][rows], a["user"][rows]))]
        p = {k: a[k][rows] for k in ("user", "day", "z", "action", "frac", "days_since_action", "age_days")}
        p["h"] = WB.history_features(p)
        p["users"], p["address"] = np.unique(p["user"], return_inverse=True)
        return p

    def dataset(self, p: dict, x: np.ndarray, rows=None, address=None):
        s = slice(None) if rows is None else rows
        day = p["day"][s]
        return WB.ActionDataset(np.concatenate([p["z"][s], p["h"][s]], 1), x[day], p["action"][s].astype(np.int64), p["frac"][s],
                                p["address"] if address is None else address, day, self.env[day])


def fit_agents(protocol: str, actions: str, work: str, refits) -> None:
    path = os.path.join(actions, f"{protocol}_actions.npz")
    P = Panel(protocol, path); T = P.train
    acts = WS.load(path)
    date = acts["days"][acts["day"]]
    held = np.array([WB._held_out(str(u)) for u in acts["users"]])[acts["user"]]
    keep = ~WB.crisis_mask(acts["days"])[acts["day"]] & ~acts["liquidated"] & ~held & (date < WB.TEST_START)
    acts = {k: acts[k][keep] for k in ("user", "action", "debt_usd", "z", "net_coll", "net_debt", "closed")}
    group = size_group(T["z"])
    print(f"[{protocol}] train rows {len(T['day'])}, addresses {len(T['users'])}", flush=True)
    for b in refits:
        d = folder(work, b); os.makedirs(d, exist_ok=True)
        name = f"borrower_{protocol}_K{K}{TAG}"
        log = os.path.join(d, f"fit_{protocol}.json")
        if os.path.exists(log):
            continue
        t0 = time.time()
        times = draw(len(T["users"]), b, protocol)
        rows, address = expand(T["address"], times)
        xm, xs = P.x_raw[T["day"][rows]].mean(0), P.x_raw[T["day"][rows]].std(0) + 1e-9
        x = ((P.x_raw - xm) / xs).astype(np.float32)
        cfg = TrainConfig(K=K, hidden=32, em_rounds=8, epochs_per_round=3, restarts=2, gate_mode="sparse", lambda_sparse=2e-3, lambda_inv=1.0,
                          seed=100 * b, verbose=True)
        m = BorrowerEM(cfg, x_dim=x.shape[1], z_dim=12).fit(P.dataset(T, x, rows, address))
        m.gate.hard = False                                             # the last E-step of a fit runs before the gate hardens
        resp = m.e_step(P.dataset(T, x))
        m.gate.hard = True
        val = P.dataset(P.val, x)
        rec = {"b": b, "rows": int(len(rows)), "distinct_addresses": int((times > 0).sum()), "addresses": int(times.sum()),
               "val_nll": m.marginal_nll(val, m.prior(int(val.address.max()) + 1)), "gate_open": [P.names[j] for j in m.gate.selection()["borrower"]],
               "mix": torch.softmax(m.borrower.log_mix, 0).detach().numpy().round(4).tolist()}
        ck = os.path.join(d, name + ".pt")
        torch.save({"borrower": m.borrower.state_dict(), "gate": m.gate.state_dict(), "x_mean": xm, "x_std": xs, "x_names": P.names, "K": K, "z_dim": 12,
                    "history_features": WB.HIST_NAMES, "gate_mode": "sparse", "resp": resp, "train_users": T["users"]}, ck)
        # action sizes and the size calibration on the same draw
        by_user = np.zeros(P.n_users, int); by_user[T["users"]] = times
        w = np.repeat(np.arange(len(acts["user"])), by_user[acts["user"]])
        FlowSizes.fit(acts["action"][w], acts["debt_usd"][w], acts["z"][w, 0], acts["net_coll"][w], acts["net_debt"][w], acts["closed"][w],
                      {"protocol": protocol, "before": WB.TEST_START, "refit": b}).save(os.path.join(d, f"sizes_{protocol}_before2022.npz"))
        order = np.lexsort((T["user"], T["day"]))                       # the panel's row order, which the calibration's subsample follows
        s = WC.subsample(np.repeat(order, times[T["address"]][order]), group)
        f = WC.Fitted(ck)
        off = fit_offsets(f.logits(T["z"][s], T["h"][s], P.x_raw, T["day"][s]), f.types(T["user"][s], P.n_users), T["action"][s].astype(int), group[s])
        np.savez_compressed(os.path.join(d, f"calib_{name}.npz"), offsets=off, debt_edges=np.array(DEBT_EDGES), before=WB.TEST_START)
        for g in ("arbitrageur_daily.pt", "price_process_daily_sparse.pt", f"w2_borrower_real{TAG}.json"):
            shutil.copyfile(os.path.join(W2, g), os.path.join(d, g))
        rec["seconds"] = round(time.time() - t0)
        json.dump(rec, open(log, "w"), indent=1)                        # last, so that a folder with it is complete
        print(f"[{protocol}] refit {b}: val NLL {rec['val_nll']:.4f}, gate {rec['gate_open']}, {rec['distinct_addresses']} distinct addresses "
              f"({rec['seconds']} s)", flush=True)


# ---- rollouts ----------------------------------------------------------------------------------------------------
def roll(protocol: str, a) -> None:
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, W2)
    H, ctx, R = AB.REAL["H_days"], AB.REAL["context_days"], AB.REAL["e3"]["rollout_days"]
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, RC.params_by_day(data))
    val_w, test_w, _, train_end = AB.windows(data, H, y, u, ctx)
    ref = json.load(open(os.path.join(HERE, "results", "real_e3_seed0", "e3.json")))[protocol]["windows"]
    if {"validation": [w["window"].label for w in val_w], "test": [w["window"].label for w in test_w]} != ref:
        raise SystemExit(f"{protocol}: the windows differ from E3's")
    scale = RC.selection_scale(data, H, train_end)
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    covered = np.zeros(len(data.days), bool)
    for w in test_w:
        covered[w["t0"]: w["t0"] + min(R, len(data.days) - w["t0"])] = True
    real = np.concatenate([E3.daily_cascades(np.nan_to_num(liq_usd[s: e])) for s, e in E3._runs(covered)])
    path = os.path.join(OUT, f"refits_{protocol}.json")
    h = protocol_hash()
    res = json.load(open(path)) if os.path.exists(path) else {"protocol": protocol, "protocol_hash": h, "refits": {}}
    if res["protocol_hash"] != h:
        raise SystemExit(f"{path} was written under another refit_protocol.json")
    res["n_real_cascades"] = int(len(real))
    for b in a.refits:
        rec = res["refits"].setdefault(b, {"seeds": {}})
        if b != "frozen":
            data.w2_dir = folder(a.work, int(b))
            rec["fit"] = json.load(open(os.path.join(data.w2_dir, f"fit_{protocol}.json")))
            rec["liquidator"] = {k: json.load(open(os.path.join(data.w2_dir, "w2_liquidator_real.json")))[0][k] for k in ("fitted", "refit")}
        else:
            data.w2_dir = W2
        for seed in SEEDS:
            if str(seed) in rec["seeds"]:
                continue
            t0 = time.time()
            val, test, sizes = AB.score_row(lambda: AB.build(data, "full"), "full", FairnessHarness(AB.B, scale, seed=seed), val_w, test_w, data, seed, 6, R, covered)
            tt = tail_table(sizes, real)
            res.update(hill_real=tt["hill_real"], cvar_real=tt["cvar_real"])
            rec["seeds"][str(seed)] = {**AB.metrics_of(val, test, tt), "cvar": tt["cvar_model"], "seconds": round(time.time() - t0)}
            m = rec["seeds"][str(seed)]
            print(f"[{protocol}] refit {b} seed {seed}: CRPS {m['test_metric']:.3f} Hill {m['hill']:.2f} KS {m['ks_upper']:.3f} CVaR {m['cvar'] / 1e6:.1f}M "
                  f"n {m['n_cascades']} ({m['seconds']} s)", flush=True)
            json.dump(res, open(path + ".tmp", "w"), indent=1, default=E3._json)
            os.replace(path + ".tmp", path)
        if b == "frozen":
            abl = json.load(open(os.path.join(HERE, "results", "real_ablations", f"ablations_{protocol}.json")))["seeds"]
            gap = max(abs(rec["seeds"][str(s)][m] - abl[f"full/{s}"][m]) for s in SEEDS for m in ("test_metric", "hill", "ks_upper", "n_cascades"))
            print(f"[{protocol}] frozen checkpoint against the 'full' row of real_ablations: largest difference {gap:.1e}", flush=True)
            if gap > 1e-9:
                raise SystemExit("the driver does not reproduce the frozen model")


# ---- report ------------------------------------------------------------------------------------------------------
METRICS = {"test_metric": ("Test scaled CRPS", 1.0, 2), "hill": ("Hill", 1.0, 2), "ks_upper": ("KS upper", 1.0, 2), "cvar": ("CVaR, $M", 1e-6, 1), "n_cascades": ("Cascades", 1.0, 0)}


def summary(protocol: str) -> dict:
    r = json.load(open(os.path.join(OUT, f"refits_{protocol}.json")))
    done = lambda b: len(r["refits"].get(b, {}).get("seeds", {})) == len(SEEDS)
    table = lambda b, m: np.array([r["refits"][b]["seeds"][str(s)][m] if r["refits"][b]["seeds"][str(s)][m] is not None else np.nan for s in SEEDS], float)
    used = []
    while done(str(len(used) + 1)):                                     # the first n complete refits in order
        used.append(str(len(used) + 1))
    base = json.load(open(os.path.join(HERE, "results", "real_e3_seeds", "seeds.json")))[protocol]
    exposure = json.load(open(os.path.join(HERE, "results", "real_e3_seeds", "exposure.json")))
    out = {"n": len(used), "hill_real": r["hill_real"], "cvar_real": r["cvar_real"], "metrics": {}, "fits": {b: r["refits"][b].get("fit") for b in ["0"] + used if b in r["refits"]},
           "liquidators": {b: r["refits"][b].get("liquidator") for b in used}}
    for m in METRICS:
        v = np.array([table(b, m) for b in used])
        means = np.nanmean(v, 1); within = float(np.nanmean(np.nanvar(v, 1, ddof=1)))
        out["metrics"][m] = {"mean": float(means.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
                             "min": float(means.min()), "max": float(means.max()), "rollout_sd": within ** 0.5,
                             "refit_sd": float(max(0.0, means.var(ddof=1) - within / len(SEEDS)) ** 0.5), "undefined": int(np.isnan(v).sum()),
                             "per_refit": means.tolist(), **{k: float(np.nanmean(table(b, m))) for k, b in (("frozen", "frozen"), ("refit0", "0")) if done(b)}}
    crps, ks, cv = (np.array(out["metrics"][m]["per_refit"]) for m in ("test_metric", "ks_upper", "cvar"))
    others = [k for k, v in base.items() if isinstance(v, dict) and "crps" in v and k != "world_model"]
    out["crps_below"] = {k: [int((crps < base[k]["crps"]["mean"]).sum()), base[k]["crps"]["mean"]] for k in others}
    out["ks_below"] = {k: [int((ks < base[k]["ks_upper"]["mean"]).sum()), base[k]["ks_upper"]["mean"]] for k in others if base[k].get("ks_upper") and base[k]["ks_upper"].get("mean") is not None}
    out["cvar_below_real"] = int((cv < r["cvar_real"]).sum())
    out["exposure_keys"] = list(exposure)[:5]
    return out


def render() -> str:
    L = ["# E3 with the learned agents refitted on resampled addresses", "",
         f"Protocol: refit_protocol.json (sha256 {protocol_hash()[:16]}), written before the first refit. Generated by "
         "`experiments/run_real_e3_refits.py`. A sensitivity outside the frozen protocol. Each refit resamples the training addresses with "
         "replacement and refits the borrower policy, its type posterior, the action sizes, the size calibration and the liquidator costs; the "
         "arbitrageur, the price process and every setting stay. The value of a refit is its mean over rollout seeds 0 to 4. Real chain data; "
         "not a paper result until an author has checked it.", ""]
    res = {}
    for p in PROTOCOLS:
        if not os.path.exists(os.path.join(OUT, f"refits_{p}.json")):
            continue
        s = res[p] = summary(p)
        L += [f"## {p}", "", f"{s['n']} refits. Realised: Hill {s['hill_real']:.2f}, CVaR ${s['cvar_real'] / 1e6:.1f}M.", "",
              "| Metric | Frozen fit | Mean over refits | 95% range over refits | SD between refits | SD over rollout seeds | Refit 0 (original data) |",
              "| --- |" + " --- |" * 6]
        for m, (name, c, n) in METRICS.items():
            v = s["metrics"][m]; f = lambda q: "" if v.get(q) is None else f"{c * v[q]:.{n}f}"
            L.append(f"| {name} | {f('frozen')} | {f('mean')} | [{f('lo')}, {f('hi')}] | {c * v['refit_sd']:.{n + 1}f} | {c * v['rollout_sd']:.{n + 1}f} | {f('refit0')} |")
        L += ["", "Refits with a CRPS below the baseline's five-seed mean: " + ", ".join(f"{k} ({v[1]:.2f}) {v[0]} of {s['n']}" for k, v in s["crps_below"].items()) + ".", "",
              "Refits with a KS below the baseline's mean: " + ", ".join(f"{k} ({v[1]:.2f}) {v[0]} of {s['n']}" for k, v in s["ks_below"].items()) + ".", "",
              f"Refits with a CVaR below the realised one: {s['cvar_below_real']} of {s['n']}.", ""]
        nll = [v["val_nll"] for b, v in s["fits"].items() if b != "0" and v]
        gates = [tuple(v["gate_open"]) for b, v in s["fits"].items() if b != "0" and v]
        L += [f"Held-out NLL of the refitted borrowers: {min(nll):.4f} to {max(nll):.4f}. Gate open: " +
              "; ".join(f"{', '.join(g) or 'nothing'} in {gates.count(g)}" for g in sorted(set(gates))) + ".", ""]
        lq = [v["fitted"] for v in s["liquidators"].values() if v]
        L += [f"Liquidator: gas units {min(q['gas_units'] for q in lq):,.0f} to {max(q['gas_units'] for q in lq):,.0f}, margin "
              f"${min(q['margin'] for q in lq):,.0f} to ${max(q['margin'] for q in lq):,.0f}, redraws {sum(v['refit']['redraws'] for v in s['liquidators'].values())}.", ""]
    json.dump({"protocol_hash": protocol_hash(), "summary": res}, open(os.path.join(OUT, "refits.json"), "w"), indent=1)
    text = "\n".join(L)
    open(os.path.join(OUT, "refits.md"), "w", encoding="utf-8", newline="\n").write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("liquidator", "fit", "roll", "render"), required=True)
    ap.add_argument("--protocol", choices=PROTOCOLS)
    ap.add_argument("--refits", nargs="+", default=[str(b) for b in range(21)])
    ap.add_argument("--actions"); ap.add_argument("--work"); ap.add_argument("--snapshots"); ap.add_argument("--prices")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", 7)))
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "render":
        print(render())
    elif a.stage == "liquidator":
        fit_liquidators(a.actions, a.work, [int(b) for b in a.refits])
    elif a.stage == "fit":
        fit_agents(a.protocol, a.actions, a.work, [int(b) for b in a.refits])
    else:
        roll(a.protocol, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
