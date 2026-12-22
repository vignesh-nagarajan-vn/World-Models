"""M1 on a learned model's map error: a month-ahead forecast of the book, scored as a liquidation map.

    python experiments/run_real_m1_forecast.py --snapshots SNAP_DIR --prices experiments/results/d1_prices --actions ACT_DIR
                                               [--dev] [--render]

Protocol: m1_forecast_protocol.json, fixed before any window from 2022 on was run. --dev runs 2021 windows only, for
debugging, and writes nothing. Real chain data; not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.special import erf
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import real_common as RC  # noqa: E402
import run_real_e3 as E3  # noqa: E402
from check_real_e3_defence import Frozen, Realised  # noqa: E402
from wmcredit.baselines.abm import ABMBaseline, GBMPrice, RuleBorrower  # noqa: E402
from wmcredit.baselines.aggregate_borrower import aggregate_state  # noqa: E402
from wmcredit.eval import exchange_depth as XD  # noqa: E402
from wmcredit.eval.cascades import smoothed_density, lambda_hat  # noqa: E402
from wmcredit.eval.m1_predictions import cascade_case  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402
from wmcredit.sim.simulator import WorldConfig  # noqa: E402

PROTO = os.path.join(HERE, "m1_forecast_protocol.json")
OUT = os.path.join(HERE, "results", "real_m1_forecast")
SHOCKS, H_BW, N_ROLL = (0.05, 0.1, 0.2, 0.3), 0.01, 10
MODELS = ("learned", "frozen_borrowers", "abm", "aggregate")
LABEL = {"learned": "World model (learned borrowers)", "frozen_borrowers": "Same simulator, borrowers never act", "abm": "Hand-coded ABM", "aggregate": "One aggregate borrower"}


class Curve:
    """The forced-sale curve of a map, sorted once."""

    def __init__(self, m):
        o = np.argsort(m[:, 0]); self.x = m[o, 0]; self.c = np.concatenate([[0.0], np.cumsum(m[o, 1])]); self.m = m

    def V(self, D):
        return self.c[np.searchsorted(self.x, D, side="right")]

    def lfp(self, shock, L):
        D = shock
        for _ in range(len(self.x) + 2):
            Dn = shock + L * float(self.V(D))
            if Dn <= D + 1e-12:
                return D
            D = Dn
        raise RuntimeError("no fixed point")


def sup_gap(a: Curve, b: Curve, lo: float) -> float:
    pts = np.unique(np.concatenate([a.x, b.x])); pts = np.concatenate([[lo], pts[pts > lo]])
    left = np.maximum(pts - 1e-12, lo)
    return float(max(np.abs(a.V(pts) - b.V(pts)).max(), np.abs(a.V(left) - b.V(left)).max()))


def lambda_on(m, L, lo, hi, h=H_BW):
    """cascades.lambda_hat on the same grid, skipping points past the last position, where the density is 0. Near lambda = 1 the
    interval of Corollary 1 can be millions wide, and the whole grid does not fit in memory."""
    n = max(int((hi - lo) / (h / 2)) + 2, 10); step = (hi - lo) / (n - 1)
    k = min(n, max(int((m[:, 0].max() + 12 * h - lo) / step) + 2, 1)) if len(m) else 1
    if k == n:
        return lambda_hat(m, L, lo, hi, h)
    return max(float(L * smoothed_density(m, lo + step * np.arange(j, min(j + 200, k)), h).max()) for j in range(0, k, 200))


class Truth:
    """The true map at one date with what every forecast is compared against."""

    def __init__(self, m, L):
        self.m, self.L, self.cur = m, L, Curve(m)
        self.grid = np.linspace(-1.1, 2.1, 6400)
        self.Vh = np.zeros_like(self.grid)
        for k in range(0, len(m), 500):
            q = m[k: k + 500]
            self.Vh += (q[:, 1][None] * 0.5 * (1 + erf((self.grid[:, None] - q[:, 0][None]) / (H_BW * np.sqrt(2))))).sum(1)
        self.eta1 = float(np.abs(self.cur.V(self.grid) - self.Vh).max())
        self.D, self.Dh, self.lam = {}, {}, {}
        for s in SHOCKS:
            self.D[s] = self.cur.lfp(s, L)
            D = s
            for _ in range(10000):
                Dn = s + L * float(np.interp(D, self.grid, self.Vh))
                if Dn <= D + 1e-12:
                    break
                D = Dn
            self.Dh[s] = D
            self.lam[s] = lambda_hat(m, L, s, max(self.D[s], s + 0.01), H_BW)

    def bound(self, eta2, s):
        """Corollary 1, as in m1_predictions.corollary1."""
        eta, lam = max(self.eta1, eta2), None
        for _ in range(100):
            if lam is not None and lam >= 1:
                return float("inf")
            new = lambda_on(self.m, self.L, s, self.Dh[s] + self.L * eta / (1 - (lam or 0.0)))
            if lam is not None and new <= lam + 1e-12:
                return self.L * (self.eta1 + eta2) / (1 - lam)
            lam = new
        return float("inf")

    def score(self, m):
        f = Curve(m if len(m) else np.zeros((0, 2)))
        eta2 = float(np.abs(f.V(self.grid) - self.Vh).max())
        return [{"error": abs(self.D[s] - f.lfp(s, self.L)), "eta": sup_gap(self.cur, f, s), "bound": self.bound(eta2, s)} for s in SHOCKS]


CRPS_GRID = np.linspace(0.05, 1.0, 400)


def curve_on_grid(m):
    return Curve(m if len(m) else np.zeros((0, 2))).V(CRPS_GRID)


def curve_crps(V, v_true):
    """CRPS of the forced-selling curve, averaged over the drops of CRPS_GRID; V [rollouts, grid]. A point forecast scores
    its absolute error, a spread forecast is not charged for the spread itself."""
    n = len(V)
    pairs = np.abs(V[:, None] - V[None]).mean(2).sum() / (n * (n - 1)) if n > 1 else 0.0
    return float(np.abs(V - v_true).mean() - 0.5 * pairs)


def clip(m):
    return m[(m[:, 0] > -1.0) & (m[:, 0] < 2.0) & (m[:, 1] > 0)] if len(m) else m


def abm_for(data, snap_val):
    """The Table 1 ABM: its seed-0 validation choice, calibrated as in run_real_e3."""
    cfg = json.load(open(os.path.join(HERE, "results", "real_e3_seed0", "e3.json")))[data.protocol]
    crisis = RC.crisis_mask(data.days); vs = data.t(cfg["windows"]["validation"][0].split("@")[1])
    tr = np.zeros(len(data.days), bool); tr[:vs] = True; tr &= ~crisis
    m = ABMBaseline(WorldConfig(dt=1.0 / 365.0, dex_eth_reserve=float(np.median([v for k, v in data.eth_depth.items() if k < RC.REAL["train_end"]]))))
    c = cfg["selected"]["abm"]
    m.borrower = RuleBorrower(topup_frac=c["topup_frac"], repay_frac=c["repay_frac"]); m.price = GBMPrice(sigma=0.0, psi=0.0)
    te = data.t(RC.REAL["train_end"])
    m.price = GBMPrice(sigma=float(np.std(np.nan_to_num(data.extras["ret"][:te][tr[:te]]))), psi=0.0)
    return E3._calibrate_abm_real(m, data, snap_val, {"tr_mask": tr})


def run_protocol(protocol, a):
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    cex = XD.daily_L_phi(XD.load_depth(os.path.join(a.prices, "depth_daily.csv.gz")), data.eth_depth, "WETH")
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly") and e["date"] in data.day_index]
    lo, hi = ("2021-02-01", "2021-05-01") if a.dev else (RC.REAL["train_end"], "9999")
    pairs = [(x, y) for x, y in zip(monthly[:-1], monthly[1:]) if lo <= x["date"] < hi]
    val0 = json.load(open(os.path.join(HERE, "results", "real_e3_seed0", "e3.json")))[protocol]["windows"]["validation"][0].split("@")[1]
    abm = abm_for(data, RC.snapshot_state(data, next(e for e in monthly if e["date"] == val0)).state)
    wm = RC.build_world_model(data, "sparse+history"); fz = RC.build_world_model(data, "sparse+history"); fz.borrower = Frozen()
    rows, dropped = [], []
    if a.shard:
        i, n = map(int, a.shard.split("/")); pairs = pairs[i::n]
    for e0, e1 in pairs:
        t = time.time(); t0, t1 = data.t(e0["date"]), data.t(e1["date"])
        b0, b1 = RC.snapshot_state(data, e0), RC.snapshot_state(data, e1)
        L = XD.L_phi_at(cex, e1["date"])
        snap = PositionSnapshot.load(os.path.join(data.snap_dir, e1["file"]))
        both = sorted(set(b0.users) & set(b1.users))
        if L is None or not b0.kept or not b1.kept or not both:
            dropped.append(e0["date"]); continue
        truth = {"all": Truth(E3._true_eth_map(snap, b1.users), L["L_phi"]), "cohort": Truth(E3._true_eth_map(snap, both), L["L_phi"])}
        in_both = np.isin(b0.users, both)
        ret, X = data.extras["ret"][t0: t1], data.X[t0: t1]
        row = {"t0": e0["date"], "t1": e1["date"], "L_phi": L["L_phi"], "n0": len(b0.users), "n1": len(b1.users), "n_both": len(both), "models": {}, "check": []}
        for k, T in truth.items():
            row[k] = {"mass": float(T.m[:, 1].sum()), "D": [T.D[s] for s in SHOCKS], "lambda": [T.lam[s] for s in SHOCKS]}
        for name in MODELS:
            model = {"learned": wm, "frozen_borrowers": fz, "abm": abm, "aggregate": wm}[name]
            old = model.price; res = {"all": [], "cohort": []}; curves = {"all": [], "cohort": []}
            model.price = Realised(ret); sim = model.simulator()
            for r in range(N_ROLL):
                if name == "learned":                              # types drawn afresh per rollout, seeded by window and rollout so shards agree
                    model.borrower.rng = np.random.default_rng([int(e0["date"].replace("-", "")), r]); model.borrower.set_positions(list(b0.users), e0["date"])
                elif name == "aggregate":
                    model.borrower.types = None                    # one type from the mixing weights, drawn with the rollout's seed
                st = aggregate_state(b0.state) if name == "aggregate" else b0.state.copy()
                sim.run(st, X, np.random.default_rng(r), record=False)
                for k, T in truth.items():
                    s2 = st
                    if k == "cohort" and name != "aggregate":
                        s2 = st.copy(); s2.collateral, s2.debt = st.collateral[in_both], st.debt[in_both]
                    m = clip(wm.liquidation_map(s2)); res[k].append(T.score(m)); curves[k].append(curve_on_grid(m))
                    if a.dev and r == 0 and k == "all" and len(m):   # the fast code against the package's own
                        for i, s in enumerate(SHOCKS):
                            c = cascade_case(T.m, m, s, L["L_phi"], None, H_BW); q = res[k][-1][i]
                            row["check"].append([name, s, c["error_map"] - q["error"], c["eta"] / q["eta"] - 1 if q["eta"] else 0.0, c["bound_map"], q["bound"]])
            model.price = old
            row["models"][name] = {k: {q: [[v[i][q] for v in vs] for i in range(len(SHOCKS))] for q in ("error", "eta", "bound")} for k, vs in res.items()}
            for k, T in truth.items():
                row["models"][name][k]["crps"] = curve_crps(np.array(curves[k]), curve_on_grid(T.m))
        rows.append(row)
        g = lambda n: np.mean(row["models"][n]["all"]["eta"]) / row["all"]["mass"]
        msg = " ".join(f"{n} {g(n):.2f}" for n in MODELS) if a.dev else ""
        print(f"[{protocol}] {e0['date']} n {row['n0']}->{row['n1']} ({row['n_both']}) {msg} {time.time() - t:.0f} s", flush=True)
        if a.dev:
            for c in row["check"]:
                print("   ", c)
    return {"rows": rows, "dropped": dropped}


# ------------------------------------------------------------------------------------------------ analysis
def arrays(res, model, scope):
    R = res["rows"]; f = lambda q: np.array([[np.mean(r["models"][model][scope][q][i]) for i in range(len(SHOCKS))] for r in R])
    lam = np.array([r[scope]["lambda"] for r in R]); L = np.array([r["L_phi"] for r in R])[:, None]
    return f("error"), f("eta"), lam, L, np.array([r[scope]["mass"] for r in R])


def shifted_rho(err, pred, ok):
    """Mean over shocks of Spearman's rho between err and every circular shift of pred; entry 0 is the statistic."""
    n = len(err); out = np.zeros(n)
    for k in range(n):
        v = []
        for i in range(err.shape[1]):
            p, o = np.roll(pred[:, i], k), np.roll(ok[:, i], k)
            if o.sum() >= 8 and np.ptp(err[o, i]) > 0 and np.ptp(p[o]) > 0:
                v.append(np.corrcoef(rankdata(err[o, i]), rankdata(p[o]))[0, 1])
        out[k] = np.mean(v) if v else 0.0
    return out


def rho_test(res, pred_of, scope, resp_of=lambda e, eta, L: e):
    S = {}
    for p, r in res.items():
        e, eta, lam, L, _ = arrays(r, "learned", scope)
        pred, ok = pred_of(eta, lam, L); S[p] = shifted_rho(resp_of(e, eta, L), pred, ok)
    a, b = S.values(); joint = (a[:, None] + b[None, :]) / 2
    return {"rho": float(joint[0, 0]), "p": float((joint >= joint[0, 0] - 1e-12).mean()),
            "by_protocol": {p: {"rho": float(s[0]), "p": float((s >= s[0] - 1e-12).mean())} for p, s in S.items()}}


def block_boot(d, B=10000, b=3, seed=0):
    g = np.random.default_rng(seed); n = len(d); k = int(np.ceil(n / b))
    i = (g.integers(0, n, (B, k))[:, :, None] + np.arange(b)).reshape(B, -1)[:, :n] % n
    q = np.quantile(d[i].mean(1), [0.025, 0.975])
    return [float(d.mean()), float(q[0]), float(q[1])]


def analyse(res):
    out = {}
    for sc in ("all", "cohort"):
        o = {"A": rho_test(res, lambda eta, lam, L: (np.where(lam < 1, L * eta / np.maximum(1 - lam, 1e-9), 0.0), lam < 1), sc),
             "B": rho_test(res, lambda eta, lam, L: (lam, np.ones_like(lam, bool)), sc),
             "map_error_alone": rho_test(res, lambda eta, lam, L: (L * eta, lam < 1), sc),
             "amplification": rho_test(res, lambda eta, lam, L: (lam, np.ones_like(lam, bool)), sc, lambda e, eta, L: e / np.maximum(L * eta, 1e-15))}
        o["validity"], o["models"], o["terciles"] = {}, {}, {}
        for p, r in res.items():
            for m in MODELS:
                b = np.array([x["models"][m][sc]["bound"] for x in r["rows"]]); e = np.array([x["models"][m][sc]["error"] for x in r["rows"]])
                f = np.isfinite(b); o["validity"][f"{p}/{m}"] = {"subcritical": int(f.sum()), "within": int((e[f] <= b[f] + 1e-9).sum()),
                                                                 "median_error_over_bound": float(np.median(e[f] / b[f])) if f.any() else None}
            base = arrays(r, "learned", sc)
            for m in MODELS:
                e, eta, lam, L, M = arrays(r, m, sc); rel = eta.mean(1) / M; err = e.mean(1)
                o["models"][f"{p}/{m}"] = {"rel_eta": float(rel.mean()), "error": float(err.mean()),
                                           "learned_minus_rel_eta": block_boot(base[1].mean(1) / M - rel), "learned_minus_error": block_boot(base[0].mean(1) - err)}
            M = base[4]; c = {m: np.array([x["models"][m][sc]["crps"] for x in r["rows"]]) / M for m in MODELS}
            for m in MODELS:
                o["models"][f"{p}/{m}"].update(crps=float(c[m].mean()), learned_minus_crps=block_boot(c["learned"] - c[m]), learned_better=int((c["learned"] < c[m]).sum()), windows=len(M))
            e, _, lam, _, _ = base; s = lam.mean(1); c = np.quantile(s, [1 / 3, 2 / 3]); t = np.digitize(s, c)
            o["terciles"][p] = [{"lambda_median": float(np.median(s[t == j])), "error_mean": float(e.mean(1)[t == j].mean()), "n": int((t == j).sum())} for j in range(3)]
        ps = sorted([("A", o["A"]["p"]), ("B", o["B"]["p"])], key=lambda x: x[1])
        o["holm"] = {ps[0][0]: ps[0][1] <= 0.025, ps[1][0]: ps[0][1] <= 0.025 and ps[1][1] <= 0.05}
        out[sc] = o
    return out


def render(res, an, h):
    L = ["# M1 on a learned model's map error: month-ahead forecasts", "", f"Generated by `experiments/run_real_m1_forecast.py` under `m1_forecast_protocol.json` (sha256 {h[:16]}). "
         "Each monthly book from 2022 on is forecast one month ahead under realized prices and compared, as a liquidation map, with the real book. "
         f"Shocks {SHOCKS}, {N_ROLL} rollouts. Real chain data; not a paper result until an author has checked it.", ""]
    for p, r in res.items():
        L.append(f"- {p}: {len(r['rows'])} windows, dropped {r['dropped'] or 'none'}")
    for sc, o in an.items():
        L += ["", "## " + ("Every open position (primary)" if sc == "all" else "Positions present at both dates (secondary)"), "",
              "| Correlation of the learned model's cascade error with | mean rho | p | Aave v2 | Compound v2 |", "| --- | --- | --- | --- | --- |"]
        for k, n in (("A", "A: L eta / (1 - lambda)"), ("B", "B: lambda"), ("map_error_alone", "L eta (secondary, for comparison)"), ("amplification", "error / (L eta) against lambda (secondary)")):
            q = o[k]; L.append(f"| {n} | {q['rho']:.2f} | {q['p']:.4f} | " + " | ".join(f"{v['rho']:.2f} (p {v['p']:.3f})" for v in q["by_protocol"].values()) + " |")
        L += ["", f"Holm at 0.05: A {'rejects' if o['holm']['A'] else 'does not reject'}, B {'rejects' if o['holm']['B'] else 'does not reject'}.", "",
              "| Protocol, model | map error over true mass | learned minus it | cascade error (log drop) | learned minus it | subcritical cases within bound | median error over bound |", "| --- | --- | --- | --- | --- | --- | --- |"]
        ci = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
        for k, v in o["models"].items():
            p, m = k.split("/"); w = o["validity"][k]
            L.append(f"| {p}, {LABEL[m]} | {v['rel_eta']:.3f} | {ci(v['learned_minus_rel_eta']) if m != 'learned' else ''} | {v['error']:.4f} | {ci(v['learned_minus_error']) if m != 'learned' else ''} | "
                     f"{w['within']} of {w['subcritical']} | {w['median_error_over_bound'] if w['median_error_over_bound'] is None else round(w['median_error_over_bound'], 4)} |")
        L += ["", "CRPS of the forced-selling curve over true mass (secondary, added with protocol v6 before its rerun):", "", "| Protocol, model | CRPS | learned minus it | windows in which learned is lower |", "| --- | --- | --- | --- |"]
        for k, v in o["models"].items():
            p, m = k.split("/")
            L.append(f"| {p}, {LABEL[m]} | {v['crps']:.3f} | " + (f"{ci(v['learned_minus_crps'])} | {v['learned_better']} of {v['windows']} |" if m != "learned" else "| |"))
        L += ["", "Mean cascade error of the learned model by tercile of lambda (window means over shocks):", "", "| Protocol | low lambda | middle | high |", "| --- | --- | --- | --- |"]
        for p, t in o["terciles"].items():
            L.append(f"| {p} | " + " | ".join(f"{x['error_mean']:.4f} (lambda {x['lambda_median']:.2f}, n {x['n']})" for x in t) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots"); ap.add_argument("--prices", default=os.path.join(HERE, "results", "d1_prices")); ap.add_argument("--actions")
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real")); ap.add_argument("--protocol", choices=RC.REAL["protocols"]); ap.add_argument("--shard", help="i/n: every n-th window from i, saved apart; --merge joins them")
    ap.add_argument("--merge", action="store_true"); ap.add_argument("--dev", action="store_true"); ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", 7)))
    h = hashlib.sha256(open(PROTO, "rb").read().replace(b"\r\n", b"\n")).hexdigest(); path = os.path.join(OUT, "m1_forecast.json")
    if a.shard and not a.dev:
        i, n = a.shard.split("/"); os.makedirs(OUT, exist_ok=True)
        json.dump({"protocol_sha256": h, "n": int(n), "part": run_protocol(a.protocol, a)}, open(os.path.join(OUT, f"part_{a.protocol}_{i}of{n}.json"), "w"), default=E3._json)
        return 0
    if a.merge:
        res = {}
        for p in RC.REAL["protocols"]:
            parts = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith(f"part_{p}_")]
            assert parts and all(q["protocol_sha256"] == h for q in parts) and abs(sum(1 / q["n"] for q in parts) - 1) < 1e-9
            ds = [r["t0"] for q in parts for r in q["part"]["rows"]] + [d for q in parts for d in q["part"]["dropped"]]
            assert len(ds) == len(set(ds)), "a window appears twice"
            res[p] = {"rows": sorted((r for q in parts for r in q["part"]["rows"]), key=lambda r: r["t0"]), "dropped": sorted(d for q in parts for d in q["part"]["dropped"])}
    elif a.render:
        d = json.load(open(path)); assert d["protocol_sha256"] == h; res = d["results"]
    else:
        res = {p: run_protocol(p, a) for p in ([a.protocol] if a.protocol else RC.REAL["protocols"])}
        if a.dev:
            return 0
    an = analyse(res); os.makedirs(OUT, exist_ok=True)
    json.dump({"protocol_sha256": h, "analysis": an, "results": res}, open(path, "w"), default=E3._json)
    text = render(res, an, h); open(os.path.join(OUT, "m1_forecast.md"), "w", encoding="utf-8").write(text); print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
