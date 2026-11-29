"""W2 on real data, second layer: the profit-gated liquidator's costs, fitted on
eligible position-days of Aave v2 and Compound v2.

    python experiments/run_w2_liquidator_real.py --actions ACT_DIR [--protocol aave_v2|compound_v2|both]

Reads the `.npz` files of `run_action_panel.py`. Protocol, fixed before any fit:

  rows        positions that are liquidatable (health factor under 1) and solvent at
              the end of day t, from 2021-08-05 (London: the base fee gives a gas
              price) to 2024-12-31, outside the crisis windows of
              `run_w2_borrower_real.py`. The label is whether the position is
              liquidated on day t + 1
  profit      net = close factor x debt x bonus, in US dollars at the day's oracle
              price. No DEX slippage term: the pool depth that sets it (M3, P4)
              waits on exchange prices, so net is an upper bound on the bonus
              captured and the fitted margin absorbs the slippage
  gas         gas_unit = the day's median base fee x ETH/USD, US dollars per gas
              unit; the model's gas units g are fitted
  model       `agents/liquidator.LiquidatorPolicy`: P = sigmoid(alpha (net - g gas_unit
              - margin)), no exogenous inputs, fitted by logistic likelihood as the
              equivalent convex regression on (net, gas_unit, 1), then mapped back
  split       train: days before 2023-01-01; test: 2023-01-01 on
  baseline    the training base rate
  sensitivity added after the primary run: rows with a health factor under 0.98 only. On
              Compound v2 the primary run found a few addresses at a health factor of
              0.99 to 1.0 for months, with large debt and no liquidation, which points
              at a float health factor about 1% off the contract's near the threshold

What this measures is selection: a liquidatable position still open at a
day's close is one liquidators passed over, so the fit says which positions are
left, not how fast a profitable one is taken. Block-level eligibility is the
next step. Outputs: `results/w2_real/w2_liquidator_real.{json,md}`. Real data,
not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w2_borrower_real import GAS_CSV, OUT, crisis_mask  # noqa: E402
from wmcredit.agents.liquidator import LiquidatorPolicy  # noqa: E402

LONDON = "2021-08-05"
TEST_START = "2023-01-01"
CLOSE_FACTOR = {"aave_v2": 0.5, "compound_v2": 0.5}


def load_rows(protocol: str, path: str, hf_max: float = 1.0):
    a = np.load(path, allow_pickle=False)
    days = a["days"]
    eth = a["eth_usd"]
    gas = pd.read_csv(GAS_CSV).set_index("date")["base_fee_gwei_median"]
    gas_unit_day = np.array([gas.get(d, np.nan) for d in days]) * 1e-9 * eth
    crisis = crisis_mask(days)
    z, day = a["z"], a["day"]
    elig = (z[:, 0] < np.log(hf_max)) & (days[day] >= LONDON) & ~crisis[day] & np.isfinite(gas_unit_day[day]) & np.isfinite(eth[day])
    i = np.where(elig)[0]
    d = day[i]
    net = CLOSE_FACTOR[protocol] * a["debt_eth"][i].astype(float) * z[i, 6].astype(float) * eth[d]
    return {"net": net, "gas_unit": gas_unit_day[d], "y": a["liquidated"][i].astype(float), "test": days[d] >= TEST_START,
            "debt_usd": a["debt_eth"][i] * eth[d], "hf": np.exp(z[i, 0])}


def fit(net, gas_unit, y):
    """The logit alpha (net - g gas_unit - margin) is linear in (net, gas_unit, 1): a = alpha, b = -alpha g,
    c = -alpha margin. Fit that convex logistic regression on standardised columns with L-BFGS (one global
    optimum), then map back. Returns (LiquidatorPolicy, raw coefficients). If a <= 0 or b >= 0 the fit
    contradicts the profit gate and the mapped costs are not meaningful; `coef` says so."""
    from scipy.optimize import minimize
    X = np.stack([net, gas_unit], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mu) / sd

    def f(w):
        s = Xs @ w[:2] + w[2]
        ll = y * s - np.logaddexp(0, s)
        p = 1 / (1 + np.exp(-s))
        g = np.concatenate([Xs.T @ (p - y), [np.sum(p - y)]]) / len(y)
        return -ll.mean(), g

    w = minimize(f, np.zeros(3), jac=True, method="L-BFGS-B").x
    a, b = w[0] / sd[0], w[1] / sd[1]
    c = w[2] - (w[0] * mu[0] / sd[0] + w[1] * mu[1] / sd[1])
    pol = LiquidatorPolicy(x_dim=1).double()
    ok = a > 0 and b < 0
    with torch.no_grad():
        alpha = a if a > 0 else 1e-12
        pol.log_alpha.fill_(math.log(alpha))
        pol.log_gas_units.fill_(math.log(-b / alpha) if b < 0 else -30.0)
        pol.margin.fill_(-c / alpha)
    return pol, {"a_per_usd": float(a), "b_per_usd_gas": float(b), "c": float(c), "consistent_with_profit_gate": bool(ok),
                 "exact_logit": (float(a), float(b), float(c))}


def nll(pol, net, gas_unit, y) -> float:
    with torch.no_grad():
        t = lambda v: torch.tensor(v, dtype=torch.float64)
        return float(F.binary_cross_entropy_with_logits(pol.logit(t(net), t(gas_unit), t(np.zeros((len(y), 1)))), t(y)))


def base_nll(p, y) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(-(y * math.log(p) + (1 - y) * math.log(1 - p)).mean())


def run(protocol: str, path: str, hf_max: float = 1.0) -> dict:
    r = load_rows(protocol, path, hf_max)
    tr, te = ~r["test"], r["test"]
    res = {"protocol": protocol, "hf_max": hf_max, "rows": {"train": int(tr.sum()), "test": int(te.sum())},
           "liquidated_share": {"train": float(r["y"][tr].mean()) if tr.any() else None, "test": float(r["y"][te].mean()) if te.any() else None}}
    if tr.sum() < 50 or r["y"][tr].sum() < 5:
        res["note"] = "too few eligible rows or liquidations to fit"
        return res
    pol, coef = fit(r["net"][tr], r["gas_unit"][tr], r["y"][tr])
    best = (nll(pol, r["net"][tr], r["gas_unit"][tr], r["y"][tr]), pol)
    p0 = r["y"][tr].mean()
    res["fitted"] = {k: v for k, v in pol.fitted.items() if k != "wx"}
    res["coef"] = {k: v for k, v in coef.items() if k != "exact_logit"}
    res["nll"] = {"train": best[0], "test": nll(pol, r["net"][te], r["gas_unit"][te], r["y"][te]) if te.any() else None,
                  "base_rate_train": base_nll(p0, r["y"][tr]), "base_rate_test": base_nll(p0, r["y"][te]) if te.any() else None}
    # liquidated share by net profit bucket, observed and predicted, on the test rows
    edges = [0, 10, 100, 1_000, 10_000, np.inf]
    rows = []
    with torch.no_grad():
        t = lambda v: torch.tensor(v, dtype=torch.float64)
        pr = torch.sigmoid(pol.logit(t(r["net"]), t(r["gas_unit"]), t(np.zeros((len(r["y"]), 1))))).numpy()
    for lo, hi in zip(edges[:-1], edges[1:]):
        for name, m0 in (("train", tr), ("test", te)):
            m = m0 & (r["net"] >= lo) & (r["net"] < hi)
            if m.sum():
                rows.append({"split": name, "net_usd": f"[{lo:g}, {hi:g})", "rows": int(m.sum()), "observed": round(float(r["y"][m].mean()), 4),
                             "predicted": round(float(pr[m].mean()), 4), "gas_cost_usd_median": round(float(np.median(r["gas_unit"][m]) * res["fitted"]["gas_units"]), 2)})
    res["by_profit"] = rows
    return res


def render(results: list) -> str:
    L = ["# W2 liquidator costs on real data", "",
         "Generated by `experiments/run_w2_liquidator_real.py`. Real chain data, not yet checked by an author: not a paper result.", "",
         "Rows are liquidatable, solvent positions at a day's close after London; the label is a liquidation the next day. "
         "Net profit has no slippage term, so the margin absorbs it.", ""]
    for r in results:
        tag = "primary, health factor under 1" if r["hf_max"] == 1.0 else f"sensitivity, health factor under {r['hf_max']} (chosen after the primary run)"
        L += [f"## {r['protocol']}, {tag}", "", f"Rows: {r['rows']}. Share liquidated next day: {r['liquidated_share']}.", ""]
        if "fitted" not in r:
            L += [r.get("note", ""), ""]
            continue
        f, n = r["fitted"], r["nll"]
        ok = r["coef"]["consistent_with_profit_gate"]
        L += [f"Fitted: alpha {f['alpha']:.4g} per USD, gas units {f['gas_units']:,.0f}, margin {f['margin']:,.1f} USD."
              + ("" if ok else " The fit's signs contradict the profit gate (profit must raise, gas must lower, the chance of a liquidation), so these costs are not meaningful."), "",
              f"NLL per row: train {n['train']:.4f} (base rate {n['base_rate_train']:.4f}); test {n['test']:.4f} (base rate {n['base_rate_test']:.4f}).", "",
              "| Split | Net profit, USD | Rows | Observed | Predicted | Fitted gas cost, USD (median) |", "| --- | --- | --- | --- | --- | --- |"]
        for b in r["by_profit"]:
            L.append(f"| {b['split']} | {b['net_usd']} | {b['rows']} | {b['observed']} | {b['predicted']} | {b['gas_cost_usd_median']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--actions", required=True)
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    a = ap.parse_args(argv)
    protos = ("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)
    results = [run(p, os.path.join(a.actions, f"{p}_actions.npz"), h) for p in protos for h in (1.0, 0.98)]
    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "w2_liquidator_real.json"), "w"), indent=1)
    open(os.path.join(OUT, "w2_liquidator_real.md"), "w", encoding="utf-8").write(render(results))
    print(render(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
