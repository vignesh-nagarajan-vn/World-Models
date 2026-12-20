"""W2 on real data, second layer: the profit-gated liquidator's costs, fitted on
eligible position-days of Aave v2 and Compound v2.

    python experiments/run_w2_liquidator_real.py --actions ACT_DIR [--protocol aave_v2|compound_v2|both]
                                                 [--out results/w2_real] [--no-sensitivities] [--gas-price-csv CSV]

Reads the `.npz` files of `run_action_panel.py`. Protocol, fixed before any fit:

  rows        positions that are liquidatable (health factor under 1) and solvent at
              the end of day t, from 2021-08-05 (London: the base fee gives a gas
              price) to 2024-12-31, outside the crisis windows of
              `run_w2_borrower_real.py`. The label is whether the position is
              liquidated on day t + 1
  profit      net = proceeds of selling the seized collateral on its deepest DEX pool
              minus the debt that sale repays, in US dollars at the day's pool price:
              the simulator's objective (`agents/liquidator.profit_inputs_for`). The sale
              is the optimal size c* of M3 P4 on a constant-product pool with that day's
              reserves from `results/dex_panel/dex_daily.csv.gz`, capped by the close
              factor x debt x (1 + bonus) of the borrower's largest collateral asset
              (`coll_asset`, `coll_amount` in the panel) and by that asset's balance;
              the bonus is earned on the debt the sale repays. Added 2026-12-06. The
              earlier fit had no slippage term (net = close factor x debt x bonus, an
              upper bound), and is kept as `--no-slippage` for comparison
  gas         gas_unit = the day's median base fee x ETH/USD, US dollars per gas
              unit (`results/d1_gas/gas_daily.csv`); the model's gas units g are fitted
  model       `agents/liquidator.LiquidatorPolicy`: P = sigmoid(alpha (net - g gas_unit
              - margin)), no exogenous inputs, fitted by logistic likelihood as the
              equivalent convex regression on (net, gas_unit, 1), then mapped back
  split       train: days before 2022-01-01 (CONFIG["real"]["train_end"], the frozen split of
              E1 to E3); test: 2022-01-01 on. The 2026-11-29 fit split at 2023-01-01, kept
              as a comparison row
  baseline    the training base rate
  sensitivity added after the primary run: rows with a health factor under 0.98 only. On
              Compound v2 the primary run found a few addresses at a health factor of
              0.99 to 1.0 for months, with large debt and no liquidation, which points
              at a float health factor about 1% off the contract's near the threshold

Two more sensitivities, added 2026-12-20 behind `--sensitivities` (on by default;
`--no-sensitivities` reproduces the earlier output exactly). Neither changes the
primary rows or the row the rollouts use (`real_common.liquidator_fit` takes only
base-fee rows with fitted gas units):

  paid gas    gas_source "paid": gas_unit = the day's median gas price paid x ETH/USD,
              from `results/d1_gas/gas_price_daily.csv` (the D1 transactions table,
              `gas_price_gwei_median`, every day from 2019-05-07; after London it is the
              base fee plus the priority fee). Eligibility then starts on the protocol's
              first day with a price instead of London, so Aave v2 trains on about
              thirteen months instead of five and Compound v2 on about two and a half
              years. Rows: both protocols, health factor under 1, slippage, frozen split
  fixed g     gas units fixed at the Aave v2 primary base-fee value: the fit is the
              logistic regression of y on the single feature net - g gas_unit plus an
              intercept, so only alpha and the margin are fitted and the profit gate
              only asks alpha > 0. Rows: Compound v2 under the base fee and under the
              paid gas price. It asks whether Compound's costs become identifiable once
              the liquidator's gas use is taken as given

What this measures is selection: a liquidatable position still open at a
day's close is one liquidators passed over, so the fit says which positions are
left, not how fast a profitable one is taken. Block-level eligibility is the
next step. Outputs: `results/w2_real/w2_liquidator_real.{json,md}` (`--out` for a
scratch copy). Real chain data; not a paper result until an author has checked it.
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

from protocol_config import CONFIG  # noqa: E402
from run_w2_borrower_real import GAS_CSV, OUT, crisis_mask  # noqa: E402
from wmcredit.agents.liquidator import LiquidatorPolicy, optimal_sale  # noqa: E402
from wmcredit.sim.amm import ConstantProductPool  # noqa: E402

LONDON = "2021-08-05"
TEST_START = CONFIG["real"]["train_end"]      # 2022-01-01, the frozen split of E1 to E3 (the 2026-11-29 fit used 2023-01-01)
CLOSE_FACTOR = {"aave_v2": 0.5, "compound_v2": 0.5}
DEX_CSV = os.path.join(HERE, "results", "dex_panel", "dex_daily.csv.gz")
GAS_PRICE_CSV = os.path.join(HERE, "results", "d1_gas", "gas_price_daily.csv")   # D1 transactions table: the median gas price paid per day
GAS_SOURCES = ("base_fee", "paid")
FEE = 0.003
STABLES = {"USDC", "USDT", "DAI"}
PRETTY = {"aave_v2": "Aave v2", "compound_v2": "Compound v2"}


def pool_depth_by_asset_day(dex_csv: str = DEX_CSV) -> dict:
    """(asset symbol, date) -> (reserve of the asset, reserve of the quote in USD, quote symbol) of the deepest
    pool of that asset against a stablecoin or WETH on that day. WETH-quoted reserves are converted to USD
    with the day's WETH/stable price from the WETH pools. Compound cTokens map to their underlying."""
    d = pd.read_csv(dex_csv)
    d["symbol0"] = d.symbol0.replace({"ONE_INCH": "1INCH"}); d["symbol1"] = d.symbol1.replace({"ONE_INCH": "1INCH"})
    # ETH price per day from the deepest WETH/stable pool
    m = ((d.symbol0 == "WETH") & d.symbol1.isin(STABLES)) | ((d.symbol1 == "WETH") & d.symbol0.isin(STABLES))
    e = d[m].copy()
    e["weth"] = np.where(e.symbol0 == "WETH", e.reserve0, e.reserve1)
    e["usd"] = np.where(e.symbol0 == "WETH", e.reserve1, e.reserve0)
    eth_px = e.sort_values("weth").groupby("date").last()
    eth_usd = (eth_px.usd / eth_px.weth).to_dict()
    out = {}
    for r in d.itertuples(index=False):
        for asset, quote, ra, rq in ((r.symbol0, r.symbol1, r.reserve0, r.reserve1), (r.symbol1, r.symbol0, r.reserve1, r.reserve0)):
            if quote in STABLES:
                usd = rq
            elif quote == "WETH":
                px = eth_usd.get(r.date)
                if px is None:
                    continue
                usd = rq * px
            else:
                continue
            if not (np.isfinite(ra) and np.isfinite(usd)) or ra <= 0 or usd <= 0:
                continue
            key = (asset, r.date)
            if key not in out or usd > out[key][1]:
                out[key] = (float(ra), float(usd), quote)
    return out


def slippage_proceeds_usd(amount: float, X: float, Y: float, f: float = FEE) -> float:
    """USD received for selling `amount` of collateral into a constant-product pool with reserves (X collateral, Y USD)."""
    vin = amount * (1.0 - f)
    return Y * vin / (X + vin)


def _underlying(symbol: str, protocol: str) -> str:
    s = symbol
    if protocol == "compound_v2" and s.startswith("c"):
        s = s[1:]
        s = {"WBTC2": "WBTC", "ETH": "WETH"}.get(s, s)
    return {"ONE_INCH": "1INCH"}.get(s, s)


def gas_gwei_by_day(gas_source: str = "base_fee", gas_csv: str = GAS_CSV, gas_price_csv: str = GAS_PRICE_CSV) -> pd.Series:
    """date -> gwei per gas unit: the median base fee of the day (`base_fee`, from London on) or the median gas
    price transactions paid (`paid`, every day of the extract)."""
    if gas_source == "base_fee":
        return pd.read_csv(gas_csv).set_index("date")["base_fee_gwei_median"]
    if gas_source == "paid":
        return pd.read_csv(gas_price_csv).set_index("date")["gas_price_gwei_median"]
    raise ValueError(f"gas_source must be one of {GAS_SOURCES}, got {gas_source!r}")


def load_rows(protocol: str, path: str, hf_max: float = 1.0, slippage: bool = True, dex_csv: str = DEX_CSV, test_start: str = TEST_START,
              gas_source: str = "base_fee", gas_price_csv: str = GAS_PRICE_CSV):
    """Eligible position-days of a protocol (module docstring). With gas_source "paid" the gas unit is the day's
    median gas price paid and rows start on the protocol's first day with a price, not at London."""
    a = np.load(path, allow_pickle=False)
    days = a["days"]
    eth = a["eth_usd"]
    gas = gas_gwei_by_day(gas_source, gas_price_csv=gas_price_csv)
    gas_unit_day = np.array([gas.get(d, np.nan) for d in days]) * 1e-9 * eth
    crisis = crisis_mask(days)
    z, day = a["z"], a["day"]
    elig = (z[:, 0] < np.log(hf_max)) & ~crisis[day] & np.isfinite(gas_unit_day[day]) & np.isfinite(eth[day])
    if gas_source == "base_fee":
        elig &= days[day] >= LONDON                                   # the base fee exists from London on
    i = np.where(elig)[0]
    d = day[i]
    debt_usd = a["debt_eth"][i].astype(float) * eth[d]
    bonus = z[i, 6].astype(float)
    gross = CLOSE_FACTOR[protocol] * debt_usd * bonus              # the bonus value with no slippage (the earlier net)
    out = {"gross": gross, "gas_unit": gas_unit_day[d], "y": a["liquidated"][i].astype(float), "test": days[d] >= test_start,
           "debt_usd": debt_usd, "hf": np.exp(z[i, 0]), "gas_source": gas_source,
           "first_day": str(days[d.min()]) if len(d) else None, "last_day": str(days[d.max()]) if len(d) else None}
    if not slippage or "coll_asset" not in a.files:
        out["net"] = gross
        out["slippage_usd"] = np.zeros_like(gross)
        out["pool_found"] = np.zeros(len(i), bool)
        return out
    depth = pool_depth_by_asset_day(dex_csv)
    assets = [str(s) for s in a["assets"]]
    coll_asset = a["coll_asset"][i]; coll_amount = a["coll_amount"][i].astype(float)
    slip = np.zeros(len(i)); found = np.zeros(len(i), bool)
    for n, (j, amt, dd) in enumerate(zip(coll_asset, coll_amount, d)):
        sym = _underlying(assets[j], protocol) if 0 <= j < len(assets) else None
        pool = depth.get((sym, str(days[dd]))) if sym else None
        if pool is None or amt <= 0:
            continue
        X, Y, _ = pool
        px = Y / X                                                      # pool price, USD per unit (oracle proxy)
        repay = CLOSE_FACTOR[protocol] * debt_usd[n]
        c_max = min(repay * (1.0 + bonus[n]) / px, amt)               # the close factor and the asset balance
        c = optimal_sale(ConstantProductPool(X, Y, FEE), px, bonus[n], c_max)   # P4: the size the simulator's liquidator sells
        found[n] = True
        if c <= 0:
            gross[n] = 0.0; slip[n] = 0.0
            continue
        gross[n] = c * px * bonus[n] / (1.0 + bonus[n])               # bonus on the debt actually repaid for that sale
        proceeds = slippage_proceeds_usd(c, X, Y)
        slip[n] = c * px - proceeds                                   # USD lost to the pool's curve and fee
        # net = proceeds - c px / (1 + bonus): the same objective agents/liquidator.profit_inputs_for applies in rollouts
    out["gross"] = gross
    out["net"] = gross - slip
    out["slippage_usd"] = slip
    out["pool_found"] = found
    return out


def _logistic(Xs, y, k):
    """Logistic regression of y on standardised columns Xs [n, k] plus an intercept, by L-BFGS (convex, one global optimum)."""
    from scipy.optimize import minimize

    def f(w):
        s = Xs @ w[:k] + w[k]
        ll = y * s - np.logaddexp(0, s)
        p = 1 / (1 + np.exp(-s))
        g = np.concatenate([Xs.T @ (p - y), [np.sum(p - y)]]) / len(y)
        return -ll.mean(), g

    return minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B").x


def fit(net, gas_unit, y, fixed_gas_units: float | None = None):
    """The logit alpha (net - g gas_unit - margin) is linear in (net, gas_unit, 1): a = alpha, b = -alpha g,
    c = -alpha margin. Fit that convex logistic regression on standardised columns with L-BFGS (one global
    optimum), then map back. Returns (LiquidatorPolicy, raw coefficients). If a <= 0 or b >= 0 the fit
    contradicts the profit gate and the mapped costs are not meaningful; `coef` says so.

    With `fixed_gas_units` = g the gas units are not fitted: the regression is of y on the single feature
    net - g gas_unit plus an intercept, so a = alpha and c = -alpha margin, b = -a g is implied, and the profit
    gate only asks a > 0. `coef` then carries "fixed_gas_units"."""
    if fixed_gas_units is not None:
        g0 = float(fixed_gas_units)
        x = net - g0 * gas_unit
        mu, sd = x.mean(), x.std() + 1e-12
        w = _logistic(((x - mu) / sd)[:, None], y, 1)
        a = w[0] / sd
        c = w[1] - w[0] * mu / sd
        pol = LiquidatorPolicy(x_dim=1).double()
        ok = a > 0
        with torch.no_grad():
            alpha = a if a > 0 else 1e-12
            pol.log_alpha.fill_(math.log(alpha))
            pol.log_gas_units.fill_(math.log(g0))
            pol.margin.fill_(-c / alpha)
        return pol, {"a_per_usd": float(a), "b_per_usd_gas": float(-a * g0), "c": float(c), "fixed_gas_units": g0,
                     "consistent_with_profit_gate": bool(ok), "exact_logit": (float(a), float(-a * g0), float(c))}
    X = np.stack([net, gas_unit], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    w = _logistic((X - mu) / sd, y, 2)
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


def is_primary(r: dict, protocol: str | None = None, gas_source: str = "base_fee") -> bool:
    """The primary row of a protocol: health factor under 1, slippage, the frozen split, gas units fitted (not
    fixed), under the given gas source. The base-fee one is the row `real_common.liquidator_fit` hands the rollouts."""
    return ((protocol is None or r["protocol"] == protocol) and r["hf_max"] == 1.0 and bool(r.get("slippage"))
            and r.get("test_start", TEST_START) == TEST_START and r.get("gas_source", "base_fee") == gas_source
            and not r.get("fixed_gas_units_from"))


def run(protocol: str, path: str, hf_max: float = 1.0, slippage: bool = True, test_start: str = TEST_START,
        gas_source: str = "base_fee", fixed_gas_units_from: str | None = None, results: list | None = None,
        gas_price_csv: str = GAS_PRICE_CSV) -> dict:
    """One fitted row. `fixed_gas_units_from` names a protocol whose primary base-fee fit, already in `results`,
    supplies the gas units g (so compute that row first); the fit then has only alpha and the margin free.
    Rows under the default gas source with fitted gas units keep the earlier keys exactly; the sensitivity rows
    add "gas_source" (and "fixed_gas_units_from", "fixed_gas_units" when the gas units are fixed)."""
    r = load_rows(protocol, path, hf_max, slippage, test_start=test_start, gas_source=gas_source, gas_price_csv=gas_price_csv)
    tr, te = ~r["test"], r["test"]
    res = {"protocol": protocol, "hf_max": hf_max, "slippage": bool(slippage), "test_start": test_start, "rows": {"train": int(tr.sum()), "test": int(te.sum())},
           "liquidated_share": {"train": float(r["y"][tr].mean()) if tr.any() else None, "test": float(r["y"][te].mean()) if te.any() else None},
           "slippage_summary": {"rows_with_pool": int(r["pool_found"].sum()), "share_with_pool": float(r["pool_found"].mean()) if len(r["y"]) else None,
                                "median_slippage_usd": float(np.median(r["slippage_usd"][r["pool_found"]])) if r["pool_found"].any() else None,
                                "median_slippage_share_of_gross": float(np.median((r["slippage_usd"] / np.maximum(r["gross"], 1e-9))[r["pool_found"]])) if r["pool_found"].any() else None}}
    g = None
    if gas_source != "base_fee" or fixed_gas_units_from:
        res["gas_source"] = gas_source
        res["row_days"] = {"first": r["first_day"], "last": r["last_day"]}
    if fixed_gas_units_from:
        res["fixed_gas_units_from"] = fixed_gas_units_from
        src = next((x for x in (results or []) if is_primary(x, fixed_gas_units_from) and "fitted" in x), None)
        if src is None or not src["coef"].get("consistent_with_profit_gate", False):
            res["note"] = f"no primary base-fee fit of {fixed_gas_units_from} consistent with the profit gate in this run to fix the gas units"
            return res
        g = float(src["fitted"]["gas_units"])
        res["fixed_gas_units"] = g
    if tr.sum() < 50 or r["y"][tr].sum() < 5:
        res["note"] = "too few eligible rows or liquidations to fit"
        return res
    pol, coef = fit(r["net"][tr], r["gas_unit"][tr], r["y"][tr], fixed_gas_units=g)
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
         "Net profit is DEX proceeds of the seized collateral minus the debt repaid (slippage from that day's deepest pool); "
         "the no-slippage definition is kept for comparison.", ""]
    if any("gas_source" in r for r in results):
        L[-2] += (" The gas unit is the day's median base fee, except in the paid-gas rows, which price gas at the median gas price "
                  "transactions paid that day (D1 transactions table); that series exists before London, so those rows start on the "
                  "protocol's first day with a price. The fixed-gas rows take the gas units from the Aave v2 primary fit and fit only "
                  "alpha and the margin.")
    for r in results:
        new = "gas_source" in r                                      # a 2026-12-20 sensitivity row (paid gas or fixed gas units)
        tag = ("health factor under 1" if new else "primary, health factor under 1") if r["hf_max"] == 1.0 else f"sensitivity, health factor under {r['hf_max']} (chosen after the primary run)"
        tag += ", with DEX slippage" if r.get("slippage") else ", no slippage term (earlier definition)"
        if r.get("test_start", TEST_START) != TEST_START:
            tag += f", split {r['test_start']} (sensitivity: the 2026-11-29 split, five more training months)"
        if r.get("gas_source", "base_fee") == "paid":
            first = (r.get("row_days") or {}).get("first")
            tag += ", paid gas price from the transactions table" + (f", rows from {first}" if first else "")
        if r.get("fixed_gas_units_from"):
            tag += f", gas units fixed at the {PRETTY.get(r['fixed_gas_units_from'], r['fixed_gas_units_from'])} value"
        if new:
            tag += " (sensitivity added 2026-12-20)"
        L += [f"## {r['protocol']}, {tag}", "", f"Rows: {r['rows']}. Share liquidated next day: {r['liquidated_share']}.", ""]
        if r.get("slippage"):
            ss = r["slippage_summary"]
            L += [f"Slippage: a pool was found for {ss['share_with_pool']:.1%} of rows; median slippage {ss['median_slippage_usd']} USD, "
                  f"median share of the gross bonus {ss['median_slippage_share_of_gross']}.", ""]
        if "fitted" not in r:
            L += [r.get("note", ""), ""]
            continue
        f, n = r["fitted"], r["nll"]
        ok = r["coef"]["consistent_with_profit_gate"]
        fixed = "fixed_gas_units" in r["coef"]
        gate = (" The fit's sign contradicts the profit gate (profit net of the fixed gas cost must raise the chance of a liquidation), so the margin is not meaningful."
                if fixed else " The fit's signs contradict the profit gate (profit must raise, gas must lower, the chance of a liquidation), so these costs are not meaningful.")
        L += [f"Fitted: alpha {f['alpha']:.4g} per USD, gas units {f['gas_units']:,.0f}{' (fixed)' if fixed else ''}, margin {f['margin']:,.1f} USD."
              + ("" if ok else gate), "",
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
    ap.add_argument("--no-slippage", action="store_true", help="the earlier profit definition, close factor x debt x bonus")
    ap.add_argument("--out", default=OUT, help="output folder (default results/w2_real; point elsewhere for a scratch run)")
    ap.add_argument("--sensitivities", action=argparse.BooleanOptionalAction, default=True,
                    help="the 2026-12-20 rows: paid gas price for both protocols, and Compound v2 with the Aave v2 gas units (--no-sensitivities "
                         "reproduces the earlier output exactly)")
    ap.add_argument("--gas-price-csv", default=GAS_PRICE_CSV, help="the D1 gas_price_daily.csv the paid-gas rows read")
    a = ap.parse_args(argv)
    protos = ("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)
    npz = lambda p: os.path.join(a.actions, f"{p}_actions.npz")
    results = [run(p, npz(p), h, not a.no_slippage) for p in protos for h in (1.0, 0.98)]
    if not a.no_slippage:   # keep the no-slippage fit beside the new one, for the comparison
        results += [run(p, npz(p), 1.0, False) for p in protos]
        # sensitivity: the 2026-11-29 split (train through 2022), which the frozen protocol replaced with train_end
        results += [run(p, npz(p), 1.0, True, test_start="2023-01-01") for p in protos]
        if a.sensitivities:
            # 2026-12-20: the paid gas price (rows from the protocol's first day with a price), both protocols
            for p in protos:
                results.append(run(p, npz(p), 1.0, True, gas_source="paid", gas_price_csv=a.gas_price_csv))
            # 2026-12-20: Compound v2 with the gas units of the Aave v2 primary base-fee fit (already in `results`), under both gas sources
            if "compound_v2" in protos:
                for gs in GAS_SOURCES:
                    results.append(run("compound_v2", npz("compound_v2"), 1.0, True, gas_source=gs, fixed_gas_units_from="aave_v2",
                                       results=results, gas_price_csv=a.gas_price_csv))
    os.makedirs(a.out, exist_ok=True)
    json.dump(results, open(os.path.join(a.out, "w2_liquidator_real.json"), "w"), indent=1)
    open(os.path.join(a.out, "w2_liquidator_real.md"), "w", encoding="utf-8").write(render(results))
    print(render(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
