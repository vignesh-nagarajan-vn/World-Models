"""W2 on real data, third and fourth layers: the arbitrageur linking the DEX and the
exchange, and the exchange price process with its exogenous gate, fitted on hourly
series of ETH.

    python experiments/run_w2_arb_price_real.py --prices PRICE_DIR [--dex results/dex_panel/dex_hourly_eth.csv.gz]
                                                [--out results/w2_real]

Inputs
  PRICE_DIR/hourly.parquet   Binance hourly closes in USD (exchange_prices.py); ETH is the asset "WETH"
  PRICE_DIR/depth_daily.csv.gz   Kyle's lambda per day (exchange depth)
  dex_hourly_eth.csv.gz      hourly WETH/stable pool price, net ETH flow and depth (build_dex_hourly.py)
  results/d1_gas/gas_daily.csv   daily base fee (gas) and congestion

Series per hour t (UTC), 2020-11-30 to 2024-12-31 where both venues trade:
  gap_t      log(p_dex,t / p_cex,t) at the hour's end
  ret_t      exchange log return over the hour
  flow_t     net ETH bought on the DEX pools in the hour over the reference depth X0 (the arbitrageur's
             DEX leg; the matching exchange leg is a sale of the same ETH when flow_t > 0). The price
             process reads flow_{t-1}: the simulator applies last step's arbitrage flow to this step's
             return (sim/simulator.py), and the contemporaneous pair (ret_t, flow_t) is dominated by
             reverse causality (the exchange moves first, the DEX lags, arbitrage flows toward it)
  x_t        exogenous inputs: log 7-day realised exchange vol, USDC/USDT peg deviation, log base fee
             (gwei; congestion before London), the hour's USDC-pool share of volume... (see X_NAMES)

Fits, protocol fixed before any was run (this file):
  arbitrageur   closed fraction c_t = -(gap_{t+1} - gap_t) / gap_t on hours with |gap_t| above the dead
                zone tau; the model is c = sigmoid(b0 + b1 log gas) with Gaussian noise, as in
                `agents/arbitrageur.py`; tau from `m3_predictions.fit_dead_zone` on (gap, flow)
  price process ret_t = mu + psi flow_{t-1} + exp(s0 + w . x_t) eps_t, Gaussian likelihood as in
                `agents/price_process.py`; three arms for the gate (none, dense, sparse). psi is pinned
                before the fit (psi_rule): the lagged regression's slope when it is negative (a sale at
                the exchange lowers its price) and more than two standard errors from zero, else the
                Kyle bound -lambda_K X0 from the training days, which bounds the permanent impact from
                above (exchange_depth.py); mu, s0 and w are fitted given it
  P2 check      regression of ret_{t+1} on the gap split by the dead zone (m3_predictions.p2_dead_zone_regression)
  split         train before 2022-01-01 (CONFIG["real"]["train_end"]) outside the crisis windows; test 2022 on;
                crisis hours reported apart; environments for the invariance penalty = calendar half-years
  depth         psi from the lagged regression is compared with Kyle's lambda times X0 (exchange_prices.py)

Outputs: results/w2_real/w2_arb_price_real.{json,md}. Real data; not a paper result until an author checks it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from typing import Optional
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from protocol_config import CONFIG  # noqa: E402
from run_w2_borrower_real import CRISES, CRISIS_HALF_WIDTH, GAS_CSV, OUT  # noqa: E402
from wmcredit.agents.arbitrageur import ArbitrageurPolicy  # noqa: E402
from wmcredit.agents.exogate import SparseGate  # noqa: E402
from wmcredit.agents.price_process import PriceProcess  # noqa: E402
from wmcredit.eval.estimators import estimate_psi  # noqa: E402
from wmcredit.eval.m3_predictions import fit_dead_zone  # noqa: E402

TEST_START = CONFIG["real"]["train_end"]      # 2022-01-01: the frozen split of E1 to E3; the rollouts use these fits
START = "2020-11-30"
X_NAMES = ["log_gas", "peg", "vol_7d", "congestion", "hour_of_week_sin", "dex_volume_share"]    # x[0] gas, x[1] peg, as the simulator reads them
X_NAMES_DAILY = ["log_gas", "peg", "vol_7d", "congestion", "eth_ret", "dex_volume_share"]         # = data/real_world.X_REAL
FEE = 0.003


def crisis_hours(index: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(len(index), bool)
    for c in CRISES.values():
        c0 = pd.Timestamp(c, tz="UTC")
        m |= np.asarray(abs((index - c0).days)) <= CRISIS_HALF_WIDTH
    return m


def build_series(price_dir: str, dex_csv: str, gas_price_csv: Optional[str] = None) -> pd.DataFrame:
    h = pd.read_parquet(os.path.join(price_dir, "hourly.parquet"))
    eth = h[h.asset == "WETH"].set_index("ts").sort_index()
    usdc = h[h.asset == "USDC"].set_index("ts")["close_usd"]           # USDC/USD, as data/real_world.daily_exogenous
    d = pd.read_csv(dex_csv)
    d["ts"] = pd.to_datetime(d["hour"], format="%Y-%m-%dT%H", utc=True)
    d = d.set_index("ts").sort_index()
    grid = pd.date_range(eth.index.min(), eth.index.max(), freq="h")        # every hour, so diffs and shifts never span a missing hour
    eth = eth.reindex(grid)
    df = pd.DataFrame(index=eth.index)
    df["p_cex"] = eth["close_usd"]
    df["p_cex_quote"] = eth["close_quote"]
    df["p_dex"] = d["last_price_usd"].reindex(df.index)
    df["net_eth_flow"] = d["net_eth_flow"].reindex(df.index).fillna(0.0)
    df["dex_usd_volume"] = d["usd_volume"].reindex(df.index).fillna(0.0)
    df["eth_depth"] = d["eth_depth"].reindex(df.index).ffill()
    df["cex_usd_volume"] = eth["quote_volume"]
    df["ret"] = np.log(df.p_cex).diff()
    df["flow_prev"] = df["net_eth_flow"].shift(1).fillna(0.0)            # last hour's DEX flow, the price process's regressor
    df["gap"] = np.log(df.p_dex / df.p_cex)
    df["gap_next"] = df["gap"].shift(-1)
    df["ret_next"] = df["ret"].shift(-1)
    # exogenous inputs, each known at the start of the hour (built from the hours before it)
    df["vol_7d"] = np.log(df["ret"].shift(1).rolling(24 * 7, min_periods=48).std(ddof=0).clip(lower=1e-5))
    df["peg"] = (usdc.reindex(df.index).ffill().shift(1) - 1.0).fillna(0.0)
    gas = pd.read_csv(GAS_CSV)
    gas["date"] = pd.to_datetime(gas["date"], utc=True)
    gd = gas.set_index("date")
    day = df.index.floor("D") - pd.Timedelta(days=1)                  # the previous day's gas statistics
    df["log_gas"] = np.log(gd["base_fee_gwei_median"].reindex(day).to_numpy().astype(float).clip(1e-3))
    df["congestion"] = gd["gas_used_over_limit_mean"].reindex(day).to_numpy().astype(float)
    if gas_price_csv and os.path.exists(gas_price_csv):            # the paid price fills the days with no base fee (real.gas_series)
        gp = pd.read_csv(gas_price_csv); gp["date"] = pd.to_datetime(gp["date"], utc=True)
        paid = np.log(gp.set_index("date")["gas_price_gwei_median"].reindex(day).to_numpy().astype(float).clip(1e-3))
        df["log_gas"] = df["log_gas"].fillna(pd.Series(paid, index=df.index))
    df["log_gas"] = df["log_gas"].fillna(np.nanmedian(df["log_gas"]))
    df["congestion"] = df["congestion"].fillna(np.nanmedian(df["congestion"]))
    how = df.index.dayofweek * 24 + df.index.hour
    df["hour_of_week_sin"] = np.sin(2 * np.pi * how / 168.0)
    tot = df["dex_usd_volume"] + df["cex_usd_volume"].fillna(0.0)
    df["dex_volume_share"] = (df["dex_usd_volume"] / tot.where(tot > 0)).fillna(0.0).shift(1).fillna(0.0)
    df["crisis"] = crisis_hours(df.index)
    df["env"] = (df.index.year * 2 + (df.index.month > 6)).to_numpy()
    df = df[df.index >= pd.Timestamp(START, tz="UTC")]
    return df


ARB_FLOW_MIN = 0.005   # net DEX flow against the gap, as a share of X0 (the 75th percentile of |flow| / X0 in training), that marks an arbitrage step
TAU_FALLBACK = 0.003   # the pool fee (30 bp): below it no round trip pays; used when the dead zone is not identified from the data
Z_CLIP = 5.0           # standardised inputs are clipped to +-5 training standard deviations at fit and rollout (data/real_world.Z_CLIP)


def fit_arbitrageur(df: pd.DataFrame, X0: float) -> dict:
    """Closed fraction of the gap per step, as a function of log gas, above a fitted dead zone.

    The DEX panel has a row only for steps with a swap, so "any swap" would label every step a trade and leave
    tau unbounded above (fit_dead_zone returns NaN). An arbitrage step is one whose net DEX flow runs against the
    gap (gap > 0, DEX above the exchange: ETH is sold on the DEX, net_eth_flow < 0) by at least ARB_FLOW_MIN of
    X0; the dead zone is fitted on that label and the source of tau is recorded."""
    ok = df[["gap", "gap_next", "log_gas", "net_eth_flow"]].dropna()
    g_all = ok["gap"].to_numpy()
    arb_flow = -np.sign(g_all) * ok["net_eth_flow"].to_numpy() / X0          # positive when the flow closes the gap
    traded = (arb_flow >= ARB_FLOW_MIN).astype(float)
    dz = fit_dead_zone(g_all, traded)
    # the fit identifies tau only if the threshold classifies at least twice as well as the trivial rule (call every step
    # the majority class) at a plausible gap; otherwise the pool fee
    share_tr = traded.mean() if len(traded) else 0.0
    trivial = min(share_tr, 1.0 - share_tr)
    mis = dz.get("misclassified_share", np.nan)
    tau_ok = (np.isfinite(dz["tau"]) and 0 < dz["tau"] <= 0.02
              and (dz.get("separated") or (np.isfinite(mis) and trivial > 0 and mis <= 0.5 * trivial)))
    dz["trivial_misclassified_share"] = float(trivial)
    tau = float(dz["tau"]) if tau_ok else TAU_FALLBACK
    dz["label"] = f"net flow against the gap >= {ARB_FLOW_MIN} X0"
    dz["tau_source"] = "fit_dead_zone" if tau_ok else f"fallback: the pool fee {TAU_FALLBACK} (dead zone not identified: fitted tau {dz['tau']}, misclassified share {dz.get('misclassified_share')})"
    dz["arbitrage_steps"] = int(traded.sum())
    active = ok["gap"].abs() > tau
    g, gn, lg = ok["gap"][active].to_numpy(), ok["gap_next"][active].to_numpy(), ok["log_gas"][active].to_numpy()
    closed = np.clip(-(gn - g) / g, -0.5, 1.5)
    pol = ArbitrageurPolicy(x_dim=1).double()
    with torch.no_grad():
        pol.log_threshold.fill_(math.log(tau))
    opt = torch.optim.LBFGS([pol.b0, pol.b1, pol.log_noise], max_iter=200, line_search_fn="strong_wolfe")
    c_t, lg_t = torch.tensor(closed), torch.tensor(lg)

    def closure():
        opt.zero_grad()
        pred = pol.fraction(lg_t, torch.zeros(len(lg_t), 1, dtype=torch.float64))
        ls = pol.log_noise
        nll = (0.5 * ((c_t - pred) / torch.exp(ls)) ** 2 + ls).mean()
        nll.backward()
        return nll
    opt.step(closure)
    with torch.no_grad():
        pred = pol.fraction(lg_t, torch.zeros(len(lg_t), 1, dtype=torch.float64)).numpy()
    by_gas = []
    for lo, hi in ((0, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 10)):
        m = (lg >= lo) & (lg < hi)
        if m.sum() > 50:
            by_gas.append({"log_gas": f"[{lo}, {hi})", "hours": int(m.sum()), "observed_closed_fraction": float(np.median(closed[m])),
                           "mean_closed_fraction": float(closed[m].mean()), "predicted": float(pred[m].mean())})
    return {"tau_dead_zone": tau, "dead_zone_fit": {k: (v if not isinstance(v, tuple) else list(v)) for k, v in dz.items()},
            "active_hours": int(active.sum()), "hours": int(len(ok)), "fitted": pol.fitted,
            "closed_fraction_mean": float(closed.mean()), "closed_fraction_median": float(np.median(closed)),
            "gap_abs_median_bp": float(1e4 * ok["gap"].abs().median()), "gap_abs_p99_bp": float(1e4 * ok["gap"].abs().quantile(0.99)),
            "by_gas": by_gas, "policy": pol}


def to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """The hourly series aggregated to UTC days for the daily price process of the rollouts: the day's last prices,
    summed flows and volumes, the daily return, and the inputs of data/real_world.X_REAL."""
    g = df.groupby(df.index.floor("D"))
    d = pd.DataFrame({"p_cex": g["p_cex"].last(), "p_dex": g["p_dex"].last(), "net_eth_flow": g["net_eth_flow"].sum(),
                      "dex_usd_volume": g["dex_usd_volume"].sum(), "cex_usd_volume": g["cex_usd_volume"].sum(), "eth_depth": g["eth_depth"].last(),
                      "log_gas": g["log_gas"].last(), "congestion": g["congestion"].last(), "peg": g["peg"].last(), "crisis": g["crisis"].max(),
                      "env": g["env"].last()})
    d["ret"] = np.log(d.p_cex).diff()
    d["flow_prev"] = d["net_eth_flow"].shift(1).fillna(0.0)              # yesterday's DEX flow, as the rollouts apply it
    # inputs known at the start of the day = the previous day's values (data/real_world.X_REAL convention)
    d["eth_ret"] = d["ret"].shift(1)
    d["vol_7d"] = np.log(d["ret"].shift(1).rolling(7, min_periods=3).std(ddof=0).clip(lower=1e-4))
    tot = d["dex_usd_volume"] + d["cex_usd_volume"]
    d["dex_volume_share"] = (d["dex_usd_volume"] / tot.where(tot > 0)).fillna(0.0).shift(1).fillna(0.0)
    for c in ("log_gas", "congestion", "peg"):
        d[c] = d[c].shift(1).bfill()
    d["gap"] = np.log(d.p_dex / d.p_cex)
    d["gap_next"] = d["gap"].shift(-1)
    return d.dropna(subset=["ret", "vol_7d"])


def fit_price_process(df: pd.DataFrame, X0: float, mode: str, lambda_sparse: float = 2e-3, lambda_inv: float = 1.0, steps: int = 1500,
                      x_names=None, psi_fixed=None):
    """ret_t = mu + psi flow_{t-1} / X0 + exp(s0 + w . x_t) eps_t on the training hours (or days) outside crises. With
    psi_fixed, psi is pinned to it and left out of the optimiser (see psi_rule); otherwise it is fitted free."""
    x_names = list(x_names or X_NAMES)
    tr = df[(df.index < pd.Timestamp(TEST_START, tz="UTC")) & ~df.crisis].dropna(subset=["ret"])
    te = df[(df.index >= pd.Timestamp(TEST_START, tz="UTC")) & ~df.crisis].dropna(subset=["ret"])
    cr = df[(df.index >= pd.Timestamp(TEST_START, tz="UTC")) & df.crisis].dropna(subset=["ret"])
    X = tr[x_names].to_numpy(float); xm, xs = X.mean(0), X.std(0) + 1e-9
    norm = lambda d: torch.tensor(np.clip((d[x_names].to_numpy(float) - xm) / xs, -Z_CLIP, Z_CLIP), dtype=torch.float64)
    flow = lambda d: torch.tensor(d["flow_prev"].to_numpy(float) / X0, dtype=torch.float64)
    ret = lambda d: torch.tensor(d["ret"].to_numpy(float), dtype=torch.float64)
    gate = SparseGate(len(x_names), mode=mode, init_logit=1.0).double()
    pp = PriceProcess(len(x_names), sigma0=float(tr["ret"].std())).double()
    if psi_fixed is not None:
        with torch.no_grad():
            pp.psi.fill_(float(psi_fixed))
        pp.psi.requires_grad_(False)
    opt = torch.optim.Adam([{"params": [q for q in pp.parameters() if q.requires_grad], "lr": 1e-2}, {"params": list(gate.parameters()), "lr": 3e-2}])
    env = torch.tensor(tr["env"].to_numpy())
    envs = torch.unique(env)
    Xt, ft, rt = norm(tr), flow(tr), ret(tr)
    for step in range(steps):
        nll = -pp.log_prob(rt, ft, gate.mask(Xt, "price"))
        means = torch.stack([nll[env == e].mean() for e in envs])
        loss = means.mean()
        if mode == "sparse":
            loss = loss + lambda_sparse * torch.sigmoid(gate.logits["price"]).sum() + lambda_inv * means.var(unbiased=False)
        opt.zero_grad(); loss.backward(); opt.step()
    gate.hard = True
    with torch.no_grad():
        out = {"mode": mode, "gate_open": [x_names[j] for j in gate.selection()["price"]], "fitted": pp.fitted, "psi_pinned": psi_fixed is not None,
               "nll_train": float(-pp.log_prob(rt, ft, gate.mask(Xt, "price")).mean()),
               "nll_test": float(-pp.log_prob(ret(te), flow(te), gate.mask(norm(te), "price")).mean()) if len(te) else None,
               "nll_crisis": float(-pp.log_prob(ret(cr), flow(cr), gate.mask(norm(cr), "price")).mean()) if len(cr) else None,
               "hours": {"train": int(len(tr)), "test": int(len(te)), "crisis": int(len(cr))}}
    return out, pp, gate, (xm, xs)


PSI_SE_MULT = 2.0   # the lagged regression sets psi only when its slope is negative and this many standard errors from zero


def psi_rule(reg: dict, kyle: dict | None) -> dict:
    """The impact coefficient the rollouts use. The lagged regression (ret_t on flow_{t-1} / X0) identifies the permanent
    impact of arbitrage flow on the exchange, but on hourly or daily ETH it is usually indistinguishable from zero. A
    sale at the exchange cannot raise its price, so psi <= 0 by construction (M3 P2 writes it as the magnitude
    psi = lambda_K X0). The rule: the regression slope if it is negative and more than PSI_SE_MULT standard errors from
    zero; otherwise the Kyle bound -lambda_K X0 (median over the training days), which bounds the permanent impact
    from above in magnitude (one venue, one-minute total impact; exchange_depth.py) and so makes lambda-hat
    conservative in M1's direction. Without depth data and without a usable regression, psi = 0 (no impact)."""
    psi, se = float(reg["psi"]), float(reg["se"])
    if np.isfinite(psi) and np.isfinite(se) and psi < 0 and abs(psi) > PSI_SE_MULT * se:
        return {"psi": psi, "source": "lagged regression", "regression": psi, "regression_se": se,
                "kyle_bound": (-kyle["psi_median"] if kyle else None)}
    if kyle is not None and np.isfinite(kyle["psi_median"]) and kyle["psi_median"] > 0:
        return {"psi": -float(kyle["psi_median"]), "source": "kyle_lambda_bound", "regression": psi, "regression_se": se,
                "kyle_bound": -float(kyle["psi_median"])}
    return {"psi": 0.0, "source": "none", "regression": psi, "regression_se": se, "kyle_bound": None}


def p2_check(df: pd.DataFrame, tau: float) -> dict:
    """Next-hour exchange return on the current gap, split by the dead zone (M3 P2/P3 prediction table)."""
    ok = df[["gap", "ret_next"]].dropna()
    g, r = ok["gap"].to_numpy(), ok["ret_next"].to_numpy()
    out = {}
    for name, m in (("active", np.abs(g) > tau), ("inactive", np.abs(g) <= tau)):
        if m.sum() < 100:
            continue
        X = np.stack([np.ones(m.sum()), g[m]], 1)
        beta, *_ = np.linalg.lstsq(X, r[m], rcond=None)
        e = r[m] - X @ beta
        XtX = np.linalg.pinv(X.T @ X)
        cov = XtX @ (X * (e ** 2)[:, None]).T @ X @ XtX
        out[name] = {"hours": int(m.sum()), "slope": float(beta[1]), "se": float(np.sqrt(cov[1, 1]))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prices", required=True)
    ap.add_argument("--dex", default=os.path.join(HERE, "results", "dex_panel", "dex_hourly_eth.csv.gz"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--gas-price-csv", default=os.path.join(HERE, "results", "d1_gas", "gas_price_daily.csv"),
                    help="results/d1_gas/gas_price_daily.csv fills the hours before London with the paid gas price (real.gas_series, v4); "
                         "pass an empty string to rebuild the archived 2026-12-06 fit, which filled them with the sample median")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    df = build_series(a.prices, a.dex, a.gas_price_csv)
    both = df.dropna(subset=["p_dex", "p_cex"])
    X0 = float(both.loc[both.index < pd.Timestamp(TEST_START, tz="UTC"), "eth_depth"].median())   # reference reserve from the training period
    res = {"hours": int(len(both)), "first": str(both.index.min()), "last": str(both.index.max()), "X0_reference_eth_depth": X0,
           "gap_abs_median_bp": float(1e4 * both["gap"].abs().median()), "gap_abs_p99_bp": float(1e4 * both["gap"].abs().quantile(0.99))}
    tr = both[(both.index < pd.Timestamp(TEST_START, tz="UTC")) & ~both.crisis]
    arb = fit_arbitrageur(tr, X0)
    res["arbitrageur"] = {k: v for k, v in arb.items() if k != "policy"}
    res["arbitrageur_test"] = {k: v for k, v in fit_arbitrageur(both[(both.index >= pd.Timestamp(TEST_START, tz="UTC")) & ~both.crisis], X0).items()
                               if k in ("tau_dead_zone", "closed_fraction_mean", "closed_fraction_median", "gap_abs_median_bp", "active_hours")}
    # psi: the lagged regression (ret_t on flow_{t-1}, the simulator's timing), the contemporaneous one for the record, and Kyle's lambda
    trr = tr.dropna(subset=["ret"])
    ps = estimate_psi(trr["ret"].to_numpy(), trr["flow_prev"].to_numpy() / X0)    # flow = net ETH bought on the DEX, carried to the exchange by arbitrage (the fit's and the simulator's sign)
    res["psi_regression"] = ps
    res["psi_regression_contemporaneous"] = estimate_psi(trr["ret"].to_numpy(), trr["net_eth_flow"].to_numpy() / X0)
    dep = pd.read_csv(os.path.join(a.prices, "depth_daily.csv.gz")) if os.path.exists(os.path.join(a.prices, "depth_daily.csv.gz")) else None
    kyle = None
    if dep is not None:
        e = dep[(dep.asset == "WETH") & (pd.to_datetime(dep.date) < pd.Timestamp(TEST_START)) & (dep.kyle_lambda > 0)]
        kyle = {"kyle_lambda_median": float(e.kyle_lambda.median()), "psi_median": float(e.kyle_lambda.median() * X0),
                "psi_p10": float(e.kyle_lambda.quantile(0.1) * X0), "psi_p90": float(e.kyle_lambda.quantile(0.9) * X0), "days": int(len(e)),
                "period": f"training days before {TEST_START} with a positive slope"}
        res["psi_from_kyle_lambda"] = kyle
    # the daily-step regressions first, since the rule reads the daily one (the rollouts' step)
    daily = to_daily(both)
    dtr = daily[(daily.index < pd.Timestamp(TEST_START, tz="UTC")) & ~daily.crisis]
    res["psi_regression_daily"] = estimate_psi(dtr["ret"].to_numpy(), dtr["flow_prev"].to_numpy() / X0)
    res["psi_regression_daily_contemporaneous"] = estimate_psi(dtr["ret"].to_numpy(), dtr["net_eth_flow"].to_numpy() / X0)
    res["psi_used"] = psi_rule(res["psi_regression_daily"], kyle)
    res["psi_used"]["rule"] = (f"lagged daily regression slope if negative and > {PSI_SE_MULT:g} se from zero, else the Kyle bound "
                               "-lambda_K X0 over the training days; the same psi at the hourly and the daily step (permanent impact is per unit sold)")
    res["p2_check"] = p2_check(tr, arb["tau_dead_zone"])
    res["price_process"] = {}
    os.makedirs(a.out, exist_ok=True)
    for mode in ("none", "dense", "sparse"):
        out, pp, gate, (xm, xs) = fit_price_process(both, X0, mode, steps=a.steps, psi_fixed=res["psi_used"]["psi"])
        res["price_process"][mode] = out
        torch.save({"price": pp.state_dict(), "gate": gate.state_dict(), "x_names": X_NAMES, "X0": X0, "mode": mode, "x_mean": xm, "x_std": xs},
                   os.path.join(a.out, f"price_process_{mode}.pt"))
    # the daily process the rollouts use (one step = one day), same arms, same pinned psi
    res["price_process_daily"] = {"days": int(len(daily))}
    for mode in ("none", "dense", "sparse"):
        out, pp, gate, (xm, xs) = fit_price_process(daily, X0, mode, steps=a.steps, x_names=X_NAMES_DAILY, psi_fixed=res["psi_used"]["psi"])
        res["price_process_daily"][mode] = out
        torch.save({"price": pp.state_dict(), "gate": gate.state_dict(), "x_names": X_NAMES_DAILY, "X0": X0, "mode": mode, "x_mean": xm, "x_std": xs},
                   os.path.join(a.out, f"price_process_daily_{mode}.pt"))
    torch.save({"arbitrageur": arb["policy"].state_dict(), "tau": arb["tau_dead_zone"], "X0": X0}, os.path.join(a.out, "arbitrageur.pt"))
    # the same fit at the daily step (closed fraction of the day's closing gap by the next close), for the rollouts
    arb_d = fit_arbitrageur(dtr, X0)
    res["arbitrageur_daily"] = {k: v for k, v in arb_d.items() if k != "policy"}
    torch.save({"arbitrageur": arb_d["policy"].state_dict(), "tau": arb_d["tau_dead_zone"], "X0": X0, "step": "day"}, os.path.join(a.out, "arbitrageur_daily.pt"))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "w2_arb_price_real.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    open(os.path.join(a.out, "w2_arb_price_real.md"), "w").write(render(res))
    print(render(res))
    return 0


def render(r: dict) -> str:
    L = ["# W2 arbitrageur and price process on real data", "",
         "Generated by `experiments/run_w2_arb_price_real.py`. Hourly ETH: Binance (exchange) against the WETH/stable Uniswap pools (DEX). "
         "Real data, not yet checked by an author: not a paper result.", "",
         f"Hours with both venues: {r['hours']} ({r['first']} to {r['last']}). Reference DEX depth X0 = {r['X0_reference_eth_depth']:.0f} ETH. "
         f"Gap |log(DEX/CEX)|: median {r['gap_abs_median_bp']:.1f} bp, 99th percentile {r['gap_abs_p99_bp']:.1f} bp.", "",
         "## Arbitrageur", ""]
    ar = r["arbitrageur"]
    L += [f"Dead zone tau = {1e4 * ar['tau_dead_zone']:.1f} bp ({ar['dead_zone_fit']['tau_source']}; arbitrage label: {ar['dead_zone_fit']['label']}, "
          f"{ar['dead_zone_fit']['arbitrage_steps']} steps). Active hours {ar['active_hours']} of {ar['hours']} in training. "
          f"Closed fraction of the gap per hour: mean {ar['closed_fraction_mean']:.3f}, median {ar['closed_fraction_median']:.3f}. "
          f"Fitted: {ar['fitted']}. Test period: {r['arbitrageur_test']}.", "",
          "| log gas | Hours | Observed closed fraction (median) | Mean | Predicted |", "| --- | --- | --- | --- | --- |"]
    for b in ar["by_gas"]:
        L.append(f"| {b['log_gas']} | {b['hours']} | {b['observed_closed_fraction']:.3f} | {b['mean_closed_fraction']:.3f} | {b['predicted']:.3f} |")
    if "arbitrageur_daily" in r:
        ad = r["arbitrageur_daily"]
        L += ["", f"At the daily step (the rollouts' step): dead zone {1e4 * ad['tau_dead_zone']:.1f} bp, closed fraction of the closing gap by the next close "
              f"mean {ad['closed_fraction_mean']:.3f}, median {ad['closed_fraction_median']:.3f}, fitted {ad['fitted']} ({ad['active_hours']} active days of {ad['hours']})."]
    pc = r.get("psi_regression_contemporaneous", {})
    L += ["", "## Exchange impact psi", "",
          f"Regression of the hourly exchange return on the previous hour's arbitrage flow (ETH sold at the exchange / X0, the simulator's timing): "
          f"psi = {r['psi_regression']['psi']:.4g} (se {r['psi_regression']['se']:.2g}, {r['psi_regression']['n_nonzero_flow']} active hours). "
          f"On the same hour's flow the slope is {pc.get('psi', float('nan')):.4g} (se {pc.get('se', float('nan')):.2g}): reverse causality, since the exchange "
          "moves first and arbitrage flows toward the lagging DEX, so it is recorded and not used."]
    if "psi_from_kyle_lambda" in r:
        k = r["psi_from_kyle_lambda"]
        L.append(f"From Kyle's lambda on Binance 1-minute data: |psi| = lambda x X0 = {k['psi_median']:.4g} (median over {k['days']} {k.get('period', 'days')}; "
                 f"10th to 90th percentile {k['psi_p10']:.3g} to {k['psi_p90']:.3g}).")
    if "psi_used" in r:
        u = r["psi_used"]
        L.append(f"**psi used in the price processes and rollouts: {u['psi']:.4g} ({u['source']})**; rule: {u['rule']}.")
    L += ["", "P2 check: next-hour exchange return on the current gap, by dead zone: " + json.dumps(r["p2_check"]), "",
          "## Price process (hourly)", "", "| Gate arm | Open inputs | mu | psi | sigma0 | NLL train | NLL test | NLL crisis |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode, p in r["price_process"].items():
        f = p["fitted"]
        L.append(f"| {mode} | {', '.join(p['gate_open']) or 'none'} | {f['mu']:.2e} | {f['psi']:.3g} | {f['sigma0']:.4f} | {p['nll_train']:.4f} | "
                 f"{p['nll_test']:.4f} | {p['nll_crisis']:.4f} |")
    if "price_process_daily" in r:
        L += ["", f"## Price process (daily, {r['price_process_daily']['days']} days; the step of the rollouts)", "",
              f"Daily psi by the lagged regression: {r['psi_regression_daily']['psi']:.3g} (se {r['psi_regression_daily']['se']:.2g}); "
              f"on the same day's flow {r.get('psi_regression_daily_contemporaneous', {}).get('psi', float('nan')):.3g}.", "",
              "| Gate arm | Open inputs | mu | psi | sigma0 | NLL train | NLL test | NLL crisis |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for mode in ("none", "dense", "sparse"):
            p = r["price_process_daily"][mode]; f = p["fitted"]
            L.append(f"| {mode} | {', '.join(p['gate_open']) or 'none'} | {f['mu']:.2e} | {f['psi']:.3g} | {f['sigma0']:.4f} | {p['nll_train']:.4f} | "
                     f"{p['nll_test']:.4f} | {p['nll_crisis']:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
