"""Exchange depth and the transmitted impact slope L_phi on real data (M3 P2).

Inputs:
  depth_daily.csv.gz   from d1-data-pipeline/scripts/exchange_prices.py: per asset-day Kyle's lambda
                       (log price per unit of base asset bought net on Binance, from 1-minute klines),
                       its standard error, the Amihud ratio and dollar volume
  dex_daily.csv.gz     from experiments/build_dex_panel.py: per pool-day reserves; the ETH depth is the
                       WETH reserve summed over the WETH / {USDC, USDT, DAI} pools (run_real_maps.eth_depth_by_day)

The chain of M3 Part 2, per day:
  psi    = kyle_lambda * X0          exchange log move per unit of flow, flow = collateral sold / X0
  k      = psi (1 - f) X / ((2 - f) X0) = kyle_lambda (1 - f) X / (2 - f)
  L_phi  = psi (1 - f) / (X0 (1 + k)) = kyle_lambda (1 - f) / (1 + k)
so X0 cancels and L_phi is kyle_lambda scaled by (1 - f) / (1 + k): the exchange absorbs the arbitrage
flow at its own depth, and the pool's depth X enters only through k. For comparison the DEX-only
slope the earlier real-map run used is L_dex = (2 - f) / X (run_real_maps.py had 2 / X).

Caveats, stated with every number:
  - Binance alone is one venue of several; flow that arbitrageurs spread over venues meets more depth,
    so a single-venue lambda overstates psi and L_phi. The estimate is an upper bound on the transmitted
    impact, and lambda-hat built from it is conservative (too high).
  - Kyle's lambda from signed taker volume is a per-day average; impact is larger in stressed hours.
    The daily series is reported with its own interval, and crisis days are flagged by the ETH return.
  - Kyle's lambda is the contemporaneous one-minute slope, so it is the total impact at one minute: permanent
    plus the transient part (bid-ask bounce, inventory, short-horizon reversal). P2's psi and price_process.py's
    psi are the permanent impact per unit of flow at the simulator's step (a day in the real runs), and P2's
    geometric series needs each round's exchange move to persist. So lambda bounds psi / X0 from above for a
    second reason, and L_phi from it is an upper bound on the transmitted slope twice over (single venue,
    transient component). run_w2_arb_price_real.py reports the daily psi regression next to lambda X0.
  - A negative daily estimate is noise (impact cannot be negative); it is dropped, not folded in by its absolute
    value, so the 30-day median behind L_phi_at uses the remaining days.
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, Optional

import numpy as np
import pandas as pd

FEE = 0.003


def load_depth(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"]).dt.date.astype(str)
    return d


def eth_depth_by_day(dex_csv: str) -> Dict[str, float]:
    """WETH reserve summed over the WETH/{USDC,USDT,DAI} pools per day (same rule as run_real_maps)."""
    d = pd.read_csv(dex_csv)
    stables = {"USDC", "USDT", "DAI"}
    m = ((d.symbol0 == "WETH") & d.symbol1.isin(stables)) | ((d.symbol1 == "WETH") & d.symbol0.isin(stables))
    d = d[m].copy()
    d["weth"] = np.where(d.symbol0 == "WETH", d.reserve0, d.reserve1)
    return d.groupby("date")["weth"].sum().to_dict()


def transmitted_slope(kyle_lambda: float, X: float, f: float = FEE) -> dict:
    """P2 with X0 cancelled: k and L_phi per unit of collateral, from the exchange's lambda and the pool depth X."""
    lam = max(float(kyle_lambda), 0.0)
    k = lam * (1.0 - f) * X / (2.0 - f)
    return {"k": float(k), "L_phi": float(lam * (1.0 - f) / (1.0 + k)), "L_dex": float((2.0 - f) / X) if X > 0 else float("nan"),
            "psi_abs_per_X0": lam}


def daily_L_phi(depth: pd.DataFrame, dex_depth: Dict[str, float], asset: str = "WETH", f: float = FEE) -> pd.DataFrame:
    """Per day for one asset: kyle_lambda, its interval, the pool depth and the P2 slope with a delta-method interval."""
    d = depth[depth.asset == asset].copy()
    rows = []
    for r in d.itertuples(index=False):
        X = dex_depth.get(r.date)
        if X is None or not np.isfinite(X) or X <= 0:
            continue
        lam, se = float(r.kyle_lambda), float(r.kyle_se)
        if not np.isfinite(lam) or lam <= 0:                       # a negative slope is noise, not impact
            continue
        s = transmitted_slope(lam, X, f)
        lo, hi = max(lam - 1.96 * se, 0.0), lam + 1.96 * se
        rows.append({"date": r.date, "asset": asset, "kyle_lambda": lam, "kyle_se": se, "amihud": r.amihud, "usd_volume": r.usd_volume,
                     "X_dex": X, "k": s["k"], "L_phi": s["L_phi"], "L_phi_lo": transmitted_slope(lo, X, f)["L_phi"],
                     "L_phi_hi": transmitted_slope(hi, X, f)["L_phi"], "L_dex": s["L_dex"], "ratio_L_phi_over_L_dex": s["L_phi"] / s["L_dex"]})
    return pd.DataFrame(rows)


def L_phi_at(daily: pd.DataFrame, date: str, window: int = 30) -> Optional[dict]:
    """The slope to use for a snapshot on `date`: the median over the preceding `window` days
    (robust to the day's own cascade), with the interval from the same window."""
    d0 = dt.date.fromisoformat(date)
    w = daily[(pd.to_datetime(daily.date).dt.date <= d0) & (pd.to_datetime(daily.date).dt.date > d0 - dt.timedelta(days=window))]
    if len(w) < 5:
        return None
    return {"L_phi": float(w.L_phi.median()), "L_phi_lo": float(w.L_phi_lo.median()), "L_phi_hi": float(w.L_phi_hi.median()),
            "kyle_lambda": float(w.kyle_lambda.median()), "k": float(w.k.median()), "X_dex": float(w.X_dex.median()),
            "L_dex": float(w.L_dex.median()), "days": int(len(w))}
