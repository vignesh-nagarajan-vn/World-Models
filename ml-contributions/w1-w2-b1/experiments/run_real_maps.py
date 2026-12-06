"""Liquidation maps on real positions: descriptive summaries for RQ3's map-dependence design.

    python experiments/run_real_maps.py --snapshots SNAP_DIR

Reads the snapshots of `run_position_snapshots.py` and, for each, the
liquidation map M1 calls mu: every borrower's log price drop at which it
becomes liquidatable, with the collateral a liquidation would force-sell.

Fixed on 2026-11-23, before any map was computed:
  shock "eth"       ETH alone falls (WETH on Aave, cETH on Compound), other
                    prices fixed: `fast.liquidation_drop` on that column
  shock "crypto"    every asset that is not a dollar stablecoin falls by the same
                    log drop, stablecoins fixed: the same formula with the
                    non-stable columns summed (STABLES below)
  mass              close factor times the position's debt value times one plus
                    the collateral-weighted bonus, in ETH at the snapshot's prices:
                    the collateral one liquidation would seize at that moment
  kept              borrowers with debt worth at least 0.01 ETH, all assets
                    priced and supported, and not yet liquidatable (drop above 0);
                    those already liquidatable are counted apart
Reported per snapshot: the mass within drops of 5, 10, 20 and 30%, in ETH and
in US dollars and as a share of all collateral of kept borrowers, and the
already-liquidatable mass. For the pre-cascade snapshots, the realized cascade
size from `results/real_cascades` sits beside them.

With `--dex`, each snapshot also gets a DEX-only lambda for the ETH shock, and the same
for the crypto shock (every volatile asset falls with ETH, the shock the world model and
`run_real_e3.py`'s true map simulate; keys `dex_crypto`, `cex_crypto`):
  depth       the ETH side of every WETH pool against USDC, USDT or DAI in the
              DEX panel on the snapshot's day (Uniswap v2 reserves plus v3
              virtual reserves of the active range)
  L_phi_dex   2 / depth: the log-price move per ETH sold into a constant-product
              pool of that depth, for small sales
  lambda_dex  `cascades.lambda_hat` of the ETH-shock map (drop, mass in ETH) with
              L_phi_dex, on drops 0 to 0.3, at bandwidths 0.005, 0.01 and 0.02
This is an upper bound on the paper's lambda: exchange markets add depth the
DEX panel does not see, and arbitrage links them (M3). With `--depth` as well, the
transmitted slope with exchange depth (M3 P2) gives the `cex` lambda next to it, with the
value at the upper end of Kyle's lambda interval as `hi`. It is descriptive.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.eval.cascades import lambda_hat  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402

STABLES = {"USDC", "USDT", "DAI", "BUSD", "TUSD", "GUSD", "sUSD", "USDP", "FRAX", "LUSD", "FEI", "UST", "SAI", "PAX"}
DROPS = (0.05, 0.10, 0.20, 0.30)


def _plain(sym: str, protocol: str) -> str:
    return sym[1:] if protocol == "compound_v2" and sym.startswith("c") else sym


def group_drop(collateral, debt, price, lt, cols) -> np.ndarray:
    """Log drop of the assets in `cols`, all together, at which the health factor reaches 1 (others fixed).
    The algebra of `fast.liquidation_drop` with the shocked columns summed."""
    cv = collateral * price * lt
    dv = debt * price
    a_num, a_den = cv[:, cols].sum(1), dv[:, cols].sum(1)
    rest_num, rest_den = cv.sum(1) - a_num, dv.sum(1) - a_den
    with np.errstate(divide="ignore", invalid="ignore"):
        coef, rhs = a_num - a_den, rest_den - rest_num
        x = np.where(coef > 0, -np.log(np.maximum(rhs / np.where(coef > 0, coef, 1.0), 1e-300)), np.nan)
    x = np.where((coef > 0) & (rhs <= 0), np.inf, x)
    x = np.where((coef <= 0), np.where(cv.sum(1) < dv.sum(1), -np.inf, np.inf), x)
    return x


def summarize(s: PositionSnapshot, eth_depth: float = None, L_cex: dict = None) -> dict:
    price = s.price.copy()
    bad_cols = ~np.isfinite(price)
    price[bad_cols] = 0.0
    dv = (s.debt * price).sum(1)
    cvalue = (s.collateral * price).sum(1)
    flagged = set(s.flags.get("unsupported", [])) | set(s.flags.get("unpriced", []))
    ok = (dv >= 0.01) & np.array([u not in flagged for u in s.users], bool)
    w = s.collateral * price
    bonus = np.where(w.sum(1) > 0, (w * s.bonus).sum(1) / np.maximum(w.sum(1), 1e-300), 0.0)
    mass = s.close_factor * dv * (1.0 + bonus)
    names = [_plain(a, s.protocol) for a in s.assets]
    eth_col = [names.index("WETH" if "WETH" in names else "ETH")]
    crypto_cols = [j for j, n in enumerate(names) if n not in STABLES]
    out = {"protocol": s.protocol, "block": s.block, "timestamp": s.timestamp, "eth_usd": s.eth_usd, "borrowers": int(ok.sum()),
           "collateral_eth": float(cvalue[ok].sum()), "debt_eth": float(dv[ok].sum()), "shocks": {}}
    for name, cols in (("eth", eth_col), ("crypto", crypto_cols)):
        x = group_drop(s.collateral, s.debt, price, s.lt, cols)
        already = ok & (x <= 0)
        live = ok & (x > 0) & np.isfinite(x)
        row = {"already_liquidatable_mass_eth": float(mass[already].sum()), "already_liquidatable_borrowers": int(already.sum())}
        for d in DROPS:
            sel = live & (x <= -np.log(1 - d))
            row[f"mass_within_{int(d * 100)}pct_eth"] = float(mass[sel].sum())
            row[f"mass_within_{int(d * 100)}pct_share_of_collateral"] = float(mass[sel].sum() / cvalue[ok].sum()) if cvalue[ok].sum() > 0 else float("nan")
        out["shocks"][name] = row
        if eth_depth:
            # lambda per shock. "eth" shocks WETH alone; "crypto" moves every volatile asset with ETH (beta one), the
            # shock the world model simulates and run_real_e3.py's true map uses. The ETH-shock values keep their
            # 2026-11-23 keys ("dex", "cex"); the crypto-shock ones sit under "dex_crypto" and "cex_crypto".
            live = ok & np.isfinite(x) & (x > 0)
            m = np.stack([x[live], mass[live]], 1)
            L = 2.0 / eth_depth
            sfx = "" if name == "eth" else "_crypto"
            out["dex" + sfx] = {"eth_depth": float(eth_depth), "L_phi_dex": L,
                                "lambda_dex": {str(h): lambda_hat(m, L, 0.0, 0.3, h) if len(m) else 0.0 for h in (0.005, 0.01, 0.02)}}
            if L_cex:
                # transmitted slope with exchange depth (M3 P2, wmcredit/eval/exchange_depth.py): the slope that
                # reaches eligibility once arbitrage has carried the pool move to the exchange
                Lc = L_cex["L_phi"]
                out["cex" + sfx] = {**L_cex, "lambda_cex": {str(h): lambda_hat(m, Lc, 0.0, 0.3, h) if len(m) else 0.0 for h in (0.005, 0.01, 0.02)},
                                    "lambda_cex_hi": {str(h): lambda_hat(m, L_cex["L_phi_hi"], 0.0, 0.3, h) if len(m) else 0.0 for h in (0.005, 0.01, 0.02)}}
    return out


def eth_depth_by_day(dex_csv: str) -> dict:
    import pandas as pd
    d = pd.read_csv(dex_csv)
    d = d[((d.symbol0 == "WETH") & d.symbol1.isin(["USDC", "USDT", "DAI"])) | ((d.symbol1 == "WETH") & d.symbol0.isin(["USDC", "USDT", "DAI"]))]
    d["eth"] = np.where(d.symbol0 == "WETH", d.reserve0, d.reserve1)
    return d.groupby("date").eth.sum().to_dict()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "real_maps"))
    ap.add_argument("--dex", default=None, help="dex_daily.csv.gz of build_dex_panel.py, for the DEX-only lambda")
    ap.add_argument("--depth", default=None, help="depth_daily.csv.gz of exchange_prices.py: adds the exchange-depth lambda (M3 P2)")
    a = ap.parse_args(argv)
    depth = eth_depth_by_day(a.dex) if a.dex else {}
    cex_daily = None
    if a.depth and a.dex:
        from wmcredit.eval import exchange_depth as XD
        cex_daily = XD.daily_L_phi(XD.load_depth(a.depth), depth, "WETH")
    index = json.load(open(os.path.join(a.snapshots, "snapshots_index.json")))
    casc = {}
    cpath = os.path.join(HERE, "results", "real_cascades", "real_cascades.json")
    if os.path.exists(cpath):
        for p, b in json.load(open(cpath))["protocols"].items():
            for c in b["gaps"]["primary_6h"]["largest"]:
                casc[(p, int(c["first_block"]))] = c
    rows = []
    for p, entries in index.items():
        for e in entries:
            s = PositionSnapshot.load(os.path.join(a.snapshots, e["file"]))
            import datetime as _dt
            day = _dt.datetime.fromtimestamp(s.timestamp, _dt.timezone.utc).strftime("%Y-%m-%d")
            L_cex = None
            if cex_daily is not None and len(cex_daily):
                from wmcredit.eval import exchange_depth as XD
                L_cex = XD.L_phi_at(cex_daily, day)
            r = summarize(s, depth.get(day), L_cex)
            r["why"] = e.get("why", "")
            c = casc.get((p, e["target_block"]))
            if c:
                r["realized_cascade_usd"] = c["size_usd"]
                r["realized_cascade_liquidations"] = c["n"]
            rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "real_maps.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
        fh.write("\n")
    L = ["# Liquidation maps on real positions", "", "Generated by `experiments/run_real_maps.py`; definitions in its docstring. Descriptive.", "",
         "Lambda columns: `lambda_hat` at bandwidth 0.01 on drops 0 to 0.3, for the ETH shock (WETH alone falls) and the crypto shock (every volatile asset falls with ETH, the shock the world model and E3 simulate); DEX-only uses 2 / depth, exchange depth uses M3 P2's transmitted slope from Kyle's lambda (`wmcredit/eval/exchange_depth.py`).", "",
         "| Protocol | Snapshot | Borrowers | Collateral (ETH) | ETH shock: mass within 10% (ETH) | within 20% | Crypto shock: within 10% | within 20% | Already liquidatable | ETH shock: DEX-only lambda | ETH shock: exchange-depth lambda | Crypto shock: DEX-only lambda | Crypto shock: exchange-depth lambda | Realized cascade |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        e, c = r["shocks"]["eth"], r["shocks"]["crypto"]
        real = f"${r['realized_cascade_usd'] / 1e6:,.1f}M" if "realized_cascade_usd" in r else ""
        lam = f"{r['dex']['lambda_dex']['0.01']:.3f}" if "dex" in r else ""
        lamc = f"{r['cex']['lambda_cex']['0.01']:.3f} (hi {r['cex']['lambda_cex_hi']['0.01']:.3f})" if "cex" in r else ""
        lam2 = f"{r['dex_crypto']['lambda_dex']['0.01']:.3f}" if "dex_crypto" in r else ""
        lamc2 = f"{r['cex_crypto']['lambda_cex']['0.01']:.3f} (hi {r['cex_crypto']['lambda_cex_hi']['0.01']:.3f})" if "cex_crypto" in r else ""
        L.append(f"| {r['protocol']} | {r['why']} | {r['borrowers']:,} | {r['collateral_eth']:,.0f} | {e['mass_within_10pct_eth']:,.0f} | "
                 f"{e['mass_within_20pct_eth']:,.0f} | {c['mass_within_10pct_eth']:,.0f} | {c['mass_within_20pct_eth']:,.0f} | "
                 f"{c['already_liquidatable_mass_eth']:,.0f} | {lam} | {lamc} | {lam2} | {lamc2} | {real} |")
    pre = [r for r in rows if "realized_cascade_usd" in r]
    if len(pre) >= 5:
        from scipy.stats import spearmanr
        x = [r["shocks"]["crypto"]["mass_within_20pct_eth"] * r["eth_usd"] for r in pre]
        y = [r["realized_cascade_usd"] for r in pre]
        rho = spearmanr(x, y)
        L += ["", f"Pre-cascade snapshots: Spearman correlation of the crypto-shock mass within 20% (in USD) with the realized cascade size, "
                  f"{rho.statistic:.2f} (p {rho.pvalue:.3f}, {len(pre)} cascades). Descriptive; the cascades are the largest ones, so the sample is selected."]
    with open(os.path.join(a.out, "real_maps.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"{len(rows)} snapshots summarized -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
