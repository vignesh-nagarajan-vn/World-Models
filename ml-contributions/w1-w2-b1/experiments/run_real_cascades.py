"""Liquidation cascades on real chain data: the RQ3 target statistics.

    python experiments/run_real_cascades.py [--gap-blocks 1800]

Reads the liquidation lists the W1 replay wrote (`results/w1_real/*_liquidations.csv.gz`)
and the daily position panels (`results/g1_positions/*_daily_*.csv*`) for prices.
Writes `results/real_cascades/real_cascades.{json,md}`.

Definitions, fixed on 2026-11-23 before any real cascade statistic was computed:
  volume    the debt repaid by a liquidation, in US dollars at the day's oracle
            price (the panel's price_eth times eth_usd); for Compound the repay
            amount of the borrowed market. Liquidations of an asset with no
            price that day are left out and counted.
  cascade   a maximal run of liquidations whose consecutive blocks are at most
            `gap` blocks apart (`cascades.cluster_cascades`), as in the
            methodology's RQ3 design. The primary gap is 1,800 blocks: 6 hours
            at 12-second blocks (about 6.6 hours before the Merge), the real-time
            reading of the frozen synthetic protocol's 6 one-hour steps. 300 and
            7,200 blocks (1 and 24 hours) are reported as sensitivity checks.
  size      the summed volume of a cascade.
  crisis    a cascade whose first liquidation falls within 30 days either side
            of one of the five crisis dates of the RQ1 event file.
Tail statistics come from `eval.tails` with the frozen settings: the Hill index
on the top 10% with a bootstrap interval, CVaR at the highest level the sample
supports, both with 400 bootstrap draws and seed 0.

This is descriptive. It fixes what E3's models will be scored against; it
makes no claim about any model.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.cascades import cluster_cascades  # noqa: E402
from wmcredit.eval.tails import cvar_ci, cvar_level, hill_ci, hill_k  # noqa: E402

CRISES = {"Black Thursday": "2020-03-12", "Terra/UST": "2022-05-09", "FTX": "2022-11-08", "USDC depeg": "2023-03-11", "Curve exploit": "2023-07-30"}
GAPS = {"primary_6h": 1800, "check_1h": 300, "check_24h": 7200}


def _prices(panel_dir: str, protocol: str):
    p = os.path.join(panel_dir, f"{protocol}_daily_assets.csv.gz")
    m = os.path.join(panel_dir, f"{protocol}_daily_market.csv")
    if not (os.path.exists(p) and os.path.exists(m)):
        return None
    a = pd.read_csv(p, usecols=["date", "asset", "price_eth"])
    e = pd.read_csv(m, usecols=["date", "eth_usd"])
    a = a.merge(e, on="date", how="left")
    a["usd"] = a.price_eth * a.eth_usd
    return a.set_index(["date", "asset"])["usd"]


def liquidations(results_dir: str, panel_dir: str) -> pd.DataFrame:
    """(protocol, block, date, usd) per checked or priced liquidation, both protocols where their files exist."""
    spec = d1_spec.build()
    out = []
    a_px = _prices(panel_dir, "aave_v2")
    path = os.path.join(results_dir, "aave_v2_liquidations.csv.gz")
    if a_px is not None and os.path.exists(path):
        dec = {r.symbol: r.decimals for r in spec.aave_reserves}
        l = pd.read_csv(path, usecols=["block", "date", "debt", "debt_to_cover"])
        l["tokens"] = l.debt_to_cover.astype(float) / l.debt.map(lambda s: 10.0 ** dec.get(s, 18))
        l["usd"] = l.tokens * [a_px.get((d, s), np.nan) for d, s in zip(l.date, l.debt)]
        l["protocol"] = "aave_v2"
        out.append(l[["protocol", "block", "date", "usd"]])
    c_px = _prices(panel_dir, "compound_v2")
    path = os.path.join(results_dir, "compound_v2_liquidations.csv.gz")
    if c_px is not None and os.path.exists(path):
        dec = {s: c["decimals"] for s, c in spec.ctokens.items()}
        l = pd.read_csv(path, usecols=["block", "date", "borrowed", "repay_amount"])
        l["tokens"] = l.repay_amount.astype(float) / l.borrowed.map(lambda s: 10.0 ** (dec.get(s) or 18))
        l["usd"] = l.tokens * [c_px.get((d, s), np.nan) for d, s in zip(l.date, l.borrowed)]
        l["protocol"] = "compound_v2"
        out.append(l[["protocol", "block", "date", "usd"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["protocol", "block", "date", "usd"])


def cascades(l: pd.DataFrame, gap: int) -> pd.DataFrame:
    """One row per cascade: first block, first date, size in USD, number of liquidations."""
    l = l.sort_values("block")
    b, d, v = l.block.to_numpy(), l.date.to_numpy(), l.usd.to_numpy(float)
    rows, start = [], 0
    for i in range(1, len(b) + 1):
        if i == len(b) or b[i] - b[i - 1] > gap:
            rows.append({"first_block": int(b[start]), "first_date": d[start], "size_usd": float(v[start:i].sum()), "n": i - start})
            start = i
    c = pd.DataFrame(rows)
    # cross-check against the package's clustering on (step, volume)
    ref = cluster_cascades(np.column_stack([b.astype(float), v]), quiet_gap=gap)
    if len(ref) != len(c) or not np.allclose(np.sort(ref), np.sort(c.size_usd.to_numpy())):
        raise AssertionError("cascade clustering disagrees with eval.cascades.cluster_cascades")
    days = {k: dt.date.fromisoformat(x) for k, x in CRISES.items()}
    def crisis(date: str):
        dd = dt.date.fromisoformat(date)
        near = [k for k, x in days.items() if abs((dd - x).days) <= 30]
        return near[0] if near else ""
    c["crisis"] = c.first_date.map(crisis)
    return c


def tail_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[x > 0]
    if len(x) < 20:
        return {"n": int(len(x))}
    k = hill_k(len(x))
    h = hill_ci(x, k=k)
    beta = cvar_level(len(x))
    cv = cvar_ci(x, beta=beta)
    return {"n": int(len(x)), "median_usd": float(np.median(x)), "p99_usd": float(np.quantile(x, 0.99)), "max_usd": float(x.max()),
            "hill_k": int(k), "hill": h, "cvar_level": float(beta), "cvar": cv}


def run(results_dir: str, panel_dir: str) -> dict:
    l = liquidations(results_dir, panel_dir)
    res = {"definitions": __doc__.split("Definitions, ")[1].split("This is descriptive")[0].strip(), "protocols": {}}
    for proto, g in l.groupby("protocol"):
        unpriced = int(g.usd.isna().sum())
        g = g.dropna(subset=["usd"])
        block = {"liquidations": int(len(g) + unpriced), "unpriced": unpriced, "total_usd": float(g.usd.sum()), "gaps": {}}
        for name, gap in GAPS.items():
            c = cascades(g, gap)
            calm = c[c.crisis == ""]
            block["gaps"][name] = {
                "gap_blocks": gap, "cascades": int(len(c)), "all": tail_stats(c.size_usd), "outside_crises": tail_stats(calm.size_usd),
                "by_crisis": {k: {"cascades": int((c.crisis == k).sum()), "total_usd": float(c[c.crisis == k].size_usd.sum()),
                                  "largest_usd": float(c[c.crisis == k].size_usd.max()) if (c.crisis == k).any() else 0.0} for k in CRISES},
                "largest": c.sort_values("size_usd", ascending=False).head(10).to_dict("records")}
        res["protocols"][proto] = block
    return res


def _md(res: dict) -> str:
    L = ["# Liquidation cascades on real chain data", "",
         "Generated by `experiments/run_real_cascades.py`. Descriptive statistics of the cascades E3's models will be scored against. "
         "The definitions, fixed before any statistic was computed, are in the script's docstring.", ""]
    f = lambda v: f"{v / 1e6:,.2f}M" if v >= 1e6 else f"{v / 1e3:,.1f}k"
    for proto, b in res["protocols"].items():
        L += [f"## {proto.replace('_', ' ').replace('aave', 'Aave').replace('compound', 'Compound')}", "",
              f"{b['liquidations']:,} liquidations, {b['unpriced']} without a price that day, ${f(b['total_usd'])} of debt repaid.", "",
              "| Gap | Cascades | Median size | 99th pct | Largest | Hill index (95% CI) | CVaR (level) | Outside crises: Hill |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, g in b["gaps"].items():
            a, o = g["all"], g["outside_crises"]
            hill = lambda t: (f"{t['hill']['alpha']:.2f} ({t['hill']['bootstrap'][0]:.2f} to {t['hill']['bootstrap'][1]:.2f})"
                              if "hill" in t else "n/a")
            cv = f"${f(a['cvar']['cvar'])} ({a['cvar_level']:.3f})" if "cvar" in a else "n/a"
            L.append(f"| {name.replace('_', ' ')} ({g['gap_blocks']} blocks) | {g['cascades']:,} | ${f(a.get('median_usd', 0))} | ${f(a.get('p99_usd', 0))} | "
                     f"${f(a.get('max_usd', 0))} | {hill(a)} | {cv} | {hill(o)} |")
        g = b["gaps"]["primary_6h"]
        L += ["", "Primary gap, by crisis window (30 days either side):", "", "| Crisis | Cascades | Total | Largest |", "| --- | --- | --- | --- |"]
        for k, v in g["by_crisis"].items():
            L.append(f"| {k} | {v['cascades']} | ${f(v['total_usd'])} | ${f(v['largest_usd'])} |")
        L += ["", "Ten largest cascades, primary gap:", "", "| First date | First block | Liquidations | Size | Crisis window |", "| --- | --- | --- | --- | --- |"]
        for c in g["largest"]:
            L.append(f"| {c['first_date']} | {c['first_block']:,} | {c['n']} | ${f(c['size_usd'])} | {c['crisis'] or 'none'} |")
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(HERE, "results", "w1_real"))
    ap.add_argument("--panel", default=os.path.join(HERE, "results", "g1_positions"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "real_cascades"))
    a = ap.parse_args(argv)
    res = run(a.results, a.panel)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "real_cascades.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        fh.write("\n")
    with open(os.path.join(a.out, "real_cascades.md"), "w") as fh:
        fh.write(_md(res))
    for p, b in res["protocols"].items():
        g = b["gaps"]["primary_6h"]
        print(p, g["cascades"], "cascades; Hill", g["all"].get("hill"))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
