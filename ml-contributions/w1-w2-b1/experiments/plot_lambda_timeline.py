"""Figure 3 of the paper: the local branching ratio lambda-hat of both protocols over time, on real positions.

    python experiments/plot_lambda_timeline.py [--maps results/real_maps/real_maps.json] [--out results/real_maps]

One panel per protocol. The line joins the monthly snapshots; the filled marks are the states just before the ten largest
cascades of each protocol, sized by the debt the cascade repaid. Lambda-hat is the exchange-depth value for a shock that moves every volatile asset
with ETH, the number Section 5.2 quotes. No new computation: the figure plots the saved numbers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, GREY = "#191919", "#666666"
STYLE = {"aave_v2": ("Aave v2", "#257de0"), "compound_v2": ("Compound v2", "#f47230")}
CRISES = {"Black Thursday": "2020-03-12", "Terra": "2022-05-09", "FTX": "2022-11-08", "USDC": "2023-03-11", "Curve": "2023-07-30"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default=os.path.join(HERE, "results", "real_maps", "real_maps.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "real_maps"))
    a = ap.parse_args(argv)
    rows = [r for r in json.load(open(a.maps, encoding="utf-8")) if r["borrowers"] > 0 and r.get("cex_crypto")]
    lam = lambda r: r["cex_crypto"]["lambda_cex"]["0.01"]  # noqa: E731
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42})
    if shutil.which("latex"):                                          # Type 1 fonts, as ICML asks
        plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}\usepackage{amsmath}"})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.75), sharey=True, constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, (proto, (name, color)) in zip(axes, STYLE.items()):
        when = lambda r: dt.datetime.fromtimestamp(r["timestamp"], dt.timezone.utc)  # noqa: E731
        R = sorted((r for r in rows if r["protocol"] == proto), key=lambda r: r["timestamp"])
        m = [r for r in R if r["why"].startswith("monthly")]; p = [r for r in R if r["why"].startswith("pre-cascade")]
        ax.axhspan(1, 6, color="#ec4647", alpha=0.07, linewidth=0)
        ax.axhline(1, color="#ec4647", linewidth=0.9)
        for c, day in CRISES.items():
            t = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
            if m and t >= when(m[0]):
                ax.axvline(t, color="#bbbbbb", linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
                ax.text(t, 5.6, " " + c, fontsize=5.6, color=GREY, rotation=90, ha="right", va="top")
        ax.plot([when(r) for r in m], [max(lam(r), 0.01) for r in m], color=color, linewidth=1.3, zorder=2)
        usd = np.array([r["realized_cascade_usd"] for r in p]) / 1e6
        ax.scatter([when(r) for r in p], [max(lam(r), 0.01) for r in p], s=8 + 0.6 * usd, color=color, edgecolor="white", linewidth=0.8, alpha=0.9, zorder=3)
        ax.set_yscale("log"); ax.set_ylim(0.01, 6); ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"])
        n = sum(lam(r) >= 1 for r in p)
        ax.text(0.99, 0.04, f"{name}: {n} of {len(p)} at $\\hat\\lambda\\geq 1$", transform=ax.transAxes, fontsize=8, ha="right", va="bottom", color=INK)
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=7, colors=GREY, length=2); ax.grid(True, axis="y", color="#eeeeee", linewidth=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        print(proto, "monthly", len(m), "pre-cascade", len(p), "at or above 1:", n, "largest USD m", usd.max().round(1))
    axes[0].set_ylabel(r"branching ratio $\hat\lambda$", fontsize=8, color=INK)
    allv = np.array([lam(r) for r in rows]); print("all snapshots", len(allv), "median", np.median(allv).round(3), "share >= 1", (allv >= 1).mean().round(3))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_lambda_timeline.{ext}"), dpi=220)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
