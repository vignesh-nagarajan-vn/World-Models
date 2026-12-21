"""Figure 1 of the paper: M1's bounds against the measured cascade errors on the real test states.

    python experiments/plot_real_e3_m1.py [--e3 results/real_e3/e3.json] [--out results/real_e3]

Reads the per-case M1 records that run_real_e3.py saved and draws two panels, one point per (test state, shock):
  (a) Corollary 1: cascade error |D*_true - D*_model| against its bound, subcritical cases only.
  (b) Proposition 5: breach-shock error against L_phi * eta, one point per wall.
Points under the diagonal satisfy the bound. No new computation: the figure plots the saved numbers.
Real data; not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Categorical slots 1 and 2 of the dataviz reference palette, validated for CVD separation; marker shape is the
# secondary encoding, since orange is under 3:1 against white.
STYLE = {"aave_v2": ("Aave v2", "#257de0", "o"), "compound_v2": ("Compound v2", "#f47230", "^")}
FLOOR = 1e-9  # errors below this print at the floor so a log axis can show them


def collect(e3: dict):
    corr, breach = {}, {}
    for proto, r in e3.items():
        xs, ys, bx, by = [], [], [], []
        for row in r["m1"]:
            for c in row.get("cases") or []:
                if c and c.get("subcritical") and np.isfinite(c.get("bound", np.nan)):
                    xs.append(c["bound"]); ys.append(c["error"])
            for b in row.get("breach") or []:
                if b and np.isfinite(b.get("L_eta", np.nan)):
                    bx.append(b["L_eta"]); by.append(b["breach_error"])
        corr[proto] = (np.array(xs), np.array(ys)); breach[proto] = (np.array(bx), np.array(by))
    return corr, breach


def panel(ax, data, xlabel, ylabel, title):
    lo, hi = np.inf, 0.0
    for proto, (x, y) in data.items():
        if not len(x):
            continue
        name, color, marker = STYLE.get(proto, (proto, "#666666", "s"))
        y = np.maximum(y, FLOOR)
        ax.scatter(x, y, s=20, marker=marker, color=color, edgecolor="white", linewidth=0.6, label=f"{name} ({len(x)})", zorder=3)
        lo = min(lo, x.min(), y.min()); hi = max(hi, x.max(), y.max())
    lo, hi = lo / 3, hi * 3
    ax.plot([lo, hi], [lo, hi], color="#555555", linewidth=1.2, zorder=2)
    ax.text(hi / 30, hi / 12, "bound", ha="right", va="bottom", fontsize=8, color="#555555")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(ylabel, fontsize=9); ax.set_title(title, fontsize=9, loc="left")
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e3", default=os.path.join(HERE, "results", "real_e3", "e3.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "real_e3"))
    a = ap.parse_args(argv)
    e3 = json.load(open(a.e3, encoding="utf-8"))
    corr, breach = collect(e3)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42})
    if shutil.which("latex"):                                          # Type 1 fonts, as ICML asks
        plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}\usepackage{amsmath}"})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.35), constrained_layout=True)
    panel(axes[0], corr, r"Corollary 1 bound (log-price drop)", r"cascade error $|D^*_\mu - D^*_\nu|$",
          "(a) subcritical states")
    panel(axes[1], breach, r"$L_\varphi\,\eta$ (log-price drop)", "breach-shock error", "(b) walls")
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig1_m1_bounds.{ext}"), dpi=200)
    summary = {p: {"corollary1_cases": int(len(corr[p][0])), "corollary1_max_ratio": float(np.max(corr[p][1] / corr[p][0])) if len(corr[p][0]) else None,
                   "breach_cases": int(len(breach[p][0])), "breach_max_ratio": float(np.max(breach[p][1] / breach[p][0])) if len(breach[p][0]) else None}
               for p in corr}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
