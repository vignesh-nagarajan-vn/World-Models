"""Sizes of borrower actions for the real-data rollouts (protocol v5, debt sizes and limit of v6): net daily flows per action.

    python experiments/run_w2_sizes_real.py --actions ACT_DIR

Fits `wmcredit/agents/flow_sizes.FlowSizes` on the rows each borrower checkpoint trained on: before the fit's cutoff,
outside the crisis windows, without the held-out fifth of the addresses, and without days on which the position was
liquidated. One file per cutoff year, `results/w2_real/sizes_{protocol}_before{year}.npz`; before 2022 is the main fit.

The check uses the held-out addresses before 2022, so no test window enters it. It compares the change in log health
factor over each held-out action day, net of prices, with the change the two size rules give the same positions:
  single action   the largest action alone at its Beta-fraction size, the rule up to protocol v4
  net flows       a draw from FlowSizes, the rule from v5 on
Writes results/w2_real/w2_sizes_real.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w2_borrower_real import _held_out, crisis_mask, OUT, TEST_START  # noqa: E402
from wmcredit.agents.flow_sizes import FlowSizes, limit_flows  # noqa: E402

NAMES = ["nothing", "top up", "repay", "borrow", "withdraw"]
COLS = ("user", "day", "z", "action", "frac", "n_kinds", "net_coll", "net_debt", "liquidated", "debt_eth")


def load(path: str) -> dict:
    """The rows with an action, plus each one's change in log health factor net of prices: inf when the address repaid and
    has no row the day after (it closed the position), nan when it left the panel any other way."""
    with np.load(path, allow_pickle=False) as a:
        act = a["action"]; user = a["user"]; day = a["day"]
        n_u = len(a["users"])
        key = day.astype(np.int64) * n_u + user                     # rows come day by day; make them searchable
        order = np.argsort(key, kind="stable"); skey = key[order]
        rows = np.flatnonzero(act > 0)
        nxt = np.searchsorted(skey, key[rows] + n_u)
        ok = (nxt < len(skey)) & (skey[np.minimum(nxt, len(skey) - 1)] == key[rows] + n_u)
        z = a["z"]
        d = np.full(len(rows), np.nan)
        q = order[nxt[ok]]
        d[ok] = z[q, 0].astype(float) - z[rows[ok], 0] - z[q, 8]
        out = {k: (z if k == "z" else a[k])[rows] for k in COLS}
        closed = ~ok & (a["net_debt"][rows] < 0)
        d[closed] = np.inf                                          # no debt left: safe at any price
        out.update(dlog=d, closed=closed, users=a["users"], days=a["days"])
        out["debt_usd"] = out["debt_eth"] * a["eth_usd"][out["day"]]
    return out


def single_action(r: dict) -> np.ndarray:
    """Change in log health factor under the rule up to v4 (Simulator._apply_borrower_actions)."""
    a, f, z = r["action"], r["frac"].astype(float), r["z"].astype(float)
    dv = z[:, 4] / np.exp(z[:, 0]); ltv = z[:, 5] + dv                # per unit of collateral value
    out = np.zeros(len(a))
    out = np.where(a == 1, np.log1p(f), out)
    out = np.where(a == 2, -np.log1p(-np.minimum(f, 0.999)), out)
    out = np.where(a == 3, -np.log1p(f * np.maximum(ltv - dv, 0) / dv), out)
    return np.where(a == 4, np.log1p(-np.minimum(f * np.maximum(1 - dv / np.maximum(ltv, 1e-9), 0), 0.999)), out)


def net_flows(r: dict, sizes: FlowSizes, rng) -> np.ndarray:
    z = r["z"].astype(float)
    dv = z[:, 4] / np.exp(z[:, 0]); ltv = z[:, 5] + dv
    f = sizes.draw(r["action"], r["debt_usd"], z[:, 0], rng)
    f = limit_flows(dv, ltv, f[:, 0], f[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(f[:, 1] <= -1, np.inf, np.log(np.maximum(1 + f[:, 0], 1e-6)) - np.log(np.maximum(1 + f[:, 1], 1e-6)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--actions", required=True)
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        r = load(os.path.join(a.actions, f"{protocol}_actions.npz"))
        days = r["days"]
        held = np.array([_held_out(str(u)) for u in r["users"]])[r["user"]]
        ok = ~crisis_mask(days)[r["day"]] & ~r["liquidated"]
        date = days[r["day"]]
        years = sorted({int(d[:4]) for d in days})[1:]
        res[protocol] = {"fits": {}}
        for y in years:
            m = ok & ~held & (date < f"{y}-01-01")
            if m.sum() < 1000:
                continue
            s = FlowSizes.fit(r["action"][m], r["debt_usd"][m], r["z"][m, 0], r["net_coll"][m], r["net_debt"][m],
                              r["closed"][m], {"protocol": protocol, "before": f"{y}-01-01"})
            s.save(os.path.join(a.out, f"sizes_{protocol}_before{y}.npz"))
            res[protocol]["fits"][str(y)] = s.meta
        s = FlowSizes.load(os.path.join(a.out, f"sizes_{protocol}_before{TEST_START[:4]}.npz"))
        m = ok & held & (date < TEST_START) & ~np.isnan(r["dlog"]) & (np.abs(r["z"][:, 0]) < 2.9)
        h = {k: r[k][m] for k in COLS}; h["debt_usd"] = r["debt_usd"][m]
        moves = {"real": r["dlog"][m], "single action": single_action(h), "net flows": net_flows(h, s, np.random.default_rng(0))}
        tab = []
        for k in (0, 1, 2, 3, 4):
            for lo in (0.0, 1e6):
                g = ((h["action"] == k) if k else np.ones(m.sum(), bool)) & (h["debt_usd"] >= lo)
                if g.sum() < 30:
                    continue
                tab.append({"action": NAMES[k] if k else "all", "debt_from": lo, "rows": int(g.sum()), "several_kinds": float((h["n_kinds"][g] > 1).mean()),
                            **{n: {"below_1.05": float((h["z"][g, 0] + v[g] < np.log(1.05)).mean()), "p10": float(np.quantile(v[g], 0.1))} for n, v in moves.items()}})
        res[protocol]["held_out_check"] = tab
    json.dump(res, open(os.path.join(a.out, "w2_sizes_real.json"), "w"), indent=1)
    L = ["# Sizes of borrower actions: net daily flows against the single recorded action", "",
         "Held-out addresses before 2022, outside crisis windows. Each cell gives the share of acting positions that end the day "
         "with a health factor under 1.05, then the 10% quantile of the change in log health factor net of prices.", ""]
    for p, v in res.items():
        L += [f"## {p}", "", "| Action | Debt from | Rows | Days with several kinds | Real | Single action (to v4) | Net flows (v6 groups and limit) |", "| --- |" + " --- |" * 6]
        for t in v["held_out_check"]:
            c = " | ".join(f"{100 * t[n]['below_1.05']:.1f}%, {t[n]['p10']:+.2f}" for n in ("real", "single action", "net flows"))
            L.append(f"| {t['action']} | ${t['debt_from']:,.0f} | {t['rows']} | {100 * t['several_kinds']:.0f}% | {c} |")
        L.append("")
    open(os.path.join(a.out, "w2_sizes_real.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
