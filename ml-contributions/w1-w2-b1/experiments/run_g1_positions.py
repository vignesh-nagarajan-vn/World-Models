"""G1 on per-position outcomes: do clean Aave v2 risk-parameter changes move
positions more than ordinary days do?

    python experiments/run_g1_positions.py --window 7 --curve crisis [--panel DIR] [--out DIR]

Inputs:
  the daily position panel written by `run_w1_real_replay.py`
  (`results/g1_positions/aave_v2_daily_market.csv`, `aave_v2_daily_assets.csv.gz`)
  and the RQ1 event file `rq1-governance-events/out/risk_parameter_changes.csv`.

How this check came to its present form (2026-11-22). It is not a clean
pre-registration, and the result file says so too.
  1. The plan was written before any outcome was computed: the four outcomes
     of `outcome_check.G1_DEFAULTS`, read per asset, with the fixed rule.
  2. Looking at the panel's levels (not at any event) showed the 5% health-
     factor quantile pinned at zero by bad debt from 2023 on. Insolvent
     positions were taken out of the position statistics.
  3. An independent review then ran the check before the authors had set the
     window. It found that the rule passed, and that the pass came from one
     outcome alone: the health factor contains the liquidation threshold, so
     a threshold change moves it on the day by definition, with nobody acting
     (its jump followed the threshold ratio with a log correlation of 0.98).
     It also found the protocol-level form passing on two empty days.
  4. The third outcome was therefore replaced by its threshold-free form,
     collateral value over debt, and empty days are now refused.
So the choice of the third outcome was made knowing which choice passes. The
choice made is the one that does not count a definitional shift as a response,
and all three readings are computed and written side by side:
  collateral_ratio              cr_q05, the primary reading
  health_factor                 hf_q05 over solvent borrowers (step 2)
  health_factor_all_borrowers   hf_q05 over every borrower (step 1)

Settings that are the authors' and have no default: the window length
(`--window`, days either side) and whether the 2023-07-30 Curve exploit is a
crisis window (`--curve crisis|ordinary`). Everything else is the check of
`wmcredit/eval/outcome_check.py` with its defaults (buffer 5 days, alpha 0.10,
Benjamini-Hochberg q 0.10, pass rule: binomial p at most 0.05 and at least 3
rejections).

Events. The clean Aave v2 main-market proposals of the event file
(`clean_candidate` and `large_collateral_change`), 33 transactions. As in the
2026-11-19 pilot each is tested on one asset: the one with the largest
liquidation-threshold move, or the largest LTV move if no threshold moved.
With `--curve crisis`, events within 30 days of 2023-07-30 are not tested,
like the events near the four crises the event file already excludes.

Per-asset test (the pilot's unit). Daily series for the event's asset:
  borrow_growth   change in the log of the debt the asset backs (each
                  borrower's debt split over their collateral assets by value),
                  valued in US dollars at the oracle's ETH/USD price: most debt
                  is stablecoins, so in ETH its growth would be the ETH price
  liq_volume      tokens of the asset seized that day over the tokens posted
                  as collateral the day before
  position        the reading's position statistic among the borrowers who
                  post the asset: cr_q05, hf_q05 or hf_q05_all
  utilization     borrowed over supplied for the reserve
The statistic is the mean over the `window` days from the execution day minus
the mean over the `window` days before it (`outcome_check.window_effect`).
Its null is the same statistic at placebo days of the same asset: days at
least 30 days after listing whose windows, widened by the buffer, hold no
parameter change of any kind to that asset. An event is tested only if no
other change to the asset lies within two windows of it. The p-value is the
placebo rank, Bonferroni over the outcomes that have a value, then
Benjamini-Hochberg and the binomial count over events.

Protocol-level test (the form `outcome_check` was written for). `outcome_check`
itself on the whole-market series of the panel, with the same events, window
and readings. The series starts at the first day on which every outcome has a
value; a later day without one is an error, since `outcome_check` would turn
it into a significant result.

How hard the rule is to pass is reported with the result. A placebo rank has
a floor, the number of outcomes over the number of placebo days plus one, and
Benjamini-Hochberg needs the k-th smallest p under q k / m. `needed_at_floor`
is the smallest number of events that, all sitting at their floor, would pass.
It depends on the event and placebo counts only, not on any outcome.

Secondary, outside the pass rule: supply growth per asset, the pilot's
outcome, and the split of the per-asset results into wind-downs (threshold or
LTV set to 1% or less) and ordinary changes.

This is a model-free check of whether there is a response to explain. It makes
no causal claim and no statement about composition or behavior, which is E1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.outcome_check import G1_DEFAULTS, Proposal, _rank_p, outcome_check, placebo_days, window_effect  # noqa: E402
from wmcredit.eval.position_panel import market_outcomes  # noqa: E402
from wmcredit.eval.stats import benjamini_hochberg  # noqa: E402

CURVE_EXPLOIT = "2023-07-30"
CRISIS_HALF_WIDTH = 30                      # days either side, as in the event file's crisis windows
LISTING_GAP = 30                            # days after listing before an asset's series is used, as in the pilot
WINDDOWN_PCT = 1.0
PRIMARY = ("borrow_growth", "liq_volume", "position", "utilization")
# the panel column behind the `position` outcome, per reading; the first is the primary one
READINGS = {"collateral_ratio": "cr_q05", "health_factor": "hf_q05", "health_factor_all_borrowers": "hf_q05_all"}
READING_NOTES = {
    "collateral_ratio": "collateral value over debt, 5% quantile: no threshold in it, so it moves only when positions or prices do",
    "health_factor": "health factor of solvent borrowers, 5% quantile: contains the threshold, so a threshold change moves it by definition",
    "health_factor_all_borrowers": "health factor of every borrower, 5% quantile: the first specification; bad debt pins it near zero from 2023",
}


# ---- events ----------------------------------------------------------------------------------------
def load_events(csv_path: str, protocol: str = "aave_v2_main") -> tuple:
    """(primary events, every change of the protocol). One primary row per
    clean transaction: the largest threshold move, else the largest LTV move."""
    ch = pd.read_csv(csv_path)
    v2 = ch[ch.protocol == protocol].copy()
    v2["market"] = v2.market.str.lower()
    clean = v2[(v2.clean_candidate == 1) & (v2.large_collateral_change == 1)].copy()
    clean["absd"] = clean.delta_pp.abs()
    clean["is_lt"] = clean.param_class == "liquidation_threshold"
    prim = clean.sort_values(["is_lt", "absd", "log_index"], ascending=[False, False, True]).groupby("tx").head(1).sort_values("timestamp")
    return prim.reset_index(drop=True), v2


# ---- series ----------------------------------------------------------------------------------------
def asset_series(assets: pd.DataFrame, symbol: str, dates: List[str], eth_usd: Optional[np.ndarray] = None,
                 position: str = "cr_q05") -> Optional[Dict[str, np.ndarray]]:
    """Daily outcome series of one reserve on the calendar `dates`; days before
    its listing are NaN. `eth_usd` is the day's ETH price, to value the debt in
    dollars; without it the debt stays in ETH. `position` names the panel
    column behind the `position` outcome."""
    a = assets[assets.asset == symbol]
    if a.empty:
        return None
    a = a.set_index("date").reindex(dates)
    f = lambda c: a[c].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        debt = f("debt_backed_eth") * (1.0 if eth_usd is None else np.asarray(eth_usd, float))
        log_debt = np.log(np.where(debt > 0, debt, np.nan))
        supplied = f("supplied")
        log_sup = np.log(np.where(supplied > 0, supplied, np.nan))
        in_use_before = np.concatenate([[np.nan], f("collateral_in_use")[:-1]])
        liq = np.where(in_use_before > 0, f("liq_collateral") / in_use_before, np.where(f("liq_collateral") > 0, np.nan, 0.0))
        liq = np.where(np.isfinite(supplied), liq, np.nan)
        util = np.where(supplied > 0, (f("borrowed_variable") + f("borrowed_stable")) / supplied, np.nan)
    return {"borrow_growth": np.concatenate([[np.nan], np.diff(log_debt)]), "liq_volume": liq, "position": f(position), "utilization": util,
            "supply_growth": np.concatenate([[np.nan], np.diff(log_sup)]), "listed": np.isfinite(supplied)}


def placebo_days_for(series: Dict[str, np.ndarray], change_days: List[int], cfg: dict) -> np.ndarray:
    """Placebo days of one asset: days whose windows, widened by the buffer,
    hold no change to the asset and start at least `LISTING_GAP` days after
    its listing, thinned evenly to `max_placebos`."""
    pre, post, buf = cfg["pre_days"], cfg["post_days"], cfg["buffer_days"]
    T = len(series["listed"])
    listed = np.flatnonzero(series["listed"])
    if len(listed) == 0:
        return np.zeros(0, int)
    first_ok = int(listed[0]) + LISTING_GAP
    pl = placebo_days(T, change_days, pre, post, buf, max_placebos=T)
    pl = pl[pl - pre >= first_ok]
    if len(pl) > cfg["max_placebos"]:
        pl = pl[np.linspace(0, len(pl) - 1, cfg["max_placebos"]).round().astype(int)]
    return pl


def test_event(series: Dict[str, np.ndarray], day: int, change_days: List[int], cfg: dict, names=PRIMARY) -> dict:
    """One event on one asset's series. `change_days` are the days of every
    parameter change to the asset, this event's day included."""
    pre, post = cfg["pre_days"], cfg["post_days"]
    T = len(series["listed"])
    listed = np.flatnonzero(series["listed"])
    row: dict = {"tested": False}
    if len(listed) == 0:
        row["reason"] = "no series for the asset"
        return row
    first_ok = int(listed[0]) + LISTING_GAP
    others = [d for d in change_days if d != day]
    if day - pre < first_ok or day + post > T:
        row["reason"] = "window leaves the series"
        return row
    if any(abs(d - day) < pre + post for d in others):
        row["reason"] = "window overlaps another change to the asset"
        return row
    pl = placebo_days_for(series, change_days, cfg)
    out = {}
    for o in list(names) + ["supply_growth"]:
        eff = window_effect(series[o], day, pre, post)
        null = np.array([window_effect(series[o], int(d), pre, post) for d in pl])
        null = null[np.isfinite(null)]
        if not np.isfinite(eff) or len(null) < cfg["min_placebos"]:
            continue
        sd = float(null.std(ddof=1))
        out[o] = {"effect": eff, "noise_sd": sd, "effect_over_noise": (eff - float(np.median(null))) / sd if sd > 0 else float("nan"),
                  "p": _rank_p(eff, null), "placebos": int(len(null))}
    primary = [o for o in names if o in out]
    if not primary:
        row["reason"] = f"no outcome with a value and {cfg['min_placebos']} placebo days"
        return row
    row.update(tested=True, outcomes=out, n_outcomes=len(primary),
               p_bonferroni=float(min(1.0, len(primary) * min(out[o]["p"] for o in primary))),
               smallest_attainable_p=float(min(1.0, len(primary) / (min(out[o]["placebos"] for o in primary) + 1))))
    return row


def needed_at_floor(floors: List[float], cfg: dict) -> Optional[int]:
    """The smallest number of events that would pass the rule if each sat at
    its smallest attainable p and every other event had p = 1. None when no
    number does. It measures how demanding the rule is for this set of
    events, from the event and placebo counts alone."""
    from scipy.stats import binomtest
    floors = sorted(floors)
    m = len(floors)
    for k in range(max(cfg["pass_min_bh"], 1), m + 1):
        pv = np.array(floors[:k] + [1.0] * (m - k))
        if int(benjamini_hochberg(pv, cfg["bh_q"]).sum()) >= cfg["pass_min_bh"] and \
                binomtest(int((pv <= cfg["alpha"]).sum()), m, cfg["alpha"], alternative="greater").pvalue <= cfg["pass_binomial_alpha"]:
            return k
    return None


def pooled(rows: List[dict], cfg: dict) -> dict:
    """The decision of `outcome_check`, over events tested on different series."""
    tested = [r for r in rows if r.get("tested")]
    pv = np.array([r["p_bonferroni"] for r in tested])
    rej = benjamini_hochberg(pv, cfg["bh_q"]) if len(pv) else np.zeros(0, bool)
    for r, b in zip(tested, rej):
        r["bh_reject"] = bool(b)
    k = int((pv <= cfg["alpha"]).sum()) if len(pv) else 0
    if len(pv):
        from scipy.stats import binomtest
        binom_p = float(binomtest(k, len(pv), cfg["alpha"], alternative="greater").pvalue)
    else:
        binom_p = float("nan")
    passed = bool(len(pv) and binom_p <= cfg["pass_binomial_alpha"] and int(rej.sum()) >= cfg["pass_min_bh"])
    needed = needed_at_floor([r["smallest_attainable_p"] for r in tested], cfg)
    med = {}
    for o in list(PRIMARY) + ["supply_growth"]:
        v = [abs(r["outcomes"][o]["effect_over_noise"]) for r in tested if o in r["outcomes"] and np.isfinite(r["outcomes"][o]["effect_over_noise"])]
        med[o] = {"events": len(v), "median_abs_effect_over_noise": float(np.median(v)) if v else None,
                  "p_below_alpha": int(sum(r["outcomes"][o]["p"] <= cfg["alpha"] for r in tested if o in r["outcomes"]))}
    decision = ("effects are measurable above day-to-day noise" if passed else
                "not shown: effects are not distinguishable from day-to-day noise under the fixed rule")
    if len(pv) < cfg["pass_min_bh"]:
        decision = f"cannot be assessed: {len(pv)} events are testable and the rule needs {cfg['pass_min_bh']} rejections"
    elif needed is None:
        decision = "cannot be assessed: the placebo ranks are too coarse for the rule to be met by any outcome"
    return {"n_events": len(rows), "n_tested": len(tested), "n_p_below_alpha": k, "binomial_p": binom_p,
            "n_bh_reject": int(rej.sum()) if len(pv) else 0, "passed": passed, "can_pass": needed is not None, "needed_at_floor": needed,
            "by_outcome": med, "decision": decision}


def protocol_level(market: pd.DataFrame, proposals: List[Proposal], cfg: dict, position: str) -> dict:
    """`outcome_check` on the whole-market series, with `position` as the
    third outcome. Days before the first one on which every outcome has a
    value are cut off; a later day without a value is refused."""
    series = market_outcomes(market)
    if position not in series:
        raise ValueError(f"the market panel has no column {position}")
    out = {"borrow_growth": series["borrow_growth"], "liq_volume": series["liq_volume"], "hf_q05": series[position],
           "utilization": series["utilization"]}
    finite = np.all([np.isfinite(v) for v in out.values()], axis=0)
    if not finite.any():
        raise ValueError("no day has a value for every market outcome")
    start = int(np.argmax(finite))
    if not finite[start:].all():
        bad = np.flatnonzero(~finite[start:])[:5] + start
        raise ValueError(f"market outcomes are missing on days {[series['dates'][i] for i in bad]}; outcome_check would read them as effects")
    out = {k: v[start:] for k, v in out.items()}
    moved = [Proposal(p.id, p.day - start, p.announce_day, p.protocol, p.market, p.parameters, p.clean) for p in proposals if p.day >= start]
    res = outcome_check(out, moved, cfg)
    res["first_day"] = series["dates"][start]
    return res


# ---- the run ---------------------------------------------------------------------------------------
def run(panel_dir: str, events_csv: str, window: int, curve_is_crisis: bool) -> dict:
    cfg = dict(G1_DEFAULTS, pre_days=window, post_days=window)
    market = pd.read_csv(os.path.join(panel_dir, "aave_v2_daily_market.csv"))
    assets = pd.read_csv(os.path.join(panel_dir, "aave_v2_daily_assets.csv.gz"))
    dates = market.date.tolist()
    index = {d: i for i, d in enumerate(dates)}
    full = pd.date_range(dates[0], dates[-1], freq="D").strftime("%Y-%m-%d").tolist()
    if full != dates:
        raise ValueError("the market panel is not one row per calendar day")
    spec = d1_spec.build()
    symbol_of = {r.underlying: r.symbol for r in spec.aave_reserves}
    eth_usd = market.eth_usd.to_numpy(float)
    prim, v2 = load_events(events_csv)
    curve = index.get(CURVE_EXPLOIT)

    def day_of(ts: int) -> Optional[int]:
        return index.get(pd.Timestamp(int(ts), unit="s").strftime("%Y-%m-%d"))

    readings = {}
    for name, column in READINGS.items():
        rows, cache = [], {}
        props = []
        for _, ev in prim.iterrows():
            sym = symbol_of.get(ev.market, ev.symbol)
            d = day_of(ev.timestamp)
            near = bool(d is not None and curve is not None and abs(d - curve) <= CRISIS_HALF_WIDTH)
            row = {"date": ev.date, "tx": ev.tx, "proposal": None if pd.isna(ev.proposal_label) else str(ev.proposal_label), "asset": sym,
                   "parameter": ev.param_class, "old_pct": float(ev.old_pct), "new_pct": float(ev.new_pct), "delta_pp": float(ev.delta_pp),
                   "wind_down": bool(ev.new_pct <= WINDDOWN_PCT), "near_curve_exploit": near}
            if d is None:
                row.update(tested=False, reason="outside the panel")
            elif curve_is_crisis and near:
                row.update(tested=False, reason="within 30 days of the Curve exploit")
            else:
                if sym not in cache:
                    cache[sym] = asset_series(assets, sym, dates, eth_usd, column)
                if cache[sym] is None:
                    row.update(tested=False, reason="no series for the asset")
                else:
                    changes = sorted({x for x in (day_of(t) for t in v2[v2.market == ev.market].timestamp) if x is not None})
                    row.update(test_event(cache[sym], d, changes, cfg))
            rows.append(row)
            if d is not None:
                props.append(Proposal(ev.tx, d, None, "aave_v2", sym, (ev.param_class,), clean=not (curve_is_crisis and near)))
        tested = [r for r in rows if r.get("tested")]
        split = {k: pooled([dict(r) for r in tested if r["wind_down"] == flag], cfg) for k, flag in (("wind_downs", True), ("ordinary_changes", False))}
        readings[name] = {"position_column": column, "note": READING_NOTES[name],
                          "per_asset": {"summary": pooled(rows, cfg), "split": split, "events": rows},
                          "protocol_level": protocol_level(market, props, cfg, column)}
    return {"settings": {"window_days": window, "curve_exploit_is_crisis": curve_is_crisis, "config": cfg,
                         "panel_first_day": dates[0], "panel_last_day": dates[-1], "events": len(prim)},
            "history": "The third outcome was fixed after an independent review had run the first specification and found that its pass came "
                       "from the health factor's definitional shift alone. All three readings are reported; collateral_ratio is the primary one.",
            "primary_reading": "collateral_ratio", "readings": readings}


def _md(res: dict) -> str:
    s = res["settings"]
    L = s["window_days"]
    lines = [f"# G1 on per-position outcomes, Aave v2: {L}-day windows, Curve exploit {'a crisis window' if s['curve_exploit_is_crisis'] else 'an ordinary period'}", "",
             "Generated by `experiments/run_g1_positions.py`. That file's docstring gives the plan and how it changed.", "",
             f"Panel: {s['panel_first_day']} to {s['panel_last_day']}. Events: {s['events']} clean Aave v2 proposals, one asset each.", "",
             "**This is not a clean pre-registration.** " + res["history"], "",
             "## The three readings of the position outcome", "",
             "| Reading | Per asset: tested | p at most alpha | BH rejections | Rule | Protocol level: tested | BH rejections | Rule |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    verdict = lambda sm: "passes" if sm["passed"] else ("cannot be assessed" if sm["decision"].startswith("cannot") else "does not pass")
    for name, r in res["readings"].items():
        a, p = r["per_asset"]["summary"], r["protocol_level"]["summary"]
        mark = " (primary)" if name == res["primary_reading"] else ""
        lines.append(f"| {name.replace('_', ' ')}{mark} | {a['n_tested']} of {a['n_events']} | {a['n_p_below_alpha']} | {a['n_bh_reject']} | {verdict(a)} | "
                     f"{p['n_tested']} of {p['n_proposals']} | {p['n_bh_reject']} | {verdict(p)} |")
    lines.append("")
    for name, r in res["readings"].items():
        lines.append(f"- **{name.replace('_', ' ')}.** {r['note'][0].upper() + r['note'][1:]}.")
    prim = res["readings"][res["primary_reading"]]
    pa, sm = prim["per_asset"], prim["per_asset"]["summary"]
    lines += ["", "## Primary reading, per asset", "",
              f"- Tested: {sm['n_tested']} of {sm['n_events']} events.",
              f"- Bonferroni p at most {s['config']['alpha']}: {sm['n_p_below_alpha']} events (binomial p {sm['binomial_p']:.4g}).",
              f"- Benjamini-Hochberg rejections at q {s['config']['bh_q']}: {sm['n_bh_reject']}.",
              f"- Events that would have to sit at the floor of their placebo rank for the rule to pass: {sm['needed_at_floor'] if sm['needed_at_floor'] is not None else 'no number suffices'}.",
              f"- Decision under the fixed rule: **{sm['decision']}**.", "",
              "| Outcome | Events | Median absolute effect over noise | p at most alpha |", "| --- | --- | --- | --- |"]
    for o, v in sm["by_outcome"].items():
        m = "n/a" if v["median_abs_effect_over_noise"] is None else f"{v['median_abs_effect_over_noise']:.2f}"
        label = {"position": "position (cr_q05)", "supply_growth": "supply_growth (secondary)"}.get(o, o)
        lines.append(f"| {label} | {v['events']} | {m} | {v['p_below_alpha']} |")
    lines += ["", "| Subset | Tested | p at most alpha | BH rejections |", "| --- | --- | --- | --- |"]
    for name, v in pa["split"].items():
        lines.append(f"| {name.replace('_', ' ')} | {v['n_tested']} | {v['n_p_below_alpha']} | {v['n_bh_reject']} |")
    other = res["readings"]["health_factor"]["per_asset"]["events"]
    lines += ["", "Effect over noise per event. The last column is the health factor's, which the primary reading leaves out.", "",
              "| Date | Asset | Change | Tested | Bonferroni p | BH | Borrow growth | Liquidations | Collateral ratio | Utilization | Health factor |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r, h in zip(pa["events"], other):
        chg = f"{r['parameter'].replace('liquidation_threshold', 'LT').replace('ltv', 'LTV')} {r['old_pct']:g} to {r['new_pct']:g}"
        if r.get("tested"):
            eo = " | ".join("n/a" if o not in r["outcomes"] or not np.isfinite(r["outcomes"][o]["effect_over_noise"])
                            else f"{r['outcomes'][o]['effect_over_noise']:+.2f}" for o in PRIMARY)
            hf = h["outcomes"]["position"]["effect_over_noise"] if h.get("tested") and "position" in h["outcomes"] else None
            lines.append(f"| {r['date']} | {r['asset']} | {chg} | yes | {r['p_bonferroni']:.3f} | {'yes' if r.get('bh_reject') else 'no'} | {eo} | "
                         f"{'n/a' if hf is None or not np.isfinite(hf) else format(hf, '+.2f')} |")
        else:
            lines.append(f"| {r['date']} | {r['asset']} | {chg} | no: {r['reason']} | | | | | | | |")
    pl = prim["protocol_level"]["summary"]
    lines += ["", "## Primary reading, protocol level", "",
              f"- Series from {prim['protocol_level']['first_day']}. Tested: {pl['n_tested']} of {pl['n_proposals']} proposals, against {pl['n_placebo_dates']} placebo dates.",
              f"- Bonferroni p at most alpha: {pl['n_p_below_alpha']}; Benjamini-Hochberg rejections: {pl['n_bh_reject']}.",
              f"- Decision under the fixed rule: **{pl['decision']}**.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--window", type=int, required=True, help="days either side of the execution day (the authors' choice: 7 or 30)")
    ap.add_argument("--curve", choices=("crisis", "ordinary"), required=True, help="whether the 2023-07-30 Curve exploit is a crisis window")
    ap.add_argument("--panel", default=os.path.join(HERE, "results", "g1_positions"))
    ap.add_argument("--events", default=os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.panel, a.events, a.window, a.curve == "crisis")
    out = a.out or os.path.join(a.panel, f"g1_window{a.window}_curve_{a.curve}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "g1_result.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        fh.write("\n")
    with open(os.path.join(out, "g1_result.md"), "w") as fh:
        fh.write(_md(res))
    for name, r in res["readings"].items():
        sm, pl = r["per_asset"]["summary"], r["protocol_level"]["summary"]
        print(f"{name}: per asset {sm['n_tested']} tested, {sm['n_bh_reject']} BH rejections, {sm['decision']} | protocol level {pl['n_tested']} tested, "
              f"{pl['n_bh_reject']} BH rejections")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
