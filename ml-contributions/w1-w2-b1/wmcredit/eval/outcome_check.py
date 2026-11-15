"""G1, the outcome check that gates RQ1: is the change in market outcomes
around a governance proposal larger than ordinary day-to-day movement?

Inputs are schema objects only (docs/data_schema.md), so the same calls run
on the synthetic world and on real data:
  - the aggregate series of section 3 (`baselines/common.aggregate_series`,
    or the same columns built from the replayed chain state), turned into
    daily outcome series by `daily_outcomes`
  - proposals as (id, execution step, optional announcement step), built from
    replay `param` events or from the RQ1 event CSV

For each proposal and outcome the statistic is the mean over the `post` days
after execution minus the mean over the `pre` days before it. Its null
distribution is the same statistic at placebo dates: every date whose whole
window, widened by a buffer, contains no proposal. The p-value is the placebo
rank of the absolute statistic (centred on the placebo median). A proposal is
tested on several outcomes with a Bonferroni correction, and proposals are
corrected together with Benjamini-Hochberg. The pass rule is fixed in the
protocol config before the data are seen.

This is a model-free check. It does not separate composition from behavior
(E1 does that, eval/intervention.py); it only says whether there is anything
to separate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .stats import benjamini_hochberg

G1_DEFAULTS = {"pre_days": 30, "post_days": 30, "buffer_days": 5, "alpha": 0.10, "bh_q": 0.10,
               "outcomes": ["borrow_growth", "liq_volume", "hf_q05", "utilization"],
               "pass_min_bh": 3, "pass_binomial_alpha": 0.05, "max_placebos": 200, "min_placebos": 19}


@dataclass
class Proposal:
    id: str
    day: int                               # execution day, index into the daily series
    announce_day: Optional[int] = None     # announcement day, if collected
    protocol: str = ""
    market: str = ""
    parameters: tuple = ()
    clean: bool = True


def daily_outcomes(y: np.ndarray, steps_per_day: int = 24) -> Dict[str, np.ndarray]:
    """Aggregate series y [T, 11] of the schema (log1p liquidated volume, log1p
    number of liquidations, return, utilization, log total debt, log total
    collateral value, three health-factor quantiles, DEX gap, log1p bad-debt
    increment) -> daily outcome series. Whole days only."""
    y = np.asarray(y, float)
    D = len(y) // steps_per_day
    yd = y[: D * steps_per_day].reshape(D, steps_per_day, -1)
    log_debt_end = yd[:, -1, 4]
    growth = np.diff(np.concatenate([[yd[0, 0, 4]], log_debt_end]))
    return {"liq_volume": np.expm1(np.maximum(yd[:, :, 0], 0)).sum(1),
            "n_liq": np.expm1(np.maximum(yd[:, :, 1], 0)).sum(1),
            "borrow_growth": growth,
            "utilization": yd[:, :, 3].mean(1),
            "hf_q05": yd[:, :, 6].mean(1), "hf_q25": yd[:, :, 7].mean(1), "hf_q50": yd[:, :, 8].mean(1),
            "bad_debt": np.expm1(np.maximum(yd[:, :, 10], 0)).sum(1)}


def proposals_from_param_events(events: Iterable[dict], t0: int, seconds_per_day: int = 86400) -> List[Proposal]:
    """Replay-schema `param` events -> proposals, one per transaction (or per
    (protocol, timestamp) when no `tx` is recorded)."""
    groups: Dict[str, List[dict]] = {}
    for e in events:
        if e.get("type") == "param":
            groups.setdefault(e.get("tx") or f"{e['protocol']}@{e['timestamp']}", []).append(e)
    out = []
    for key, evs in groups.items():
        e = evs[0]
        out.append(Proposal(str(key), int((int(e["timestamp"]) - t0) // seconds_per_day), None, e["protocol"],
                            str(e.get("asset") or e.get("symbol") or ""), tuple(sorted({x["parameter"] for x in evs}))))
    return sorted(out, key=lambda p: p.day)


def proposals_from_schedule(schedule, t0: int, protocol: Optional[str] = None, seconds_per_day: int = 86400,
                            clean_only: bool = True) -> List[Proposal]:
    """Proposals from `protocol.params.ParameterSchedule` (the RQ1 event CSV)."""
    groups: Dict[str, list] = {}
    for c in schedule.changes:
        if (protocol is None or c.protocol == protocol) and (c.clean or not clean_only):
            groups.setdefault(c.proposal or c.tx, []).append(c)
    out = [Proposal(str(k), int((v[0].timestamp - t0) // seconds_per_day), None, v[0].protocol, v[0].market,
                    tuple(sorted({c.parameter for c in v})), all(c.clean for c in v)) for k, v in groups.items()]
    return sorted(out, key=lambda p: p.day)


def window_effect(x: np.ndarray, day: int, pre: int, post: int) -> float:
    """mean of x over [day, day + post) minus mean over [day - pre, day)."""
    if day - pre < 0 or day + post > len(x):
        return float("nan")
    return float(x[day: day + post].mean() - x[day - pre: day].mean())


def placebo_days(T: int, proposal_days: Sequence[int], pre: int, post: int, buffer: int, max_placebos: int = 200) -> np.ndarray:
    """Days whose window [d - pre, d + post) stays at least `buffer` days away
    from every proposal's execution day, thinned evenly to `max_placebos`."""
    ok = np.ones(T, bool)
    ok[:pre] = False
    ok[max(T - post + 1, 0):] = False
    for e in proposal_days:
        ok[max(e - post - buffer + 1, 0): min(e + pre + buffer, T)] = False
    days = np.flatnonzero(ok)
    if len(days) > max_placebos:
        days = days[np.linspace(0, len(days) - 1, max_placebos).round().astype(int)]
    return days


def _rank_p(stat: float, null: np.ndarray) -> float:
    c = np.median(null)
    return float((1 + np.sum(np.abs(null - c) >= abs(stat - c))) / (len(null) + 1))


def outcome_check(outcomes: Dict[str, np.ndarray], proposals: Sequence[Proposal], cfg: Optional[dict] = None) -> dict:
    """Per-proposal effects against placebo noise, and the pass decision.

    Returns {"proposals": [...], "summary": {...}, "config": cfg}. Each
    proposal row holds, per outcome, the effect, the placebo standard
    deviation, their ratio and the placebo p-value, plus the Bonferroni p over
    outcomes and the BH decision. Proposals whose window leaves the series or
    overlaps another proposal's window are listed with a reason and not tested."""
    c = dict(G1_DEFAULTS); c.update(cfg or {})
    pre, post, buf = c["pre_days"], c["post_days"], c["buffer_days"]
    names = [o for o in c["outcomes"] if o in outcomes]
    if not names:
        raise ValueError(f"none of the configured outcomes {c['outcomes']} is in the series")
    T = len(outcomes[names[0]])
    days = [p.day for p in proposals]
    pl = placebo_days(T, days, pre, post, buf, c["max_placebos"])
    null = {o: np.array([window_effect(outcomes[o], int(d), pre, post) for d in pl]) for o in names}
    rows = []
    for p in proposals:
        row = {"id": p.id, "day": p.day, "protocol": p.protocol, "market": p.market, "parameters": list(p.parameters), "tested": False}
        others = [d for q, d in zip(proposals, days) if q is not p]
        if p.day - pre < 0 or p.day + post > T:
            row["reason"] = "window leaves the series"
        elif any(abs(d - p.day) < pre + post for d in others):
            row["reason"] = "window overlaps another proposal"
        elif len(pl) < c["min_placebos"]:
            row["reason"] = f"only {len(pl)} placebo dates (need {c['min_placebos']})"
        elif not p.clean:
            row["reason"] = "not a clean proposal"
        else:
            row["tested"] = True
            row["outcomes"] = {}
            for o in names:
                eff = window_effect(outcomes[o], p.day, pre, post)
                sd = float(null[o].std(ddof=1))
                row["outcomes"][o] = {"effect": eff, "noise_sd": sd, "effect_over_noise": (eff - float(np.median(null[o]))) / sd if sd > 0 else float("nan"),
                                      "p": _rank_p(eff, null[o])}
            row["p_bonferroni"] = float(min(1.0, len(names) * min(v["p"] for v in row["outcomes"].values())))
            if p.announce_day is not None and 0 < p.day - p.announce_day <= post and p.announce_day - pre >= 0:
                gap = p.day - p.announce_day
                row["anticipation"] = {}
                for o in names:
                    eff = window_effect(outcomes[o], p.announce_day, pre, gap)
                    nl = np.array([window_effect(outcomes[o], int(d), pre, gap) for d in pl])
                    row["anticipation"][o] = {"effect": eff, "p": _rank_p(eff, nl), "days": gap}
        rows.append(row)
    tested = [r for r in rows if r["tested"]]
    pv = np.array([r["p_bonferroni"] for r in tested])
    rej = benjamini_hochberg(pv, c["bh_q"]) if len(pv) else np.zeros(0, bool)
    for r, b in zip(tested, rej):
        r["bh_reject"] = bool(b)
    k = int((pv <= c["alpha"]).sum()) if len(pv) else 0
    if len(pv):
        from scipy.stats import binomtest
        binom_p = float(binomtest(k, len(pv), c["alpha"], alternative="greater").pvalue)
    else:
        binom_p = float("nan")
    min_p = len(names) / (len(pl) + 1) if len(pl) else float("nan")
    passed = bool(len(pv) and binom_p <= c["pass_binomial_alpha"] and int(rej.sum()) >= c["pass_min_bh"])
    summary = {"n_proposals": len(rows), "n_tested": len(tested), "n_placebo_dates": int(len(pl)),
               "smallest_attainable_p": float(min(1.0, min_p)) if len(pl) else float("nan"),
               "n_p_below_alpha": k, "binomial_p": binom_p, "n_bh_reject": int(rej.sum()) if len(pv) else 0,
               "median_abs_effect_over_noise": {o: float(np.median([abs(r["outcomes"][o]["effect_over_noise"]) for r in tested])) if tested else float("nan") for o in names},
               "passed": passed,
               "can_pass": bool(len(pl) and min_p <= c["alpha"]),
               "decision": ("effects are measurable above day-to-day noise" if passed else
                            "not shown: effects are not distinguishable from day-to-day noise under the fixed rule")}
    if len(pl) and min_p > c["alpha"]:
        summary["decision"] = (f"cannot be assessed: with {len(pl)} placebo dates and {len(names)} outcomes the smallest "
                               f"attainable p is {min_p:.3f}, above alpha {c['alpha']}")
    return {"proposals": rows, "summary": summary, "config": c}
