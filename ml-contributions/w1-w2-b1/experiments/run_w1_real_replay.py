"""W1 on real mainnet history: rebuild Aave v2 and Compound v2 from the D1 extract
and check the exact engines against every liquidation the chain recorded.

    python experiments/run_w1_real_replay.py --logs <extract folder> [--end 2024-12-31] [--out experiments/results/w1_real]

`--logs` is the folder written by `ml-contributions/d1-data-pipeline/scripts/aws_extract.py`.
The run needs no network. It reads the extract five times:

  Aave v2, pass 1   replays the main market and learns, from the liquidations
                    themselves, which Chainlink aggregator each feed with
                    several live aggregators was read from
                    (`aave_chain.AaveOracleFeed`).
  Aave v2, held out two replays that each learn that timeline on every other
                    7,200-block span and judge the liquidations of the spans
                    between, with no search: the reconstruction's price,
                    predicted from other days' evidence, against the chain.
  Aave v2, pass 2   replays with the whole timeline. It also writes the daily
                    position panel that G1 reads (`eval/position_panel.py`).
  Compound v2       replays every market from the Unitroller's first block.

Outputs, in `--out`:
  aave_v2_summary.json, compound_v2_summary.json     counts for every check, by year, market and oracle generation
  aave_v2_liquidations.csv.gz                        one row per LiquidationCall, with the verdict
  compound_v2_liquidations.csv.gz                    one row per LiquidateBorrow, with the verdict
  aave_v2_feed_timeline.json                         the aggregator timeline of pass 1
  chain_values.json                                  the three open chain values of docs/W1_protocol_layer.md
  w1_real.md                                         every table above, rendered from the JSON files
and in `--panel-out` (default: `../g1_positions` next to `--out`):
  aave_v2_daily_market.csv, aave_v2_daily_assets.csv.gz
  panel_vs_defillama.json                            the panel's tokens borrowed and supplied against the saved outside series

`--render-only` runs no replay. It redoes the outside comparison and
`w1_real.md` from the files a finished run saved.

Every number here is measured on real chain data. A liquidation counts as
matched only if the engine's whole validation passes and the repaid and seized
amounts equal the engine's to the smallest unit. For Aave three such counts
are written, from the weakest claim to the strongest: matched under some
choice of live aggregators, matched under the reconstruction's own choice with
the whole timeline, and matched under its own choice with the timeline learned
on other spans. If the saved DefiLlama series is in the repository, the
panel's per-asset totals are also compared with it.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.data.abi import topic0  # noqa: E402
from wmcredit.eval.position_panel import ASSET_COLUMNS, FLOW_COLUMNS, MARKET_COLUMNS, PositionPanel  # noqa: E402
from wmcredit.protocol import aave_chain as C  # noqa: E402
from wmcredit.protocol import compound_chain as K  # noqa: E402
from wmcredit.protocol.compound_v2 import WhitePaperModel2019  # noqa: E402

T_MARKET_BORROW_RATE = topic0("MarketBorrowRateSet(address,uint256)")
BLOCKS_PER_YEAR_CANDIDATES = (2_102_400, 2_628_000)          # 15-second blocks, and 12-second blocks after the Merge


def _year(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y")


def _date(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")


def _write_rows(path: str, rows: List[dict], columns: List[str]) -> None:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def timeline_runs(evidence: Dict[str, list]) -> Dict[str, List[dict]]:
    """Evidence points per feed proxy, merged into runs of one aggregator."""
    out = {}
    for reader, pts in sorted(evidence.items()):
        runs: List[dict] = []
        for block, agg in sorted(pts):
            if runs and runs[-1]["aggregator"] == agg:
                runs[-1]["last_block"] = block
                runs[-1]["liquidations"] += 1
            else:
                runs.append({"first_block": block, "last_block": block, "aggregator": agg, "liquidations": 1})
        out[reader] = runs
    return out


def timeline_from_runs(runs: Dict[str, List[dict]]) -> Dict[str, list]:
    """The timeline `AaveOracleFeed` takes, from a saved `aave_v2_feed_timeline.json`."""
    return {reader: sorted({(r["first_block"], r["aggregator"]) for r in rs} | {(r["last_block"], r["aggregator"]) for r in rs})
            for reader, rs in runs.items()}


# ---- Aave v2 ---------------------------------------------------------------------------------------
AAVE_COLUMNS = ["block", "date", "tx", "log_index", "user", "liquidator", "collateral", "debt", "debt_to_cover", "collateral_amount",
                "receive_atoken", "status", "matched", "matched_first_choice", "matched_held_out", "eligible", "eligible_under", "close_factor_ok",
                "amount_match", "choices_tried", "choices_matching", "eligibility_differs", "health_factor", "expected_debt", "expected_collateral",
                "capped", "adapter", "price_origin", "user_collaterals", "user_debts", "note"]
SPAN = 7_200               # blocks, about a day: the timeline is learned on every other span and judged on the ones between


def _aave_state(spec, timeline=None):
    core = spec.aave_core
    sym = {r.symbol: r for r in spec.aave_reserves}
    state = C.AaveChainState(spec.aave_reserves, core["POOL"], core["POOL_CONFIGURATOR"], core["ORACLE"], steth=sym["stETH"].underlying,
                             unsupported=[sym["AMPL"].underlying], timeline=timeline)
    addrs = set(core.values()) | set(state.token) | {C.SUSHI, C.SUSHI_BAR}
    return state, addrs


def split_evidence(evidence: Dict[str, list], parity: int) -> Dict[str, list]:
    """The evidence points that fall in the spans of one parity. Feeds left with none are dropped."""
    out = {r: [(b, g) for b, g in pts if (b // SPAN) % 2 == parity] for r, pts in evidence.items()}
    return {r: pts for r, pts in out.items() if pts}


def held_out_verdicts(logs: str, start: str, end: Optional[str], spec, evidence: Dict[str, list], log=print) -> Dict[tuple, bool]:
    """For every checked liquidation: does the reconstruction's own choice of aggregators reproduce it when the
    timeline was learned only on the spans of the other parity? Keyed by (block, log index)."""
    out: Dict[tuple, bool] = {}
    for parity in (0, 1):
        t = time.time()
        state, addrs = _aave_state(spec, timeline=split_evidence(evidence, parity))
        rep = C.replay(aws_logs.iter_rows(logs, start, end, addresses=addrs, topic0=C.ORACLE_TOPICS), state)
        n = 0
        for l in rep.liquidations:
            if l.status == "checked" and (l.block // SPAN) % 2 != parity:
                out[(l.block, l.log_index)] = bool(l.first_choice_ok)
                n += 1
        log(f"aave held out, timeline from {'even' if parity == 0 else 'odd'} spans: {n} liquidations judged, {time.time() - t:.0f} s")
    return out


def _aave_tables(rep: C.ChainReport, held: Optional[Dict[tuple, bool]] = None) -> dict:
    L = rep.liquidations
    held = held or {}
    by_year: Dict[str, Counter] = defaultdict(Counter)
    by_asset: Dict[str, Counter] = defaultdict(Counter)
    for l in L:
        y = by_year[_year(l.timestamp)]
        y["liquidations"] += 1
        y[l.status] += 1
        y["matched"] += l.status == "checked" and l.ok
        y["matched_first_choice"] += l.status == "checked" and bool(l.first_choice_ok)
        y["matched_held_out"] += l.status == "checked" and held.get((l.block, l.log_index), False)
        for role, a in (("as_collateral", l.collateral), ("as_debt", l.debt)):
            by_asset[a][role] += 1
            by_asset[a][role + "_checked"] += l.status == "checked"
            by_asset[a][role + "_matched"] += l.status == "checked" and l.ok
    adapters: Dict[str, Counter] = defaultdict(Counter)
    for l in L:
        for a in (l.adapter.split(",") if l.adapter else []):
            adapters[a]["liquidations"] += 1
            adapters[a]["checked"] += l.status == "checked"
            adapters[a]["matched"] += l.status == "checked" and l.ok
    return {"by_year": {y: dict(c) for y, c in sorted(by_year.items())},
            "by_asset": {a: dict(c) for a, c in sorted(by_asset.items())},
            "adapter_priced": {a: dict(c) for a, c in sorted(adapters.items())},
            "adapter_priced_liquidations": {"liquidations": sum(1 for l in L if l.adapter), "checked": sum(1 for l in L if l.adapter and l.status == "checked"),
                                            "matched": sum(1 for l in L if l.adapter and l.status == "checked" and l.ok)},
            "not_checked": [{"status": s, "note": n, "liquidations": k}
                            for (s, n), k in Counter((l.status, l.note) for l in L if l.status != "checked").most_common(40)],
            "failed": [dict(asdict(l), collaterals=list(l.collaterals), debts=list(l.debts)) for l in L if l.status == "checked" and not l.ok][:200],
            "matched_only_with_other_assets_feeds": [{"block": l.block, "tx": l.tx, "collateral": l.collateral, "debt": l.debt,
                                                      "health_factor": l.health_factor, "user_collaterals": list(l.collaterals),
                                                      "user_debts": list(l.debts)}
                                                     for l in L if l.status == "checked" and l.eligible_under == "other assets"][:200]}


def run_aave(logs: str, start: str, end: Optional[str], out: str, panel_out: Optional[str], panel_start: Optional[str], log=print) -> dict:
    spec = d1_spec.build()
    t = time.time()
    state, addrs = _aave_state(spec)
    r1 = C.replay(aws_logs.iter_rows(logs, start, end, addresses=addrs, topic0=C.ORACLE_TOPICS), state)
    s1 = r1.summary()
    log(f"aave pass 1: {s1['liquidations']} liquidations, {s1['all_ok']} of {s1['checked']} checked matched, {time.time() - t:.0f} s")
    runs = timeline_runs(r1.feed_evidence)
    _write_json(os.path.join(out, "aave_v2_feed_timeline.json"),
                {"what": "Which aggregator each Chainlink feed proxy was read from, learned in pass 1: at a liquidation where a feed had "
                         "several live aggregators, the one whose answer reproduces the seized amount to the wei. "
                         "run_w1_real_replay.timeline_from_runs turns this file back into the timeline AaveOracleFeed takes.",
                 "feeds": runs})
    held = held_out_verdicts(logs, start, end, spec, r1.feed_evidence, log)
    t2 = time.time()
    state, addrs = _aave_state(spec, timeline=timeline_from_runs(runs))
    panel = PositionPanel(state, start=panel_start) if panel_out else None
    r2 = C.replay(aws_logs.iter_rows(logs, start, end, addresses=addrs, topic0=C.ORACLE_TOPICS), state,
                  on_block_time=panel.on_block_time if panel else None)
    if panel:
        panel.finish()
    s2 = r2.summary()
    n_held = sum(held.get((l.block, l.log_index), False) for l in r2.liquidations if l.status == "checked")
    # the liquidations where the logs leave a choice at all: some feed of the liquidated pair had several live aggregators
    open_ = [l for l in r2.liquidations if l.status == "checked" and l.assignments > 1]
    with_choice = {"liquidations": len(open_), "matched_under_some_choice": sum(l.ok for l in open_),
                   "matched_first_choice": sum(bool(l.first_choice_ok) for l in open_),
                   "matched_held_out": sum(held.get((l.block, l.log_index), False) for l in open_)}
    log(f"aave pass 2: {s2['all_ok']} of {s2['checked']} checked matched under some choice, {s2['first_choice_ok']} under the reconstruction's own, "
        f"{n_held} held out; {s2['no_price']} unpriced, {s2['unsupported']} unsupported, {time.time() - t2:.0f} s")
    rows = []
    for l in r2.liquidations:
        rows.append({"block": l.block, "date": _date(l.timestamp), "tx": l.tx, "log_index": l.log_index, "user": l.user, "liquidator": l.liquidator,
                     "collateral": l.collateral, "debt": l.debt, "debt_to_cover": l.debt_to_cover, "collateral_amount": l.collateral_amount,
                     "receive_atoken": int(l.receive_atoken), "status": l.status, "matched": int(l.status == "checked" and l.ok),
                     "matched_first_choice": "" if l.first_choice_ok is None else int(l.first_choice_ok),
                     "matched_held_out": "" if l.status != "checked" else int(held.get((l.block, l.log_index), False)),
                     "eligible": l.eligible, "eligible_under": l.eligible_under, "close_factor_ok": l.close_factor_ok, "amount_match": l.amount_match,
                     "choices_tried": l.assignments, "choices_matching": l.matching, "eligibility_differs": int(l.eligibility_differs),
                     "health_factor": "" if l.health_factor is None else f"{l.health_factor:.9f}", "expected_debt": l.expected_debt,
                     "expected_collateral": l.expected_collateral, "capped": l.capped, "adapter": l.adapter, "price_origin": l.price_origin,
                     "user_collaterals": "|".join(l.collaterals), "user_debts": "|".join(l.debts), "note": l.note})
    _write_rows(os.path.join(out, "aave_v2_liquidations.csv.gz"), rows, AAVE_COLUMNS)
    oracle = state.oracle
    summary = {
        "protocol": "Aave v2, Ethereum main market", "extract": logs_provenance(logs, start, end),
        "first_block": s2["first_block"], "last_block": s2["last_block"], "logs_replayed": s2["logs"],
        "result": {**{k: s2[k] for k in ("liquidations", "checked", "no_price", "unsupported", "eligible", "close_factor_ok", "amount_match",
                                         "all_ok", "match_rate", "first_choice_ok", "ok_under", "several_choices", "several_matching",
                                         "eligibility_differs")},
                   "held_out_ok": n_held, "held_out_span_blocks": SPAN, "with_several_choices": with_choice},
        "state_checks": {k: s2[k] for k in ("index_checks", "index_mismatches", "index_skipped", "stable_checks", "stable_mismatches",
                                            "stable_supply_checks", "stable_supply_mismatches", "balance_errors")},
        "balance_errors_by_asset": dict(r2.balance_error_assets),
        "events_by_kind": s2["by_kind"],
        "pass_1_without_timeline": {k: s1[k] for k in ("checked", "amount_match", "all_ok", "match_rate", "first_choice_ok", "ok_under")},
        "feed_timeline": {"feeds_with_evidence": len(runs), "evidence_points": sum(len(v) for v in r1.feed_evidence.values()),
                          "aggregator_switches": sum(max(len(v) - 1, 0) for v in runs.values())},
        "price_adapters": {src: dict(a, asset=[state.symbol.get(x, x) for x, s_ in oracle.sources.items() if s_ == src] or
                                     [state.symbol.get(x, x) for b, x, s_ in oracle.source_changes if s_ == src][:1])
                           for src, a in oracle.adapters.items()},
        "price_source_changes": [{"block": b, "asset": state.symbol.get(a, a), "source": s_} for b, a, s_ in oracle.source_changes],
        **_aave_tables(r2, held),
        "seconds": round(time.time() - t, 1),
    }
    _write_json(os.path.join(out, "aave_v2_summary.json"), summary)
    if panel:
        os.makedirs(panel_out, exist_ok=True)
        market = [r for r in panel.rows if r["asset"] == "ALL"]
        assets = [r for r in panel.rows if r["asset"] != "ALL"]
        _write_rows(os.path.join(panel_out, "aave_v2_daily_market.csv"), [_fmt(r) for r in market], MARKET_COLUMNS + FLOW_COLUMNS)
        _write_rows(os.path.join(panel_out, "aave_v2_daily_assets.csv.gz"), [_fmt(r) for r in assets], ASSET_COLUMNS + FLOW_COLUMNS)
        log(f"panel: {len(market)} days, {len(assets)} asset-days")
    return summary


def _fmt(row: dict) -> dict:
    return {k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()}


# ---- the panel against DefiLlama's daily totals -----------------------------------------------------
LLAMA_ALIAS = {"xSUSHI": "XSUSHI", "ONE_INCH": "1INCH", "KNC": "KNCL", "renFIL": "RENFIL", "stETH": "STETH", "sUSD": "SUSD"}
# reserves the AMM market of Aave v2 also lists; DefiLlama's Ethereum series adds the two markets together
ALSO_IN_AMM_MARKET = ("WETH", "WBTC", "USDC", "USDT", "DAI")
NOT_COMPARABLE = ("AMPL",)                  # the chain module does not model its token arithmetic
LLAMA_TIGHT, LLAMA_LOOSE = 0.001, 0.01


def panel_vs_llama(panel_dir: str, llama_csv: str) -> Optional[dict]:
    """Compare the panel's tokens borrowed and supplied per reserve with DefiLlama's daily series, which comes
    from the tokens' own total supplies and not from logs. The liquidation checks cannot see debt that is too
    high (a missed repayment only lowers a health factor); this comparison bounds the totals from outside.

    DefiLlama's point for a date is taken at 00:00 UTC, so the panel's last second of day D is set against
    DefiLlama's date D + 1.

    The panel is read the way a reader of total supplies reads the chain: variable debt plus the stable debt
    token's own total supply (`stable_token_supply`), not the sum of what users owe. On some days DefiLlama's
    figure equals the variable debt alone, so each day is also set against that, and a day counts as agreeing
    "either way" when one of the two is within the tolerance. Both counts are returned, with the days on which
    only the second reading fits, and the months of the days on which neither does.

    Supply is compared on the days where the debt figures agree to 0.1%, so that DefiLlama's cash plus debt is
    a complete figure: the panel's aToken supply against it. The two differ by what the pool holds beyond its
    deposits (interest not yet minted to the treasury, tokens sent to it directly), so they are close, not equal.

    Returns {"summary": ..., "reserves": ...}, or None when the saved series is not there."""
    import numpy as np
    import pandas as pd
    if not os.path.exists(llama_csv):
        return None
    a = pd.read_csv(os.path.join(panel_dir, "aave_v2_daily_assets.csv.gz"),
                    usecols=["date", "asset", "supplied", "borrowed_variable", "borrowed_stable", "stable_token_supply"])
    ll = pd.read_csv(llama_csv)
    ll["date"] = (pd.to_datetime(ll.date) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    out = {}
    pooled, supply = Counter(), Counter()
    off_months: Counter = Counter()
    loose: List[str] = []
    for sym, g in a.groupby("asset"):
        name = LLAMA_ALIAS.get(sym, sym.upper())
        ref = ll[ll.symbol == name].rename(columns={"borrowed": "ref_borrowed", "held": "ref_held"})
        m = g.merge(ref[["date", "ref_borrowed", "ref_held"]], on="date", how="inner")
        m["token_debt"] = m.borrowed_variable + m.stable_token_supply
        row = {"days": int(len(m)), "also_in_amm_market": sym in ALSO_IN_AMM_MARKET, "not_comparable": sym in NOT_COMPARABLE}
        ok = m[(m.ref_borrowed > 0) & (m.token_debt > 0)]
        if len(ok):
            full = (ok.token_debt / ok.ref_borrowed - 1.0).to_numpy()
            var = (ok.borrowed_variable / ok.ref_borrowed - 1.0).to_numpy()
            near = np.where(np.abs(var) < np.abs(full), var, full)
            only_var = (np.abs(var) <= LLAMA_TIGHT) & (np.abs(full) > LLAMA_TIGHT)
            off = np.abs(near) > LLAMA_LOOSE
            months = Counter(d[:7] for d in ok.date[off])
            owed = ok[ok.stable_token_supply > 0]
            row["borrowed"] = {
                "days": int(len(ok)),
                "median_abs_relative_difference": float(np.median(np.abs(full))),
                "share_of_days_within_1_percent": float((np.abs(full) <= LLAMA_LOOSE).mean()),
                "days_matching_variable_debt_alone": int(only_var.sum()),
                "median_abs_relative_difference_either_way": float(np.median(np.abs(near))),
                "median_signed_relative_difference_either_way": float(np.median(near)),
                "share_of_days_within_1_percent_either_way": float((~off).mean()),
                "share_of_days_within_0_1_percent_either_way": float((np.abs(near) <= LLAMA_TIGHT).mean()),
                "days_off_either_way": int(off.sum()), "days_off_with_the_panel_higher": int((near > LLAMA_LOOSE).sum()),
                "days_off_by_month": dict(sorted(months.items())),
                "largest_ratio_of_users_stable_debt_to_the_tokens_supply":
                    float((owed.borrowed_stable / owed.stable_token_supply).max()) if len(owed) else None}
            if not (row["also_in_amm_market"] or row["not_comparable"]):
                pooled["reserves"] += 1
                pooled["days"] += len(ok)
                pooled["within_1_percent"] += int((np.abs(full) <= LLAMA_LOOSE).sum())
                pooled["within_1_percent_either_way"] += int((~off).sum())
                pooled["within_0_1_percent_either_way"] += int((np.abs(near) <= LLAMA_TIGHT).sum())
                pooled["matching_variable_debt_alone"] += int(only_var.sum())
                pooled["off"] += int(off.sum())
                pooled["off_with_the_panel_higher"] += int((near > LLAMA_LOOSE).sum())
                off_months.update(months)
        complete = m[(m.ref_borrowed > 0) & (m.token_debt > 0) & ((m.token_debt / m.ref_borrowed - 1.0).abs() <= LLAMA_TIGHT)
                     & (m.supplied > 0) & (m.ref_held + m.ref_borrowed > 0)]
        if not len(ok):                                               # nothing borrowed: cash alone is the reference
            complete = m[(m.ref_borrowed == 0) & (m.borrowed_variable + m.borrowed_stable == 0) & (m.supplied > 0) & (m.ref_held > 0)]
        if len(complete):
            rel = (complete.supplied / (complete.ref_held + complete.ref_borrowed) - 1.0).to_numpy()
            row["supplied"] = {"days": int(len(complete)), "median_abs_relative_difference": float(np.median(np.abs(rel))),
                               "median_signed_relative_difference": float(np.median(rel)),
                               "share_of_days_within_1_percent": float((np.abs(rel) <= LLAMA_LOOSE).mean())}
            if not row["not_comparable"]:
                supply["reserves"] += 1
                supply["days"] += len(complete)
                supply["within_1_percent"] += int((np.abs(rel) <= LLAMA_LOOSE).sum())
                if row["supplied"]["share_of_days_within_1_percent"] < 0.95:
                    loose.append(sym)
        out[sym] = row
    summary = {"what": "Debt: reserves listed in the main market only, the unsupported one left out; days with debt in both sources. "
                       "Supply: every reserve but the unsupported one, on the days described in panel_vs_llama.",
               **{k: int(v) for k, v in pooled.items()}, "days_off_by_month": dict(sorted(off_months.items())),
               "supplied": {**{k: int(v) for k, v in supply.items()}, "reserves_with_under_95_percent_of_days_within_1_percent": loose}}
    return {"summary": summary, "reserves": out}


# ---- Compound v2 -----------------------------------------------------------------------------------
COMPOUND_COLUMNS = ["block", "date", "tx", "log_index", "borrower", "liquidator", "borrowed", "collateral", "repay_amount", "seize_tokens",
                    "status", "matched", "eligible", "close_factor_ok", "seize_match", "expected_seize", "shortfall", "protocol_share",
                    "rounding", "oracle", "note"]


def run_compound(logs: str, start: str, end: Optional[str], out: str, log=print) -> dict:
    spec = d1_spec.build()
    unit = spec.compound_core["Unitroller"]
    t = time.time()
    models = {a: WhitePaperModel2019(int(m["base"]), int(m["slope"])) for a, m in spec.rate_models.items()
              if m.get("contract") == "WhitePaperInterestRateModel" and m.get("base") is not None}
    oracle = K.CompoundOracleFeed(spec.ctokens, spec.compound_core["PriceOracleV1"])
    state = K.CompoundChainState(spec.ctokens, unit, models=models, oracle=oracle)
    addrs = {unit, oracle.maker.address} | {c["address"] for c in spec.ctokens.values()} | set(spec.rate_models)
    rep = K.replay(aws_logs.iter_rows(logs, start, end, addresses=addrs, topic0=K.ORACLE_TOPICS, transfers=True), state)
    s = rep.summary()
    log(f"compound: {s['liquidations']} liquidations, {s['all_ok']} of {s['checked']} checked matched, {s['no_price']} unpriced, {time.time() - t:.0f} s")
    hist = oracle.history
    blocks = [b for b, _ in hist]

    def era(block: int) -> int:
        """Index in `hist` of the oracle the Comptroller pointed at in `block`."""
        return bisect.bisect_right(blocks, block) - 1

    rows, by_era, by_year = [], defaultdict(Counter), defaultdict(Counter)
    by_pair: Dict[str, Counter] = defaultdict(Counter)
    for l in rep.liquidations:
        k = era(l.block)
        e = hist[k][1] if k >= 0 else ""
        ok = l.status == "checked" and l.ok
        for c in (by_era[k], by_year[_year(l.timestamp)]):
            c["liquidations"] += 1
            c[l.status] += 1
            c["matched"] += ok
            if l.status == "checked":
                c["seize_match"] += bool(l.seize_match)
                c["eligible"] += bool(l.eligible)
                c["close_factor_ok"] += bool(l.close_factor_ok)
        for role, a in (("as_borrowed", l.borrowed), ("as_collateral", l.collateral)):
            by_pair[a][role] += 1
            by_pair[a][role + "_checked"] += l.status == "checked"
            by_pair[a][role + "_matched"] += ok
        rows.append({"block": l.block, "date": _date(l.timestamp), "tx": l.tx, "log_index": l.log_index, "borrower": l.borrower,
                     "liquidator": l.liquidator, "borrowed": l.borrowed, "collateral": l.collateral, "repay_amount": l.repay_amount,
                     "seize_tokens": l.seize_tokens, "status": l.status, "matched": int(ok), "eligible": l.eligible,
                     "close_factor_ok": l.close_factor_ok, "seize_match": l.seize_match, "expected_seize": l.expected_seize,
                     "shortfall": l.shortfall, "protocol_share": l.protocol_share, "rounding": l.rounding, "oracle": e, "note": l.note})
    _write_rows(os.path.join(out, "compound_v2_liquidations.csv.gz"), rows, COMPOUND_COLUMNS)
    names = {a: m.get("name") for a, m in spec.rate_models.items()}
    model_table = []
    for addr in sorted(set(rep.model_checks) | set(rep.model_unknown)):
        model_table.append({"model": addr, "address_book_name": names.get(addr), "accruals_checked": int(rep.model_checks.get(addr, 0)),
                            "mismatches": int(rep.model_mismatch_count.get(addr, 0)), "accruals_without_constants": int(rep.model_unknown.get(addr, 0)),
                            "markets": sorted({sym for sym, h in state.model_history.items() if any(a == addr for _, a in h)}),
                            "parameter_layout": state.model_layout.get(addr)})
    eras = [{"from_block": b, "oracle": a, "kind": _oracle_kind(oracle, a), **{k: int(v) for k, v in by_era.get(i, {}).items()}}
            for i, (b, a) in enumerate(hist)]
    summary = {
        "protocol": "Compound v2, Ethereum", "extract": logs_provenance(logs, start, end),
        "first_block": s["first_block"], "last_block": s["last_block"], "logs_replayed": s["logs"],
        "result": {k: s[k] for k in ("liquidations", "checked", "no_price", "eligible", "close_factor_ok", "seize_match", "all_ok", "match_rate",
                                     "eligible_by", "close_factor_rule")},
        "first_liquidation_allowed_by_the_deprecated_market_rule": next(
            ({"block": l.block, "date": _date(l.timestamp), "borrowed": l.borrowed, "collateral": l.collateral}
             for l in rep.liquidations if l.status == "checked" and l.eligible_by == "deprecated market"), None),
        "state_checks": {**{k: s[k] for k in ("accrual_checks", "accrual_mismatches", "model_checks", "model_mismatches",
                                              "accruals_without_known_model", "exchange_checks", "exchange_mismatches", "borrow_checks",
                                              "borrow_mismatches", "balance_errors")},
                         "accruals_within_a_block": int(s["by_kind"].get("accrual within the block", 0)),
                         "first_accruals_not_projected": len(state._accrued)},
        "logged_cash_differs_from_tracked": dict(rep.cash_resyncs),
        "events_by_kind": s["by_kind"],
        "direct_transfers_to_ctokens": dict(rep.direct_transfers),
        "initial_exchange_rate_corrections": rep.initial_rate_corrections,
        "comptroller_arithmetic": dict(Counter(l.rounding for l in rep.liquidations if l.status == "checked")),
        "oracle_generations": eras,
        "by_year": {y: dict(c) for y, c in sorted(by_year.items())},
        "by_market": {a: dict(c) for a, c in sorted(by_pair.items())},
        "rate_models": model_table,
        "not_checked": [{"oracle": hist[e][1] if e >= 0 else "", "note": n, "liquidations": k}
                        for (e, n), k in Counter((era(l.block), l.note) for l in rep.liquidations if l.status != "checked").most_common(40)],
        "failed": [asdict(l) for l in rep.liquidations if l.status == "checked" and not l.ok][:200],
        "first_mismatches": {"accrual": rep.accrual_mismatches[:10], "model": rep.model_mismatches[:10], "exchange": rep.exchange_mismatches[:10],
                             "borrow": rep.borrow_mismatches[:10], "balance": rep.balance_errors[:10]},
        "seconds": round(time.time() - t, 1),
    }
    _write_json(os.path.join(out, "compound_v2_summary.json"), summary)
    summary["_state"] = state
    return summary


def _oracle_kind(oracle: K.CompoundOracleFeed, address: str) -> str:
    if address in oracle.by_view_hash:
        return "Open Price Feed view, hashed symbols"
    if address in oracle.by_view_str:
        return "Open Price Feed view, string symbols"
    if address in oracle.proxy_rules:
        return "PriceOracleProxy in front of the v1 oracle"
    if address == oracle.v1_oracle:
        return "v1 price oracle"
    return "no price event seen"


# ---- the three chain values ------------------------------------------------------------------------
def chain_values(logs: str, start: str, end: Optional[str], compound_state: Optional[K.CompoundChainState], out: str) -> dict:
    spec = d1_spec.build()
    sym = {r.underlying: r.symbol for r in spec.aave_reserves}
    # 1. Aave market borrow rates: LendingRateOracle.MarketBorrowRateSet(asset, rate)
    rates = []
    for g in aws_logs.iter_rows(logs, d1_spec.AAVE_GENESIS_DATE if start < d1_spec.AAVE_GENESIS_DATE else start, end,
                                addresses=[spec.aave_core["LENDING_RATE_ORACLE"]], require_contiguous=False):
        if g[C.T0] == T_MARKET_BORROW_RATE:
            asset = C._a(g[C.T1])
            ray = C._w(g[C.DATA], 0)
            rates.append({"block": g[C.BLOCK], "date": _date(g[C.TS]), "asset": sym.get(asset, asset), "rate_ray": str(ray),
                          "rate_percent": round(ray / 1e25, 6)})
    out_obj = {"aave_market_borrow_rate": {
        "source": "LendingRateOracle " + spec.aave_core["LENDING_RATE_ORACLE"] + ", event MarketBorrowRateSet(address indexed asset, uint256 rate)",
        "events": len(rates), "assets": len({r["asset"] for r in rates}), "history": rates}}
    if compound_state is not None:
        st = compound_state
        # 2. protocol seize share per collateral market
        share = {}
        for s_ in sorted(st.symbol.values()):
            sh = st.seize_share.get(s_, {})
            impl = st.implementation_history.get(s_, [])
            lo, hi = sh.get("last_block_without"), sh.get("first_block_with")
            between = [(b, a) for b, a in impl if (lo is None or b > lo) and (hi is not None and b <= hi)]
            share[s_] = {"seizures_without_share": sh.get("without", 0), "seizures_with_share": sh.get("with", 0),
                         "with_share_exactly_2_8_percent": sh.get("with_exact_2_8_percent", 0),
                         "last_block_without": lo, "first_block_with": hi,
                         "implementation_changes": [{"block": b, "implementation": a} for b, a in impl],
                         "switch_block": between[-1][0] if len(between) == 1 else None,
                         "implementation_changes_in_bracket": len(between)}
        out_obj["compound_protocol_seize_share"] = {
            "what": "A seizure with a share logs two Transfers from the borrower, one to the cToken itself. Per collateral market: the last "
                    "seizure without a share, the first with one, and the NewImplementation events between them. The switch block is given "
                    "when exactly one implementation change lies in the bracket.",
            "markets": share}
        # 3. blocks per year of the rate models
        names = {a: m for a, m in spec.rate_models.items()}
        models = []
        used = {a for h in st.model_history.values() for _, a in h}
        for addr in sorted(used):
            book = names.get(addr, {})
            entry = {"model": addr, "address_book_name": book.get("name"), "contract": book.get("contract"),
                     "set_on": [{"market": s_, "block": b} for s_, h in sorted(st.model_history.items()) for b, a in h if a == addr],
                     "accruals_reproduced": int(st.report.model_checks.get(addr, 0) - st.report.model_mismatch_count.get(addr, 0)),
                     "accruals_checked": int(st.report.model_checks.get(addr, 0)),
                     "per_block_parameters_logged": [{"block": b, "words": [str(x) for x in w]} for b, w in st.model_params.get(addr, [])][:12],
                     "times_parameters_logged": len(st.model_params.get(addr, [])),
                     "parameter_layout": st.model_layout.get(addr)}
            if st.model_params.get(addr):
                # the base rate per block times each candidate: a yearly rate that is a whole basis point points at the constant
                base = st.model_params[addr][0][1][0]
                entry["first_base_rate_per_year_if"] = {str(n): str(base * n) for n in BLOCKS_PER_YEAR_CANDIDATES}
                entry["whole_basis_point_base_rate_under"] = [n for n in BLOCKS_PER_YEAR_CANDIDATES
                                                              if base and min((base * n) % 10**14, 10**14 - (base * n) % 10**14) < 10**8]
            if isinstance(st.models.get(addr), WhitePaperModel2019):
                entry["blocks_per_year"] = st.models[addr].blocks_per_year
                entry["blocks_per_year_evidence"] = "the engine's 2019 model divides the yearly rate by this constant; every accrual checked reproduces"
            elif book.get("base") is not None and st.model_params.get(addr):
                first = st.model_params[addr][0][1]
                fits = [n for n in BLOCKS_PER_YEAR_CANDIDATES if int(book["base"]) // n == first[0]]
                slope = book.get("slope") or book.get("multiplier")
                if slope is not None:
                    kink = int(book["kink"]) if book.get("kink") else 0
                    fits = [n for n in fits if first[1] in (int(slope) // n, int(slope) * 10**18 // (n * kink) if kink else -1)]
                entry["blocks_per_year"] = fits[0] if len(fits) == 1 else None
                entry["blocks_per_year_evidence"] = "address-book yearly constants divided by this reproduce the first logged per-block constants"
            models.append(entry)
        out_obj["compound_rate_models"] = {
            "what": "Every rate model a market pointed at. The replay needs per-block constants only: the 2019 white-paper models take them from "
                    "the address book's yearly values and blocks_per_year, all later models log them in NewInterestParams.",
            "models": models}
    _write_json(os.path.join(out, "chain_values.json"), out_obj)
    return out_obj


def logs_provenance(logs: str, start: str, end: Optional[str]) -> dict:
    dates = aws_logs.extracted_dates(logs, start, end)
    man = aws_logs.read_manifest(logs)
    return {"source": "AWS Open Data, s3://aws-public-blockchain/v1.0/eth/logs", "first_day": dates[0], "last_day": dates[-1], "days": len(dates),
            "missing_days": len(aws_logs.check_contiguous(dates)),
            "downloaded_bytes": int(sum(man[d].get("bytes", 0) for d in dates if d in man)),
            "logs_kept": int(sum(man[d].get("kept", 0) for d in dates if d in man)),
            "filters": dict(Counter(man[d].get("filter", "not recorded") for d in dates if d in man))}


# ---- the tables, as Markdown --------------------------------------------------------------------------
def render_markdown(out: str, panel_out: Optional[str] = None) -> str:
    """Write `w1_real.md` from the JSON files in `out` (and the panel comparison in `panel_out`): every table of
    the run, with no number typed by hand."""
    def load(name, folder=out):
        path = os.path.join(folder, name) if folder else None
        return json.load(open(path)) if path and os.path.exists(path) else None

    aave, comp, cv = load("aave_v2_summary.json"), load("compound_v2_summary.json"), load("chain_values.json")
    llama = load("panel_vs_defillama.json", panel_out)
    L = ["# W1 on real mainnet history: results", "",
         "Generated by `experiments/run_w1_real_replay.py` from the JSON files beside it. Methods and limits are in `docs/W1_real_replay.md`.", ""]
    pct = lambda a, b: f"{100 * a / b:.2f}%" if b else "n/a"
    if aave or comp:
        ex = (aave or comp)["extract"]
        L += [f"Logs: {ex['source']}, {ex['first_day']} to {ex['last_day']}, {ex['days']:,} days, {ex['missing_days']} missing, "
              f"{ex['logs_kept']:,} logs kept from {ex['downloaded_bytes'] / 1e9:.1f} GB.", ""]
    if aave:
        r, sc = aave["result"], aave["state_checks"]
        n = r["checked"]
        L += ["## Aave v2", "",
              f"Blocks {aave['first_block']:,} to {aave['last_block']:,}, {aave['logs_replayed']:,} logs replayed. "
              f"{r['liquidations']:,} liquidations, {n:,} checked, {r['liquidations'] - n:,} set aside.", "",
              "A liquidation is matched when the engine's whole validation passes and the repaid and seized amounts equal the event's to the wei. "
              "The logs do not say which of a feed's live aggregators the oracle read, so the count is given three ways, weakest claim first.", "",
              "| Oracle state used | Matched | Share of checked |", "| --- | --- | --- |",
              f"| Some choice of live aggregators, searched per liquidation | {r['all_ok']:,} | {pct(r['all_ok'], n)} |",
              f"| The reconstruction's own choice, timeline learned on all liquidations, no search | {r['first_choice_ok']:,} | {pct(r['first_choice_ok'], n)} |",
              f"| The reconstruction's own choice, timeline learned on other {r['held_out_span_blocks']:,}-block spans, no search | {r['held_out_ok']:,} | {pct(r['held_out_ok'], n)} |", "",
              f"- Liquidations with more than one joint choice to try: {r['several_choices']:,}. Of these, where the logs leave a choice at all, "
              f"{r['with_several_choices']['matched_under_some_choice']:,} match under some choice, "
              f"{r['with_several_choices']['matched_first_choice']:,} under the reconstruction's own, and "
              f"{r['with_several_choices']['matched_held_out']:,} held out.",
              f"- Liquidations where more than one choice reproduces the amounts: {r['several_matching']:,}. In {r['eligibility_differs']:,} of them "
              "those choices disagree on whether the borrower was liquidatable, and the liquidatable one is kept.",
              "- Where the searched verdict holds: " + ", ".join(f"{k} {v:,}" for k, v in r["ok_under"].items()) + ".",
              f"- Without any timeline (pass 1), the reconstruction's own choice matches {aave['pass_1_without_timeline']['first_choice_ok']:,} "
              f"and the search {aave['pass_1_without_timeline']['all_ok']:,}.",
              f"- The timeline holds {aave['feed_timeline']['evidence_points']:,} evidence points on {aave['feed_timeline']['feeds_with_evidence']} feeds, "
              f"with {aave['feed_timeline']['aggregator_switches']} switches.", "",
              "| State check | Count | Failed |", "| --- | --- | --- |",
              f"| Index projection at each ReserveDataUpdated | {sc['index_checks']:,} | {sc['index_mismatches']:,} |",
              f"| Stable-debt balance at each stable-debt event | {sc['stable_checks']:,} | {sc['stable_mismatches']:,} |",
              f"| Stable-debt total supply at each stable-debt event | {sc['stable_supply_checks']:,} | {sc['stable_supply_mismatches']:,} |", "",
              "Set aside, not checked:", ""]
        L += [f"- {x['liquidations']:,}: {x['note']}" for x in aave["not_checked"]]
        skipped = ", ".join(f"{v:,} ({k})" for k, v in sc["index_skipped"].items()) or "none"
        errs = ", ".join(f"{k} {v:,}" for k, v in aave["balance_errors_by_asset"].items()) or "none"
        L += ["", f"Index checks skipped: {skipped}. Burns or transfers above the tracked balance, clamped and counted: {errs}.", "",
              "| Year | Liquidations | Checked | Matched under some choice | Own choice | Held out | Unsupported | Unpriced |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for y, c in aave["by_year"].items():
            L.append(f"| {y} | {c.get('liquidations', 0):,} | {c.get('checked', 0):,} | {c.get('matched', 0):,} | {c.get('matched_first_choice', 0):,} | "
                     f"{c.get('matched_held_out', 0):,} | {c.get('unsupported', 0):,} | {c.get('no_price', 0):,} |")
        ap_ = aave["adapter_priced_liquidations"]
        L += ["", f"Liquidations whose collateral or debt asset is priced through an adapter (`aave_chain.MAINNET_PRICE_ADAPTERS`): "
              f"{ap_['liquidations']:,}, of which {ap_['checked']:,} checked and {ap_['matched']:,} matched. By asset (a liquidation with two such assets is in two rows):", "",
              "| Asset | Liquidations | Checked | Matched |", "| --- | --- | --- | --- |"]
        for a, c in aave["adapter_priced"].items():
            L.append(f"| {a} | {c['liquidations']:,} | {c['checked']:,} | {c['matched']:,} |")
        L.append("")
    if llama:
        rows, sm = llama["reserves"], llama["summary"]
        p4 = lambda x: f"{100 * x:.4f}%"
        L += ["### The panel's totals against DefiLlama", "",
              "The liquidation checks cannot see debt that is too high, so the panel's tokens borrowed and supplied per reserve are set "
              "against DefiLlama's daily series, which is read from the tokens' total supplies. The panel is read the same way: variable debt "
              "plus the stable debt token's own total supply. On some days DefiLlama's figure equals the variable debt alone, so a day also "
              "counts as agreeing when that reading is within the tolerance (\"either way\").", ""]
        if sm.get("days"):
            L += [f"Over the {sm['reserves']} reserves listed in the main market only, {sm['days']:,} reserve-days have debt in both sources.", "",
                  f"- Within 1% as read: {sm['within_1_percent']:,} ({pct(sm['within_1_percent'], sm['days'])}).",
                  f"- Within 1% either way: {sm['within_1_percent_either_way']:,} ({pct(sm['within_1_percent_either_way'], sm['days'])}). "
                  f"Within 0.1% either way: {sm['within_0_1_percent_either_way']:,} ({pct(sm['within_0_1_percent_either_way'], sm['days'])}).",
                  f"- Days on which DefiLlama matches the variable debt alone to 0.1% and not the total: {sm['matching_variable_debt_alone']:,}.",
                  f"- Days off by more than 1% either way: {sm['off']:,}, with the panel higher on {sm['off_with_the_panel_higher']:,}. "
                  "By month: " + (", ".join(f"{k} {v}" for k, v in sm["days_off_by_month"].items()) or "none") + "."]
            sp = sm.get("supplied")
            if sp and sp.get("days"):
                L += [f"- Supply, on the days where the debt figures agree to 0.1%: {sp['within_1_percent']:,} of {sp['days']:,} reserve-days within 1% "
                      f"({pct(sp['within_1_percent'], sp['days'])}) over {sp['reserves']} reserves. Under 95% of days within 1%: "
                      + (", ".join(sp["reserves_with_under_95_percent_of_days_within_1_percent"]) or "none") + "."]
            L.append("")
        L += ["| Reserve | Days with debt | Median abs. difference | Within 1% | Matching variable debt alone | Within 1% either way | Off either way "
              "(panel higher) | Supplied: days | Supplied: median abs. difference | Supplied: within 1% | Note |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for sym, v in rows.items():
            b_, s_ = v.get("borrowed"), v.get("supplied")
            note = "also in the AMM market" if v["also_in_amm_market"] else ("not modelled" if v["not_comparable"] else "")
            left = (f"{b_['days']:,} | {p4(b_['median_abs_relative_difference'])} | {100 * b_['share_of_days_within_1_percent']:.1f}% | "
                    f"{b_['days_matching_variable_debt_alone']:,} | {100 * b_['share_of_days_within_1_percent_either_way']:.1f}% | "
                    f"{b_['days_off_either_way']:,} ({b_['days_off_with_the_panel_higher']:,})") if b_ else "0 | n/a | n/a | n/a | n/a | n/a"
            right = (f"{s_['days']:,} | {p4(s_['median_abs_relative_difference'])} | {100 * s_['share_of_days_within_1_percent']:.1f}%") if s_ else "0 | n/a | n/a"
            L.append(f"| {sym} | {left} | {right} | {note} |")
        L.append("")
    if comp:
        r, sc = comp["result"], comp["state_checks"]
        n = r["checked"]
        dep = comp["first_liquidation_allowed_by_the_deprecated_market_rule"]
        L += ["## Compound v2", "",
              f"Blocks {comp['first_block']:,} to {comp['last_block']:,}, {comp['logs_replayed']:,} logs replayed. "
              f"{r['liquidations']:,} liquidations, {n:,} checked, {r['all_ok']:,} matched ({pct(r['all_ok'], n)}), {r['no_price']:,} unpriced.", "",
              "| Check | Count | Failed |", "| --- | --- | --- |",
              f"| Borrower in shortfall, or market deprecated | {n:,} | {n - r['eligible']:,} |",
              f"| Repayment within the close factor, or within the balance of a deprecated market | {n:,} | {n - r['close_factor_ok']:,} |",
              f"| Seized cTokens equal to the unit | {n:,} | {n - r['seize_match']:,} |",
              f"| Interest and borrow index at each AccrueInterest | {sc['accrual_checks']:,} | {sc['accrual_mismatches']:,} |",
              f"| Rate model gives the chain's rate | {sc['model_checks']:,} | {sc['model_mismatches']:,} |",
              f"| Exchange rate at each Mint and Redeem | {sc['exchange_checks']:,} | {sc['exchange_mismatches']:,} |",
              f"| Account balance at each Borrow and RepayBorrow | {sc['borrow_checks']:,} | {sc['borrow_mismatches']:,} |", "",
              "- Allowed by: " + ", ".join(f"{k} {v:,}" for k, v in r["eligible_by"].items()) + ". Repayment within: "
              + ", ".join(f"{k} {v:,}" for k, v in r["close_factor_rule"].items()) + ".",
              "- First liquidation that only the deprecated-market rule allows: " + (f"block {dep['block']:,} ({dep['date']}), {dep['borrowed']} against {dep['collateral']}." if dep else "none."),
              f"- Of the accrual checks, {sc['accruals_within_a_block']:,} are accruals within a block, which must change nothing. "
              f"The first accrual of each of {sc['first_accruals_not_projected']} markets is not projected.",
              f"- Accruals with no known rate model: {sc['accruals_without_known_model']:,}. cToken transfers above the tracked balance: {sc['balance_errors']:,}.",
              "- Accruals whose logged cash differs from the cash carried forward, taken as logged and counted: "
              + (", ".join(f"{k} {v:,}" for k, v in comp["logged_cash_differs_from_tracked"].items()) or "none") + ".", "",
              "| From block | Oracle | Kind | Liquidations | Checked | Matched | Unpriced |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for e in comp["oracle_generations"]:
            L.append(f"| {e['from_block']:,} | `{e['oracle']}` | {e['kind']} | {e.get('liquidations', 0):,} | {e.get('checked', 0):,} | {e.get('matched', 0):,} | {e.get('no_price', 0):,} |")
        L += ["", "| Year | Liquidations | Checked | Matched | Unpriced |", "| --- | --- | --- | --- | --- |"]
        for y, c in comp["by_year"].items():
            L.append(f"| {y} | {c.get('liquidations', 0):,} | {c.get('checked', 0):,} | {c.get('matched', 0):,} | {c.get('no_price', 0):,} |")
        L += ["", "| Rate model | Address-book name | Markets | Accruals checked | Mismatches |", "| --- | --- | --- | --- | --- |"]
        for m in comp["rate_models"]:
            L.append(f"| `{m['model']}` | {m['address_book_name'] or 'not in the address book'} | {', '.join(m['markets'])} | {m['accruals_checked']:,} | {m['mismatches']:,} |")
        fits = ", ".join(f"{k}: {v:,}" for k, v in comp["comptroller_arithmetic"].items())
        dt_ = ", ".join(f"{k} {v}" for k, v in comp["direct_transfers_to_ctokens"].items()) or "none"
        L += ["", f"Comptroller arithmetic that fits each checked liquidation: {fits}.",
              f"Transfers of the underlying straight to a cToken, counted as cash: {dt_}.",
              f"Markets whose first mint used the canonical initial exchange rate where the saved address book differs: "
              f"{', '.join(comp['initial_exchange_rate_corrections']) or 'none'}.", ""]
    if cv:
        L += ["## The three chain values of `docs/W1_protocol_layer.md`", ""]
        r = cv["aave_market_borrow_rate"]
        L += [f"**Aave market borrow rate.** {r['events']} `MarketBorrowRateSet` events for {r['assets']} assets.", "",
              "| Block | Date | Asset | Rate |", "| --- | --- | --- | --- |"]
        L += [f"| {h['block']:,} | {h['date']} | {h['asset']} | {h['rate_percent']:g}% |" for h in r["history"]]
        if "compound_protocol_seize_share" in cv:
            L += ["", "**Compound protocol seize share.** Seizures with a share of exactly 2.8%, seizures large enough to show one that have none, "
                  "and the implementation change that separates them.", "",
                  "| Market | Without a share | With a share | Exactly 2.8% | Last block without | First block with | Switch block |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for s_, v in cv["compound_protocol_seize_share"]["markets"].items():
                f = lambda x: f"{x:,}" if isinstance(x, int) else ""
                L.append(f"| {s_} | {v['seizures_without_share']:,} | {v['seizures_with_share']:,} | {v['with_share_exactly_2_8_percent']:,} | "
                         f"{f(v['last_block_without'])} | {f(v['first_block_with'])} | {f(v['switch_block'])} |")
            L += ["", "**Compound blocks per year.** Per rate model: the constant that turns the address book's yearly values into the logged per-block "
                  "ones, or under which the first logged base rate is a whole basis point per year.", "",
                  "| Rate model | Name | Blocks per year | Whole-basis-point base rate under | Accruals reproduced |", "| --- | --- | --- | --- | --- |"]
            for m in cv["compound_rate_models"]["models"]:
                bpy = f"{m['blocks_per_year']:,}" if m.get("blocks_per_year") else "not determined"
                hint = ", ".join(f"{n_:,}" for n_ in m.get("whole_basis_point_base_rate_under", [])) or ""
                L.append(f"| `{m['model']}` | {m['address_book_name'] or ''} | {bpy} | {hint} | {m['accruals_reproduced']:,} of {m['accruals_checked']:,} |")
        L.append("")
    text = "\n".join(L)
    with open(os.path.join(out, "w1_real.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", help="the extract folder; needed unless --render-only")
    ap.add_argument("--start", default=d1_spec.COMPOUND_GENESIS_DATE, help="first day; the default also gives Aave's oracle every earlier feed grant")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "w1_real"))
    ap.add_argument("--panel-out", default=None)
    ap.add_argument("--panel-start", default=d1_spec.AAVE_GENESIS_DATE)
    ap.add_argument("--skip", default="", help="comma list of aave, compound, panel")
    ap.add_argument("--render-only", action="store_true",
                    help="no replay: redo the outside comparison and w1_real.md from the files a finished run saved")
    a = ap.parse_args(argv)
    if not a.render_only and not a.logs:
        ap.error("--logs is required unless --render-only")
    skip = {x for x in a.skip.split(",") if x}
    os.makedirs(a.out, exist_ok=True)
    panel_out = None if "panel" in skip else (a.panel_out or os.path.join(os.path.dirname(os.path.abspath(a.out)), "g1_positions"))
    state = None
    if not a.render_only:
        if "aave" not in skip:
            run_aave(a.logs, a.start, a.end, a.out, panel_out, a.panel_start)
        if "compound" not in skip:
            state = run_compound(a.logs, a.start, a.end, a.out).pop("_state")
        chain_values(a.logs, a.start, a.end, state, a.out)
    if panel_out and os.path.exists(os.path.join(panel_out, "aave_v2_daily_assets.csv.gz")):
        cmp_ = panel_vs_llama(panel_out, os.path.join(d1_spec.RQ1_DIR, "raw", "defillama", "aave_v2_ethereum_daily.csv"))
        if cmp_ is not None:
            _write_json(os.path.join(panel_out, "panel_vs_defillama.json"),
                        {"what": "The panel's tokens borrowed and supplied per reserve against DefiLlama's daily series for Aave v2 on Ethereum "
                                 "(rq1-governance-events/raw/defillama/aave_v2_ethereum_daily.csv). Day D of the panel is set against DefiLlama's "
                                 "date D + 1. DefiLlama adds the AMM market to the main one for the reserves both list. "
                                 "run_w1_real_replay.panel_vs_llama says how debt and supply are compared.",
                         **cmp_})
    render_markdown(a.out, panel_out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
