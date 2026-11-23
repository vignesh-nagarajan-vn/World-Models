"""Build the daily Compound v2 position panel from the D1 log extract.

    python experiments/run_compound_panel.py --logs DIR [--start 2019-05-07] [--end 2024-12-31] [--panel-start 2019-06-01]

Replays Compound v2 exactly as `run_w1_real_replay.run_compound` does (same
state, oracle and log selection) with `eval.compound_panel.CompoundPositionPanel`
hooked in, and writes

  results/g1_positions/compound_v2_daily_market.csv      one row per day, the whole market
  results/g1_positions/compound_v2_daily_assets.csv.gz   one row per market per day
  results/g1_positions/compound_v2_panel_run.json        the extract it was built from, and the replay's match counts

The replay's liquidation checks run as in W1, so the run also re-reports W1's
Compound match rate as a check that the panel saw the same state.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w1_real_replay import _fmt, _write_rows, logs_provenance  # noqa: E402
from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.eval.compound_panel import CompoundPositionPanel  # noqa: E402
from wmcredit.eval.position_panel import ASSET_COLUMNS, FLOW_COLUMNS, MARKET_COLUMNS  # noqa: E402
from wmcredit.protocol import compound_chain as K  # noqa: E402
from wmcredit.protocol.compound_v2 import WhitePaperModel2019  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True, help="the extract folder of d1-data-pipeline/scripts/aws_extract.py")
    ap.add_argument("--start", default=d1_spec.COMPOUND_GENESIS_DATE)
    ap.add_argument("--end", default=None)
    ap.add_argument("--panel-start", default="2019-06-01", help="first day written (the replay itself starts at --start)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "g1_positions"))
    a = ap.parse_args(argv)
    spec = d1_spec.build()
    unit = spec.compound_core["Unitroller"]
    models = {ad: WhitePaperModel2019(int(m["base"]), int(m["slope"])) for ad, m in spec.rate_models.items()
              if m.get("contract") == "WhitePaperInterestRateModel" and m.get("base") is not None}
    oracle = K.CompoundOracleFeed(spec.ctokens, spec.compound_core["PriceOracleV1"])
    state = K.CompoundChainState(spec.ctokens, unit, models=models, oracle=oracle)
    addrs = {unit, oracle.maker.address} | {c["address"] for c in spec.ctokens.values()} | set(spec.rate_models)
    panel = CompoundPositionPanel(state, start=a.panel_start)
    t = time.time()
    rep = K.replay(aws_logs.iter_rows(a.logs, a.start, a.end, addresses=addrs, topic0=K.ORACLE_TOPICS, transfers=True), state,
                   on_block_time=panel.on_block_time)
    panel.finish()
    s = rep.summary()
    print(f"compound: {s['liquidations']} liquidations, {s['all_ok']} of {s['checked']} checked matched, {s['no_price']} unpriced, "
          f"{time.time() - t:.0f} s")
    os.makedirs(a.out, exist_ok=True)
    market = [r for r in panel.rows if r["asset"] == "ALL"]
    assets = [r for r in panel.rows if r["asset"] != "ALL"]
    _write_rows(os.path.join(a.out, "compound_v2_daily_market.csv"), [_fmt(r) for r in market], MARKET_COLUMNS + FLOW_COLUMNS)
    _write_rows(os.path.join(a.out, "compound_v2_daily_assets.csv.gz"), [_fmt(r) for r in assets], ASSET_COLUMNS + FLOW_COLUMNS)
    with open(os.path.join(a.out, "compound_v2_panel_run.json"), "w") as fh:
        json.dump({"extract": logs_provenance(a.logs, a.start, a.end), "panel_start": a.panel_start,
                   "replay": {k: s[k] for k in ("liquidations", "checked", "no_price", "all_ok", "match_rate")},
                   "days": len(market), "asset_days": len(assets), "seconds": round(time.time() - t, 1)}, fh, indent=1, default=str)
        fh.write("\n")
    print(f"panel: {len(market)} days, {len(assets)} asset-days -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
