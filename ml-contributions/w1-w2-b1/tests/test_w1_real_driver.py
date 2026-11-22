"""The W1 real-history driver (experiments/run_w1_real_replay.py): the parts
that turn replays into the three Aave counts and the outside comparison.

The replays themselves are tested in test_aave_chain.py. Here a small made-up
extract, written in the layout of the real one, is read back through the
driver's own functions.
"""
import datetime as dt
import importlib.util
import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

import chain_fixtures as F  # noqa: E402
from wmcredit.data import aws_logs as A  # noqa: E402
from wmcredit.protocol import aave_chain as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_w1_real_replay", os.path.join(HERE, "..", "experiments", "run_w1_real_replay.py"))
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

ETH = 10**18


# ---- evidence, runs, timeline -----------------------------------------------------------------------
def test_evidence_becomes_runs_and_runs_become_the_timeline():
    ev = {"p": [(30, "x"), (10, "x"), (40, "y"), (55, "y"), (70, "x")], "q": [(5, "z")]}
    runs = D.timeline_runs(ev)
    assert runs["p"] == [{"first_block": 10, "last_block": 30, "aggregator": "x", "liquidations": 2},
                         {"first_block": 40, "last_block": 55, "aggregator": "y", "liquidations": 2},
                         {"first_block": 70, "last_block": 70, "aggregator": "x", "liquidations": 1}]
    assert runs["q"] == [{"first_block": 5, "last_block": 5, "aggregator": "z", "liquidations": 1}]
    assert D.timeline_from_runs(runs) == {"p": [(10, "x"), (30, "x"), (40, "y"), (55, "y"), (70, "x")], "q": [(5, "z")]}
    assert D.timeline_from_runs(json.loads(json.dumps(runs))) == D.timeline_from_runs(runs)      # as read back from the saved file


def test_evidence_is_split_by_span_parity_and_a_feed_left_empty_is_dropped():
    span = D.SPAN
    ev = {"p": [(0, "x"), (span - 1, "x"), (span, "y"), (3 * span + 5, "y")], "q": [(2 * span, "z")]}
    assert D.split_evidence(ev, 0) == {"p": [(0, "x"), (span - 1, "x")], "q": [(2 * span, "z")]}
    assert D.split_evidence(ev, 1) == {"p": [(span, "y"), (3 * span + 5, "y")]}


# ---- a made-up extract --------------------------------------------------------------------------------
def write_extract(out_dir: str, rows) -> None:
    """Fixture rows as an extract: one Parquet file per calendar day, every day between the first and the last,
    and the manifest."""
    os.makedirs(out_dir)
    schema = A._empty_out().schema
    by_day = {}
    for r in rows:
        by_day.setdefault(dt.datetime.fromtimestamp(r[1], dt.timezone.utc).strftime("%Y-%m-%d"), []).append(r)
    day, last = dt.date.fromisoformat(min(by_day)), dt.date.fromisoformat(max(by_day))
    with open(os.path.join(out_dir, "manifest.jsonl"), "w") as fh:
        while day <= last:
            rs = by_day.get(day.isoformat(), [])
            cols = list(zip(*rs)) if rs else [[] for _ in A.ROW_FIELDS]
            table = pa.table({name: pa.array(list(col), type=schema.field(name).type) for name, col in zip(A.ROW_FIELDS, cols)})
            pq.write_table(table.select(A.OUT_COLUMNS), A.out_path(out_dir, day.isoformat()), compression="zstd")
            fh.write(json.dumps({"date": day.isoformat(), "rows": len(rs), "kept": len(rs), "bytes": 1000, "filter": "made-up"}) + "\n")
            day += dt.timedelta(days=1)


def two_span_world(switch: bool):
    """Two borrowers liquidated on LINK collateral about a day apart, in spans of different parity, while the LINK
    feed has two live aggregators. The proxy reads the older one at the first liquidation and, with `switch`, the
    newer one at the second. Returns the world and the aggregator read at each."""
    w = F.LoggedAave()
    lender, b1, b2, liq = (F.addr(i) for i in (1, 2, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.list_reserve("stETH", 18, 7000, 7500, 10750)                   # named by the driver, unused here
    w.list_reserve("AMPL", 9, 0, 0, 0)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.set_price("LINK", 10**16)
    w.deposit(lender, "DAI", 5_000_000 * ETH)
    for b in (b1, b2):
        w.deposit(b, "LINK", 10_000 * ETH)
        w.borrow(b, "DAI", 130_000 * ETH)
    w.mine(5000)
    old = w.aggregator[w.a("LINK")][0]
    new = w.new_aggregator("LINK")
    used = [old, new if switch else old]
    w.mine(100)
    w.set_price("LINK", 4 * 10**16, aggregator=new)                  # the one the proxy does not read says LINK is high
    w.set_price("LINK", 8 * 10**15, aggregator=old)
    w.mine(13)
    w.liquidate(liq, "LINK", "DAI", b1, 20_000 * ETH)
    w.mine(13 * D.SPAN)                                              # one span on
    other = old if used[1] == new else new
    w.set_price("LINK", 4 * 10**16, aggregator=other)
    w.set_price("LINK", 7 * 10**15, aggregator=used[1])
    w.mine(13)
    w.liquidate(liq, "LINK", "DAI", b2, 20_000 * ETH)
    return w, used


def driver_spec(w: F.LoggedAave):
    return SimpleNamespace(aave_core={"POOL": F.POOL, "POOL_CONFIGURATOR": F.CONFIGURATOR, "ORACLE": F.ORACLE}, aave_reserves=w.reserves)


def replay_extract(logs: str, sp, timeline=None):
    state, addrs = D._aave_state(sp, timeline=timeline)
    return C.replay(A.iter_rows(logs, None, None, addresses=addrs, topic0=C.ORACLE_TOPICS), state)


@pytest.mark.parametrize("switch", [False, True])
def test_held_out_verdicts_are_predictions_from_the_other_spans(tmp_path, switch):
    w, used = two_span_world(switch)
    logs = str(tmp_path / "logs")
    write_extract(logs, w.rows)
    assert len(A.extracted_dates(logs)) >= 2 and A.check_contiguous(A.extracted_dates(logs)) == []
    sp = driver_spec(w)
    r1 = replay_extract(logs, sp)
    l1, l2 = r1.liquidations
    assert (l1.block // D.SPAN) % 2 != (l2.block // D.SPAN) % 2
    assert l1.ok and l2.ok                                            # the search finds the aggregator read
    assert [l.first_choice_ok for l in (l1, l2)] == [False, switch]  # on its own the reconstruction reads the newest
    proxy = w.proxy[w.a("LINK")]
    assert r1.feed_evidence == {proxy: [(l1.block, used[0]), (l2.block, used[1])]}
    # each liquidation is judged with the timeline learned in the other span, and with no search
    held = D.held_out_verdicts(logs, None, None, sp, r1.feed_evidence, log=lambda m: None)
    assert held == {(l1.block, l1.log_index): not switch, (l2.block, l2.log_index): not switch}
    # the whole timeline, as pass 2 takes it, names the right aggregator at both; that count is in sample
    r2 = replay_extract(logs, sp, timeline=D.timeline_from_runs(D.timeline_runs(r1.feed_evidence)))
    assert [l.first_choice_ok for l in r2.liquidations] == [True, True]


def test_the_extract_note_names_days_logs_and_filters(tmp_path):
    w, _ = two_span_world(False)
    logs = str(tmp_path / "logs")
    write_extract(logs, w.rows)
    got = D.logs_provenance(logs, None, None)
    days = A.extracted_dates(logs)
    assert (got["first_day"], got["last_day"], got["days"], got["missing_days"]) == (days[0], days[-1], len(days), 0)
    assert got["logs_kept"] == len(w.rows) and got["downloaded_bytes"] == 1000 * len(days) and got["filters"] == {"made-up": len(days)}


# ---- the panel against the outside series ---------------------------------------------------------------
def test_the_panel_is_set_against_the_outside_series_as_a_reader_of_total_supplies(tmp_path):
    panel = tmp_path / "panel"
    panel.mkdir()
    row = lambda date, asset, supplied, variable, owed, token: {"date": date, "asset": asset, "supplied": supplied, "borrowed_variable": variable,
                                                                "borrowed_stable": owed, "stable_token_supply": token}
    pd.DataFrame([
        # CRV: users owe 30 at the stable rate, and the stable token's own total supply says 10
        row("2022-08-01", "CRV", 200.0, 100.0, 30.0, 10.0),          # the series has variable debt plus the token's supply
        row("2022-08-02", "CRV", 200.0, 100.0, 30.0, 10.0),          # the series has the variable debt alone
        row("2022-08-03", "CRV", 200.0, 100.0, 30.0, 10.0),          # the series fits neither, and the panel is higher
        row("2022-08-04", "CRV", 200.0, 100.0, 30.0, 10.0),          # no later point in the series: the same date is not the same moment
        row("2022-08-01", "WETH", 100.0, 30.0, 10.0, 10.0),
        row("2022-08-01", "xSUSHI", 5.0, 0.0, 0.0, 0.0),
        row("2022-08-01", "AMPL", 9.0, 3.0, 0.0, 0.0)]).to_csv(panel / "aave_v2_daily_assets.csv.gz", index=False)
    llama = tmp_path / "llama.csv"
    # the outside point dated D + 1, taken at 00:00, stands for the panel's last second of day D
    llama.write_text("date,symbol,held,borrowed\n"
                     "2022-08-02,CRV,91,110\n2022-08-03,CRV,100,100\n2022-08-04,CRV,100,90\n2022-08-01,CRV,1,1\n"
                     "2022-08-02,WETH,60,40\n2022-08-02,XSUSHI,5,0\n2022-08-02,AMPL,6,3\n")
    got = D.panel_vs_llama(str(panel), str(llama))
    crv = got["reserves"]["CRV"]
    b = crv["borrowed"]
    assert crv["days"] == 3 and b["days"] == 3 and not crv["also_in_amm_market"] and not crv["not_comparable"]
    # as read (variable plus the token's supply): 110/110, 110/100, 110/90
    assert b["median_abs_relative_difference"] == pytest.approx(0.10) and b["share_of_days_within_1_percent"] == pytest.approx(1 / 3)
    # either way: 0, then the variable debt alone fits (100/100), then the nearer misfit, 100/90
    assert b["days_matching_variable_debt_alone"] == 1 and b["share_of_days_within_1_percent_either_way"] == pytest.approx(2 / 3)
    assert b["share_of_days_within_0_1_percent_either_way"] == pytest.approx(2 / 3)
    assert (b["days_off_either_way"], b["days_off_with_the_panel_higher"], b["days_off_by_month"]) == (1, 1, {"2022-08": 1})
    assert b["largest_ratio_of_users_stable_debt_to_the_tokens_supply"] == pytest.approx(3.0)
    # supply is compared where the debt figures agree, here on the first day only: 200 against 91 + 110
    assert crv["supplied"]["days"] == 1 and crv["supplied"]["median_abs_relative_difference"] == pytest.approx(1 / 201)
    assert crv["supplied"]["median_signed_relative_difference"] < 0 and crv["supplied"]["share_of_days_within_1_percent"] == 1.0
    weth = got["reserves"]["WETH"]
    assert weth["also_in_amm_market"] and weth["borrowed"]["median_abs_relative_difference"] == 0 and weth["supplied"]["days"] == 1
    sushi = got["reserves"]["xSUSHI"]                                # the series spells the symbol differently; nothing is borrowed
    assert sushi["days"] == 1 and "borrowed" not in sushi and sushi["supplied"]["median_abs_relative_difference"] == 0
    assert got["reserves"]["AMPL"]["not_comparable"]
    # the summary pools the reserves listed in the main market only, without the one the chain module does not model
    sm = got["summary"]
    assert (sm["reserves"], sm["days"], sm["within_1_percent"], sm["within_1_percent_either_way"], sm["matching_variable_debt_alone"]) == (1, 3, 1, 2, 1)
    assert (sm["off"], sm["off_with_the_panel_higher"], sm["days_off_by_month"]) == (1, 1, {"2022-08": 1})
    # supply pools every reserve the chain module models, the AMM-listed ones too: CRV, WETH and xSUSHI, one day each
    assert sm["supplied"] == {"reserves": 3, "days": 3, "within_1_percent": 3, "reserves_with_under_95_percent_of_days_within_1_percent": []}
    assert D.panel_vs_llama(str(panel), str(tmp_path / "absent.csv")) is None


def test_the_tables_are_rendered_from_the_saved_files_alone(tmp_path):
    """`--render-only` redoes w1_real.md with no replay. Here only the outside comparison is on disk."""
    out, panel = tmp_path / "out", tmp_path / "panel"
    out.mkdir()
    panel.mkdir()
    cmp_ = {"summary": {"what": "x", "reserves": 1, "days": 3, "within_1_percent": 1, "within_1_percent_either_way": 2,
                        "within_0_1_percent_either_way": 2, "matching_variable_debt_alone": 1, "off": 1, "off_with_the_panel_higher": 1,
                        "days_off_by_month": {"2022-08": 1},
                        "supplied": {"reserves": 2, "days": 40, "within_1_percent": 30, "reserves_with_under_95_percent_of_days_within_1_percent": ["CRV"]}},
            "reserves": {"CRV": {"days": 3, "also_in_amm_market": False, "not_comparable": False,
                                 "borrowed": {"days": 3, "median_abs_relative_difference": 0.1, "share_of_days_within_1_percent": 1 / 3,
                                              "days_matching_variable_debt_alone": 1, "share_of_days_within_1_percent_either_way": 2 / 3,
                                              "days_off_either_way": 1, "days_off_with_the_panel_higher": 1},
                                 "supplied": {"days": 1, "median_abs_relative_difference": 0.005, "share_of_days_within_1_percent": 1.0}},
                         "xSUSHI": {"days": 1, "also_in_amm_market": False, "not_comparable": False}}}
    (panel / "panel_vs_defillama.json").write_text(json.dumps(cmp_))
    text = D.render_markdown(str(out), str(panel))
    assert (out / "w1_real.md").read_text() == text
    assert "| CRV | 3 | 10.0000% | 33.3% | 1 | 66.7% | 1 (1) | 1 | 0.5000% | 100.0% |  |" in text
    assert "| xSUSHI | 0 | n/a | n/a | n/a | n/a | n/a | 0 | n/a | n/a |  |" in text
    assert "Within 1% either way: 2 (66.67%)" in text and "By month: 2022-08 1." in text
    assert "30 of 40 reserve-days within 1% (75.00%) over 2 reserves. Under 95% of days within 1%: CRV." in text
    assert "## Aave v2" not in text and "## Compound v2" not in text
