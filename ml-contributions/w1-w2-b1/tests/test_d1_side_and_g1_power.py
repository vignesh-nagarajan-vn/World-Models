"""The 2026-11-23 additions: the side extract (governance and DEX pool logs from
the same download), the CREATE2 pool addresses, and the pooled G1 tests."""
import os
import shutil
import sys

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

from wmcredit.data import aws_logs as A  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

from test_aws_logs import FLT, OTHER, POOL, ROWS, write_day  # noqa: E402


# ---- pool addresses ---------------------------------------------------------------------------------
def test_create2_gives_the_known_mainnet_weth_usdc_pools():
    """The three addresses were checked against real logs of 2022-06-13 (see d1_spec's comment)."""
    spec = d1_spec.build()
    und = {r.symbol: r.underlying for r in spec.aave_reserves}
    w, u = und["WETH"], und["USDC"]
    assert d1_spec.uniswap_v2_pair(w, u) == "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc"
    assert d1_spec.uniswap_v2_pair(u, w) == d1_spec.uniswap_v2_pair(w, u)           # order of the tokens does not matter
    assert d1_spec.uniswap_v3_pool(w, u, 500) == "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"
    assert d1_spec.uniswap_v3_pool(w, u, 3000) == "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8"


def test_dex_pools_cover_every_underlying_against_each_quote_at_every_tier():
    spec = d1_spec.build()
    pools = d1_spec.dex_pools(spec)
    tiers = len(d1_spec.UNISWAP_V3_FEES)
    weth_usdc = [p for p in pools.values() if {p["symbol0"], p["symbol1"]} == {"WETH", "USDC"}]
    assert len(weth_usdc) == 1 + tiers                                             # one v2 pair and one pool per v3 tier
    for p in pools.values():
        assert p["token0"] < p["token1"]                                           # Uniswap sorts the pair
        assert p["symbol0"] != p["symbol1"]


def test_governance_contracts_come_from_the_repositorys_files():
    g = d1_spec.governance_contracts()
    assert g["AaveGovernanceV2"] == "0xec568fffba86c094cf06b22134b23074dfe2252c"
    assert set(g) == {"AaveGovernanceV2", "CompoundGovernorAlpha", "CompoundGovernorBravo", "CompoundTimelock"}
    assert all(v == v.lower() and len(v) == 42 for v in g.values())


def test_the_main_filter_is_unchanged_by_the_side_extract():
    """The W1 replay's extract was made under this fingerprint; adding the side filter must not move it."""
    spec = d1_spec.build()
    assert spec.log_filter().fingerprint() == "afd0c3f9f9cc"
    side = d1_spec.side_filter(spec)
    assert side.fingerprint() != spec.log_filter().fingerprint()
    assert not side.topic0 and not side.transfer_parties


# ---- the side output ----------------------------------------------------------------------------------
def test_extract_days_writes_a_side_output_from_the_same_download(tmp_path):
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    days = []
    for i, date in enumerate(["2021-05-18", "2021-05-19"]):
        rows = [(r[0], r[1], r[2], r[3], r[4], r[5] + 1000 * i, r[6] + 86400 * i) for r in ROWS]
        size = write_day(str(bucket / f"{date}.parquet"), rows)
        days.append(A.DayFile(date, f"k/{date}", size))
    fetched = []

    def fetch(k, size, path):
        fetched.append(k)
        shutil.copy(str(bucket / (k.split("/")[1] + ".parquet")), path)

    side_flt = A.LogFilter(frozenset({OTHER}))
    out, side_out = str(tmp_path / "main"), str(tmp_path / "side")
    s = A.extract_days(days, out, FLT, connections=2, workers=0, max_buffered=2, log=lambda m: None, fetch=fetch, side=(side_out, side_flt))
    assert s["days"] == 2 and len(fetched) == 2                                    # one download per day serves both outputs
    main_rows = list(A.iter_rows(out))
    side_rows = list(A.iter_rows(side_out))
    assert len(main_rows) == 10                                                    # the main output is what it is without a side filter
    assert {r[5] for r in side_rows} == {OTHER} and len(side_rows) == 2 * sum(r[0] == OTHER for r in ROWS)
    assert A.read_manifest(side_out)["2021-05-18"]["filter"] == side_flt.fingerprint()
    # a second call finds both outputs done and downloads nothing
    assert A.extract_days(days, out, FLT, connections=2, workers=0, max_buffered=2, log=lambda m: None, fetch=fetch,
                          side=(side_out, side_flt))["days"] == 0
    assert len(fetched) == 2
    # a day whose side output is missing is done again
    os.remove(A.out_path(side_out, "2021-05-19"))
    assert A.extract_days(days, out, FLT, connections=2, workers=0, max_buffered=2, log=lambda m: None, fetch=fetch,
                          side=(side_out, side_flt))["days"] == 1


# ---- pooled G1 tests ----------------------------------------------------------------------------------
def _events(n, shift, rng, outcomes=("borrow_growth", "liq_volume", "position", "utilization")):
    from run_g1_power import EXPECTED_DIRECTION
    evs = []
    for i in range(n):
        null = {o: rng.standard_t(3, size=200) for o in outcomes}
        sign = 1.0 if i % 2 else -1.0
        eff = {o: float(rng.standard_t(3) + shift * null[o].std(ddof=1) * EXPECTED_DIRECTION[o] * sign) for o in outcomes}
        evs.append({"date": f"d{i}", "asset": "X", "wind_down": False, "null": null, "sign": sign, "observed": {o: 0.0 for o in outcomes},
                    "effect": eff})
    return evs


def test_pooled_scores_are_bounded_and_ranked():
    from run_g1_power import _score
    w = np.sort(np.arange(200.0))
    s = _score(w, np.array([-1e9, 99.5, 1e9]))
    assert s[0] < 0 < s[2] and abs(s[1]) < 0.01
    assert np.all(np.abs(s) < 3.0)                                                 # one outlier cannot dominate a mean over events


def test_pooled_test_is_calibrated_under_the_null_and_finds_a_shift():
    from run_g1_power import pooled_tests
    rng = np.random.default_rng(3)
    p_null = [pooled_tests(_events(25, 0.0, rng, outcomes=("position",)), 1000, np.random.default_rng(k), deltas=(0.0,))
              ["position"]["directional_score"]["p"] for k in range(40)]
    assert np.mean(np.array(p_null) < 0.05) <= 0.15 and 0.35 < np.mean(p_null) < 0.65
    loud = pooled_tests(_events(25, 1.5, rng), 2000, np.random.default_rng(0))
    for o in loud:
        assert loud[o]["directional_score"]["p"] < 0.01
        assert loud[o]["directional_score"]["mde80"] is not None and loud[o]["directional_score"]["mde80"] <= 1.0


def test_holm_steps_down():
    from run_g1_compound import holm
    assert holm({"a": 0.01, "b": 0.015, "c": 0.024, "d": 0.3}, 0.05) == {"a": True, "b": True, "c": True, "d": False}
    assert holm({"a": 0.01, "b": 0.02, "c": 0.021, "d": 0.3}, 0.05) == {"a": True, "b": False, "c": False, "d": False}
    assert holm({"a": 0.2, "b": 0.001}, 0.05) == {"b": True, "a": False}


def test_the_confirmatory_protocol_is_the_frozen_one():
    import run_g1_compound as R
    proto = R._check_protocol()
    assert proto["window_days"] == 7 and proto["frozen_on"] == "2026-11-23"
