"""Replay harness: an engine-generated history replays with every liquidation
matched; a perturbed rule (bonus, incentive, close factor) breaks the match,
so the check can fail."""
import copy

import pytest

from wmcredit.data.synthetic_history import aave_history, compound_history
from wmcredit.protocol.replay import Replayer


@pytest.mark.parametrize("seed", [4, 5, 7])
def test_aave_replay_matches_every_liquidation(seed):
    events, _ = aave_history(seed=seed)
    n_liq = sum(e["type"] == "liquidation_call" for e in events)
    assert n_liq >= 5, "history should contain liquidations"
    rep = Replayer(stop_on_error=True).run(events)
    s = rep.summary()
    assert s["liquidations"] == n_liq and s["all_ok"] == n_liq and s["errors"] == 0


@pytest.mark.parametrize("seed", [4, 5, 7])
def test_compound_replay_matches_every_liquidation_and_accrual(seed):
    events, _ = compound_history(seed=seed)
    n_liq = sum(e["type"] == "liquidate" for e in events)
    assert n_liq >= 5
    rep = Replayer(stop_on_error=True).run(events)
    s = rep.summary()
    assert s["liquidations"] == n_liq and s["all_ok"] == n_liq
    assert s["accrual_checks"] > 0 and s["accrual_mismatches"] == 0 and s["errors"] == 0


def test_negative_control_wrong_bonus_is_detected():
    events, _ = aave_history(seed=5)
    bad = copy.deepcopy(events)
    for e in bad:
        if e["type"] == "reserve_init" and e["asset"] == "WETH":
            e["bonus"] = 10600          # 6% instead of 5%
    rep = Replayer().run(bad)
    s = rep.summary()
    assert s["amount_match"] < s["liquidations"]


def test_negative_control_wrong_incentive_and_close_factor():
    events, _ = compound_history(seed=5)
    bad = copy.deepcopy(events)
    first = next(i for i, e in enumerate(bad) if e["type"] == "mint")
    bad.insert(first, {"protocol": "compound_v2", "block": bad[first]["block"], "timestamp": bad[first]["timestamp"],
                       "type": "param", "parameter": "liquidation_incentive", "new": 110 * 10**16})
    s = Replayer().run(bad).summary()
    assert s["amount_match"] < s["liquidations"]
    bad2 = copy.deepcopy(events)
    bad2.insert(first, {"protocol": "compound_v2", "block": bad2[first]["block"], "timestamp": bad2[first]["timestamp"],
                        "type": "param", "parameter": "close_factor", "new": 4 * 10**17})
    s2 = Replayer().run(bad2).summary()
    assert s2["close_factor_ok"] < s2["liquidations"]


def test_jsonl_roundtrip(tmp_path):
    import json
    events, _ = aave_history(seed=3, steps=20)
    p = tmp_path / "h.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in events))
    s = Replayer.from_jsonl(str(p)).summary()
    assert s["errors"] == 0 and s["events"] == len(events)
