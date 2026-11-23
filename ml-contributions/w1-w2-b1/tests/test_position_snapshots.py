"""Position snapshots (wmcredit/eval/position_snapshots.py): the matrices the
liquidation map is built from, checked against the engines that wrote the
logged histories, and against the daily panels that read the same state."""
import numpy as np
import pytest

import chain_fixtures as F
from wmcredit.eval.compound_panel import CompoundPositionPanel
from wmcredit.eval.position_panel import PositionPanel, _day_end
from wmcredit.eval.position_snapshots import PositionSnapshot, SnapshotTaker, aave_snapshot, compound_snapshot
from wmcredit.protocol import aave_chain as C
from wmcredit.protocol import compound_chain as K
from wmcredit.protocol import fast

E18 = 10**18


def test_compound_snapshot_is_the_engines_state(tmp_path):
    w = F.compound_scenario()
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    K.replay(w.rows, state)
    s = compound_snapshot(state, 1, 0)
    eth = w.usd6["cETH"] / 1e6
    for i, u in enumerate(s.users):
        for j, sym in enumerate(s.assets):
            m = w.comp.markets[sym]
            assert s.debt[i, j] == pytest.approx(m.borrow_balance_stored(u) / 10.0 ** m.underlying_decimals, rel=1e-12)
            want = (m.account_tokens.get(u, 0) * m.exchange_rate_stored() / E18 / 10.0 ** m.underlying_decimals
                    if sym in w.comp.account_assets.get(u, []) else 0.0)
            assert s.collateral[i, j] == pytest.approx(want, rel=1e-12, abs=1e-18)
    for j, sym in enumerate(s.assets):
        assert s.price[j] == pytest.approx((w.usd6[sym] / 1e6) / eth, rel=1e-9)
        assert s.lt[j] == w.comp.markets[sym].collateral_factor / E18
    assert s.close_factor == w.comp.close_factor / E18
    # round trip through the file
    path = str(tmp_path / "s.npz")
    s.save(path)
    t = PositionSnapshot.load(path)
    assert t.users == s.users and np.array_equal(t.collateral, s.collateral) and t.assets == s.assets


def test_compound_snapshot_agrees_with_the_panel_on_solvent_debt():
    w = F.compound_scenario()
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    panel = CompoundPositionPanel(state)
    K.replay(w.rows, state, on_block_time=panel.on_block_time)
    panel.snapshot("2099-01-01", 0)
    m = [r for r in panel.rows if r["date"] == "2099-01-01" and r["asset"] == "ALL"][0]
    s = compound_snapshot(state, 1, 0)
    dv = (s.debt * s.price).sum(1)
    cv = (s.collateral * s.price).sum(1)
    keep = (dv >= 0.01) & (cv >= dv)
    assert dv[keep].sum() == pytest.approx(m["solvent_debt_eth"], rel=1e-9)
    assert keep.sum() == m["n_borrowers"]


def test_aave_snapshot_agrees_with_the_panel():
    w = F.aave_scenario()
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    panel = PositionPanel(state)
    C.replay(w.rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    m = max((r for r in panel.rows if r["asset"] == "ALL"), key=lambda r: (r["n_borrowers"], r["date"]))
    assert m["n_borrowers"] >= 2
    now = _day_end(m["date"])
    ref = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    C.replay([r for r in w.rows if r[C.TS] <= now], ref)
    s = aave_snapshot(ref, 1, now)
    dv = (s.debt * np.nan_to_num(s.price)).sum(1)
    cv = (s.collateral * np.nan_to_num(s.price) * (s.lt > 0)).sum(1)
    keep = (dv >= 0.01) & (cv >= dv)
    assert dv[keep].sum() == pytest.approx(m["solvent_debt_eth"], rel=1e-9)
    hf = np.minimum((s.collateral * np.nan_to_num(s.price) * s.lt).sum(1)[keep] / dv[keep], 10.0)
    assert np.quantile(hf, 0.5) == pytest.approx(m["hf_q50"], rel=1e-9)


def test_the_liquidation_drop_of_a_snapshot_is_where_the_health_factor_reaches_one():
    w = F.compound_scenario()
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    K.replay(w.rows, state)
    s = compound_snapshot(state, 1, 0)
    j = s.assets.index("cETH")
    x = fast.liquidation_drop(s.collateral, s.debt, s.price, s.lt, asset=j)
    for i in np.flatnonzero(np.isfinite(x)):
        p = s.price.copy()
        p[j] *= np.exp(-x[i])
        hf = (s.collateral[i] * p * s.lt).sum() / (s.debt[i] * p).sum()
        assert hf == pytest.approx(1.0, rel=1e-9)


def test_the_taker_snapshots_before_the_target_blocks_logs(tmp_path):
    w = F.compound_scenario()
    blocks = sorted({r[K.BLOCK] for r in w.rows})
    target = blocks[len(blocks) // 2]
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    taker = SnapshotTaker(state, [target], compound_snapshot, str(tmp_path), "c")
    K.replay(taker.watch(w.rows), state, on_block_time=taker.on_block_time)
    assert len(taker.written) == 1 and taker.written[0]["first_block_after"] == target
    # the same state as a replay of every log before the target block
    ref = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    K.replay([r for r in w.rows if r[K.BLOCK] < target], ref)
    a = PositionSnapshot.load(str(tmp_path / f"c_{target}.npz"))
    b = compound_snapshot(ref, target, 0)
    assert a.users == b.users and np.allclose(a.debt, b.debt) and np.allclose(a.collateral, b.collateral)


def test_the_group_shock_on_one_asset_is_the_fast_layers_drop_and_summaries_add_up():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("run_real_maps", os.path.join(os.path.dirname(__file__), "..", "experiments", "run_real_maps.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    w = F.compound_scenario()
    blocks = sorted({r[K.BLOCK] for r in w.rows})
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    K.replay([r for r in w.rows if r[K.BLOCK] < blocks[len(blocks) // 2]], state)
    s = compound_snapshot(state, 1, 0)
    j = s.assets.index("cETH")
    a = M.group_drop(s.collateral, s.debt, s.price, s.lt, [j])
    b = fast.liquidation_drop(s.collateral, s.debt, s.price, s.lt, asset=j)
    clean = lambda x: np.nan_to_num(x, posinf=9.0, neginf=-9.0, nan=7.0)
    assert np.allclose(clean(a), clean(b))
    r = M.summarize(s)
    for shock in ("eth", "crypto"):
        m = [r["shocks"][shock][f"mass_within_{d}pct_eth"] for d in (5, 10, 20, 30)]
        assert m == sorted(m)                                                      # mass within a larger drop is never smaller
