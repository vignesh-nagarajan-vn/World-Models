"""The Compound v2 position panel (wmcredit/eval/compound_panel.py) on a logged
history from `chain_fixtures.compound_scenario`: the engine runs the actions,
the fixture writes the logs, the chain module rebuilds the state, and the
panel's numbers must equal what the engine's own state gives."""
import numpy as np
import pytest

import chain_fixtures as F
from wmcredit.eval.compound_panel import CompoundPositionPanel
from wmcredit.protocol import compound_chain as K

E18 = 10**18


@pytest.fixture(scope="module")
def run():
    w = F.compound_scenario()
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    panel = CompoundPositionPanel(state)
    rep = K.replay(w.rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    return w, state, panel, rep


def _last(panel, asset):
    rows = [r for r in panel.rows if r["asset"] == asset]
    return rows[-1]


def test_one_row_per_day_per_market_and_one_for_the_market(run):
    w, state, panel, _ = run
    days = sorted({r["date"] for r in panel.rows})
    assert len(days) >= 2
    for d in days:
        assets = [r["asset"] for r in panel.rows if r["date"] == d]
        assert sorted(assets) == sorted(list(w.ctokens) + ["ALL"])
    import datetime as dt
    first, last = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
    assert len(days) == (last - first).days + 1          # no calendar day is skipped


def test_market_rows_are_the_engines_totals(run):
    w, state, panel, _ = run
    for sym, m in w.comp.markets.items():
        r = _last(panel, sym)
        unit = 10.0 ** m.underlying_decimals
        assert r["supplied"] == pytest.approx((m.cash + m.total_borrows - m.total_reserves) / unit, rel=1e-12)
        assert r["borrowed_variable"] == pytest.approx(m.total_borrows / unit, rel=1e-12)
        assert r["ltv_bps"] == r["lt_bps"] == round(m.collateral_factor / E18 * 1e4)
        assert r["borrowed_stable"] == 0.0


def test_eth_price_and_values_follow_the_view_oracle(run):
    w, state, panel, _ = run
    m = _last(panel, "ALL")
    assert m["eth_usd"] == pytest.approx(w.usd6["cETH"] / 1e6)
    for sym in w.ctokens:
        assert _last(panel, sym)["price_eth"] == pytest.approx((w.usd6[sym] / 1e6) / (w.usd6["cETH"] / 1e6), rel=1e-9)


def _engine_positions(w):
    """Each borrower's (collateral-factor weighted collateral, raw collateral, debt) in ETH from the engine's state."""
    eth = w.usd6["cETH"] / 1e6
    out = {}
    users = {u for m in w.comp.markets.values() for u, b in m.account_borrows.items() if b.principal}
    for u in users:
        cv = raw = debt = 0.0
        for sym, m in w.comp.markets.items():
            px = w.usd6[sym] / 1e6 / eth / 10.0 ** m.underlying_decimals
            debt += m.borrow_balance_stored(u) * px
            if sym in w.comp.account_assets.get(u, []):
                v = m.account_tokens.get(u, 0) * m.exchange_rate_stored() / E18 * px
                raw += v
                cv += v * m.collateral_factor / E18
        out[u] = (cv, raw, debt)
    return out


def test_position_statistics_are_the_engines(run):
    w, state, panel, _ = run
    pos = {u: p for u, p in _engine_positions(w).items() if p[2] >= 0.01}
    solvent = {u: p for u, p in pos.items() if p[1] >= p[2]}
    m = _last(panel, "ALL")
    assert m["n_borrowers"] == len(solvent)
    assert m["n_insolvent"] == len(pos) - len(solvent)
    cr = np.array([min(p[1] / p[2], 10.0) for p in solvent.values()])
    hf = np.array([min(p[0] / p[2], 10.0) for p in solvent.values()])
    assert m["cr_q50"] == pytest.approx(float(np.quantile(cr, 0.5)), rel=1e-9)
    assert m["hf_q05"] == pytest.approx(float(np.quantile(hf, 0.05)), rel=1e-9)
    assert m["solvent_debt_eth"] == pytest.approx(sum(p[2] for p in solvent.values()), rel=1e-9)


def test_debt_backed_splits_each_borrowers_debt_over_their_collateral(run):
    w, state, panel, _ = run
    m = _last(panel, "ALL")
    backed = sum(_last(panel, s)["debt_backed_eth"] for s in w.ctokens)
    assert backed == pytest.approx(m["solvent_debt_eth"], rel=1e-9)


def test_liquidation_flows_are_counted_on_the_collateral_and_the_borrowed_market(run):
    w, state, panel, rep = run
    tot = lambda sym, k: sum(r[k] for r in panel.rows if r["asset"] == sym)
    # the scenario seizes cETH three times, cWBTC once and cDAI once; repays cUSDC twice and cDAI three times
    assert (tot("cETH", "n_liq_collateral"), tot("cWBTC", "n_liq_collateral"), tot("cDAI", "n_liq_collateral")) == (3, 1, 1)
    assert (tot("cUSDC", "n_liq_debt"), tot("cDAI", "n_liq_debt")) == (2, 3)
    assert tot("cUSDC", "liq_debt") == pytest.approx(35_000.0)
    assert tot("cETH", "liq_collateral") > 0


def test_a_zero_collateral_factor_still_counts_as_collateral_in_the_ratio_only():
    w = F.compound_scenario()
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(w.ctokens))
    panel = CompoundPositionPanel(state)
    K.replay(w.rows, state, on_block_time=panel.on_block_time)
    state.comp.markets["cWBTC"].collateral_factor = 0           # as after a wind-down
    panel.snapshot("2099-01-01", 0)
    r = [x for x in panel.rows if x["date"] == "2099-01-01" and x["asset"] == "cWBTC"][0]
    if r["n_collateral_borrowers"]:
        assert r["cr_q05"] > 0 and r["hf_q05"] < r["cr_q05"]
