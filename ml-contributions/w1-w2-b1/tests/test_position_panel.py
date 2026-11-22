"""The daily position panel (wmcredit/eval/position_panel.py) and the G1 run on
it (experiments/run_g1_positions.py).

The panel is checked against the engine that produced the history: its totals,
health-factor quantiles and flows must be the engine's. The G1 run is checked
on panels built by hand, where the answer is known.
"""
import datetime as dt
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

import chain_fixtures as F
from wmcredit.eval.outcome_check import G1_DEFAULTS
from wmcredit.eval.position_panel import ASSET_COLUMNS, FLOW_COLUMNS, MARKET_COLUMNS, PositionPanel, _day_end, market_outcomes
from wmcredit.protocol import aave_chain as C
from wmcredit.protocol.fixedpoint import UINT256_MAX

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_g1_positions", os.path.join(HERE, "..", "experiments", "run_g1_positions.py"))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def panel_of(world, rows=None, **kw):
    state = C.AaveChainState(world.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    panel = PositionPanel(state, **kw)
    C.replay(world.rows if rows is None else rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    return state, panel, panel.frame()


# ---- the panel against the engine ----------------------------------------------------------------------
def test_one_row_per_calendar_day_per_reserve_and_one_for_the_market():
    w = F.aave_scenario()
    _, panel, df = panel_of(w)
    m = df[df.asset == "ALL"]
    days = pd.date_range(m.date.iloc[0], m.date.iloc[-1], freq="D").strftime("%Y-%m-%d").tolist()
    assert m.date.tolist() == days and len(days) > 60                # days with no log are there too
    assert set(df.asset) == {"ALL", "WETH", "USDC", "DAI", "LINK"}
    assert all(len(df[df.asset == a]) == len(days) for a in ("WETH", "USDC", "DAI", "LINK"))
    assert set(MARKET_COLUMNS + FLOW_COLUMNS) <= set(m.columns) and set(ASSET_COLUMNS + FLOW_COLUMNS) <= set(df.columns)
    first = dt.date.fromisoformat(days[0])
    assert dt.datetime.fromtimestamp(w.rows[0][C.TS], dt.timezone.utc).date() == first
    assert _day_end("2021-02-07") == int(dt.datetime(2021, 2, 8, tzinfo=dt.timezone.utc).timestamp()) - 1


def three_borrowers():
    """One healthy borrower, one liquidatable but solvent, one whose collateral is worth less than the debt."""
    w = F.LoggedAave()
    eth = 10**18
    lender, b1, b2, b3 = (F.addr(i) for i in (1, 2, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    w.set_price("WETH", eth)
    w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 5_000_000 * eth)
    for b, amount, stable in ((b1, 100_000, False), (b2, 150_000, True), (b3, 158_000, False)):
        w.deposit(b, "WETH", 100 * eth)
        w.borrow(b, "DAI", amount * eth, stable=stable)
    w.mine(86_400 * 3)
    w.set_price("DAI", 64 * 10**13)
    w.mine(86_400)
    w.deposit(lender, "DAI", eth)
    return w


def test_the_last_day_is_the_engines_state_at_that_days_last_second():
    w = three_borrowers()
    _, panel, df = panel_of(w)
    last = df[df.asset == "ALL"].iloc[-1]
    now = _day_end(last.date)
    pool = w.pool
    pool.now = now
    debt_eth = solvent_debt = bad_debt = coll_eth = 0.0
    hfs, n, n_bad = [], 0, 0
    users = {u for r in pool.reserves.values() for u in list(r.scaled_variable_debt) + list(r.stable_debt)}
    for u in users:
        d = pool.user_account_data(u)
        debt_eth += d.total_debt_eth / 1e18
        if d.total_debt_eth / 1e18 < 0.01:
            continue
        if d.total_collateral_eth < d.total_debt_eth:                 # bad debt: collateral worth less than the debt
            n_bad += 1
            bad_debt += d.total_debt_eth / 1e18
            continue
        n += 1
        solvent_debt += d.total_debt_eth / 1e18
        coll_eth += d.total_collateral_eth / 1e18
        hfs.append(min(d.health_factor / 1e18 if d.health_factor != UINT256_MAX else 10.0, 10.0))
    assert (last.n_borrowers, last.n_insolvent) == (n, n_bad) == (2, 1)
    assert last.n_unpriced == 0 and last.n_unsupported == 0
    assert last.total_debt_eth == pytest.approx(debt_eth, rel=1e-9) and last.total_collateral_eth == pytest.approx(coll_eth, rel=1e-9)
    assert last.solvent_debt_eth == pytest.approx(solvent_debt, rel=1e-9) and last.insolvent_debt_eth == pytest.approx(bad_debt, rel=1e-9)
    assert last.hf_q05 == pytest.approx(np.quantile(hfs, 0.05), rel=1e-9) and last.hf_q50 == pytest.approx(np.quantile(hfs, 0.5), rel=1e-9)
    assert sorted(round(h, 2) for h in hfs) == [0.86, 1.29]          # one of the two is liquidatable; the bad debt is not among them
    # the same two borrowers without the threshold weight: collateral value over debt
    assert last.cr_q05 == pytest.approx(np.quantile([h / 0.825 for h in hfs], 0.05), rel=1e-9)
    # and the health factor over all three, the bad debt included
    assert last.hf_q05_all < min(hfs) and last.hf_q05_all == pytest.approx(np.quantile(sorted(hfs) + [100 * 0.825 / (158_000 * 64e-5)], 0.05), rel=1e-3)
    assert last.debt_share_hf_below_1_1 == pytest.approx(max(d for d in [solvent_debt - 64.0, 64.0]) / solvent_debt, rel=1e-3)
    supply_eth = sum(sum(r.atoken_balance(u, now) for u in r.scaled_atoken) * pool.prices[a] / 10 ** r.config.decimals / 1e18 for a, r in pool.reserves.items())
    assert last.total_supply_eth == pytest.approx(supply_eth, rel=1e-9) and last.utilization == pytest.approx(debt_eth / supply_eth, rel=1e-9)
    weth = df[df.asset == "WETH"].iloc[-1]
    assert weth.n_collateral_borrowers == 2 and weth.collateral_in_use == pytest.approx(200) and weth.collateral_hf_below_1 == pytest.approx(100)
    assert weth.cr_q05 == pytest.approx(last.cr_q05) and weth.hf_q05 == pytest.approx(last.hf_q05) and weth.hf_q05_all == pytest.approx(last.hf_q05_all)
    assert weth.debt_backed_eth == pytest.approx(solvent_debt, rel=1e-9)
    # the day before the fall nobody is under water
    before = df[df.asset == "ALL"].iloc[-3]
    assert (before.n_borrowers, before.n_insolvent) == (3, 0) and before.hf_q05 > 1


def test_reserve_rows_are_the_engines_balances_and_configuration():
    w = F.aave_scenario()
    _, panel, df = panel_of(w)
    pool = w.pool
    now = _day_end(df.date.iloc[-1])
    pool.now = now
    # per reserve: tokens supplied and borrowed, and the configuration
    link = df[df.asset == "LINK"].iloc[-1]
    r = pool.reserves[w.a("LINK")]
    assert link.supplied == pytest.approx(sum(r.atoken_balance(u, now) for u in r.scaled_atoken) / 1e18, rel=1e-12)
    assert (link.ltv_bps, link.lt_bps, link.bonus_bps) == (7000, 7500, 11000) and link.price_eth == pytest.approx(6e-3)
    usdc = df[df.asset == "USDC"].iloc[-1]
    ru = pool.reserves[w.a("USDC")]
    assert usdc.borrowed_variable == pytest.approx(sum(ru.variable_debt_balance(u, now) for u in ru.scaled_variable_debt) / 1e6, rel=1e-9)
    assert usdc.borrowed_stable == pytest.approx(sum(ru.stable_debt_balance(u, now) for u in ru.stable_debt) / 1e6, rel=1e-9)
    assert usdc.borrowed_stable > 0 and usdc.borrowed_variable > 0
    # the token's own total, which compounds at the average rate: close to the users' sum here, and not the same number
    assert usdc.stable_token_supply == pytest.approx(ru.stable_total_supply(now) / 1e6, rel=1e-9)
    assert usdc.stable_token_supply == pytest.approx(usdc.borrowed_stable, rel=1e-3)


def test_the_stable_tokens_total_can_sit_below_what_users_owe():
    """The stable debt token zeroes its total supply when a repayment trips its rounding guard, whoever still owes.
    The panel writes both figures: what users owe, and what a reader of the token's total supply sees."""
    w = F.LoggedAave()
    eth = 10**18
    lender, a, b, v = (F.addr(i) for i in (1, 2, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    w.set_price("WETH", eth)
    w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 1_000_000 * eth)
    for u in (a, b, v):
        w.deposit(u, "WETH", 10_000 * eth)
    w.borrow(b, "DAI", 2_000 * eth, stable=True)                     # at the rate of an idle reserve
    w.borrow(v, "DAI", 850_000 * eth)
    w.borrow(a, "DAI", 30_000 * eth, stable=True)                    # at a far higher rate
    w.mine(300 * 86400)
    w.repay(a, "DAI", None, stable=True)                             # trips the guard: the token's supply goes to zero
    r = w.pool.reserves[w.a("DAI")]
    assert r.stable_principal_supply == 0 and r.stable_debt[b].principal == 2_000 * eth
    w.mine(86400)
    w.deposit(lender, "DAI", eth)                                    # a log on a later day closes the day of the repayment
    _, _, df = panel_of(w)
    day = dt.datetime.fromtimestamp(w.rows[-1][C.TS] - 86400, dt.timezone.utc).date().isoformat()
    dai = df[(df.asset == "DAI") & (df.date == day)].iloc[0]
    assert dai.stable_token_supply == 0 and dai.borrowed_stable == pytest.approx(2_000, rel=1e-6)


def test_debt_backed_splits_each_borrowers_debt_over_their_collateral():
    w = F.aave_scenario()
    _, panel, df = panel_of(w)
    for date in df.date.unique()[-3:]:
        day = df[df.date == date]
        market = day[day.asset == "ALL"].iloc[0]
        # every solvent borrower's debt is assigned to some collateral asset, so the parts add up to their total
        assert day[day.asset != "ALL"].debt_backed_eth.sum() == pytest.approx(market.solvent_debt_eth, rel=1e-9)
        assert market.solvent_debt_eth + market.insolvent_debt_eth <= market.total_debt_eth * (1 + 1e-9)
        assert (day[day.asset != "ALL"].collateral_hf_below_1 <= day[day.asset != "ALL"].collateral_in_use + 1e-9).all()
        assert (day[day.asset != "ALL"].collateral_hf_below_1 <= day[day.asset != "ALL"].collateral_hf_below_1_1 + 1e-9).all()


def test_flows_are_the_days_actions():
    w = F.aave_scenario()
    _, panel, df = panel_of(w)
    liq = [r for r in w.rows if r[C.ADDR] == F.POOL and r[C.T0] == C.T_LIQ]
    link = df[df.asset == "LINK"]
    seized = sum(C._w(r[C.DATA], 1) for r in liq if C._a(r[C.T1]) == w.a("LINK")) / 1e18
    assert link.liq_collateral.sum() == pytest.approx(seized, rel=1e-12) and link.n_liq_collateral.sum() == 3
    dai = df[df.asset == "DAI"]
    assert dai.liq_debt.sum() == pytest.approx(sum(C._w(r[C.DATA], 0) for r in liq if C._a(r[C.T2]) == w.a("DAI")) / 1e18, rel=1e-12)
    usdc = df[df.asset == "USDC"]
    assert usdc.deposit.sum() == pytest.approx(3_000_000) and usdc.n_borrow.sum() == 4 and usdc.flashloan.sum() == pytest.approx(500_000)
    m = df[df.asset == "ALL"]
    assert m.n_liq_debt.sum() == 7 and (m.n_liq_debt > 0).sum() == 2    # the liquidations fall on two days
    quiet = m[m.date == m.date.iloc[10]].iloc[0]
    assert quiet.n_deposit == 0 and quiet.liq_debt == 0                  # a day with no log has no flow


def test_a_start_date_and_an_unpriced_asset():
    w = F.aave_scenario()
    _, _, full = panel_of(w)
    start = full.date.unique()[40]
    _, _, late = panel_of(w, start=start)
    assert late.date.min() == start and len(late) == len(full[full.date >= start])
    cols = ["total_debt_eth", "hf_q05", "utilization", "liq_debt"]
    a, b = full[(full.asset == "ALL") & (full.date >= start)], late[late.asset == "ALL"]
    assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)
    # without LINK prices its borrowers cannot be valued: they are counted, not guessed
    link_aggs = set(w.aggregator[w.a("LINK")])
    rows = [r for r in w.rows if not (r[C.T0] == C.T_ANSWER and r[C.ADDR] in link_aggs)]
    _, _, df = panel_of(w, rows)
    m = df[df.asset == "ALL"].iloc[-10]
    ref = full[full.asset == "ALL"].iloc[-10]
    assert m.n_unpriced >= 2 and np.isnan(df[df.asset == "LINK"].price_eth.iloc[-10])
    assert m.n_borrowers + m.n_insolvent + m.n_unpriced == ref.n_borrowers + ref.n_insolvent


def test_positions_on_an_unsupported_reserve_are_counted_apart():
    w = F.aave_scenario()
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, unsupported=[w.a("LINK")])
    panel = PositionPanel(state)
    C.replay(w.rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    df = panel.frame()
    _, _, full = panel_of(w)
    day = -10
    m, ref = df[df.asset == "ALL"].iloc[day], full[full.asset == "ALL"].iloc[day]
    assert m.n_unsupported >= 2 and m.n_unpriced == 0
    assert m.n_borrowers + m.n_insolvent + m.n_unsupported == ref.n_borrowers + ref.n_insolvent
    assert df[df.asset == "LINK"].collateral_in_use.iloc[day] == 0     # nobody on that reserve enters the statistics


def test_market_outcomes_are_the_series_the_outcome_check_reads():
    w = F.aave_scenario()
    _, _, df = panel_of(w)
    with pytest.raises(ValueError):
        market_outcomes(df, value="tokens")
    out = market_outcomes(df, value="eth")                           # the fixture posts no ETH/USD price
    T = len(df[df.asset == "ALL"])
    assert set(G1_DEFAULTS["outcomes"]) <= set(out) and all(len(out[k]) == T for k in G1_DEFAULTS["outcomes"])
    assert out["borrow_growth"][0] == 0 and out["liq_volume"].sum() > 0 and out["dates"][0] == df.date.min()
    debt = df[df.asset == "ALL"].solvent_debt_eth.to_numpy()
    k = int(np.flatnonzero(debt > 0)[5])
    assert out["borrow_growth"][k + 1] == pytest.approx(np.log(debt[k + 1] / debt[k]))
    # valued in dollars, the growth of the debt is its growth in ETH plus the move of ETH
    df2 = df.copy()
    usd = 2_000.0 * np.exp(0.01 * np.arange(T))
    df2.loc[df2.asset == "ALL", "eth_usd"] = usd
    out2 = market_outcomes(df2)
    assert out2["borrow_growth"][k + 1] == pytest.approx(np.log(debt[k + 1] / debt[k]) + 0.01)
    assert np.array_equal(out2["liq_volume"], out["liq_volume"])
    assert "cr_q05" in out2 and "hf_q05_all" in out2 and len(out2["cr_q05"]) == T
    # the growth is that of the solvent debt: bad debt added to the total does not enter
    df3 = df2.copy()
    df3.loc[df3.asset == "ALL", "total_debt_eth"] = df3.loc[df3.asset == "ALL", "total_debt_eth"] * np.exp(0.05 * np.arange(T))
    assert np.allclose(market_outcomes(df3)["borrow_growth"], out2["borrow_growth"])


# ---- the G1 run on hand-made panels ---------------------------------------------------------------------
DAYS = pd.date_range("2021-01-01", periods=700, freq="D").strftime("%Y-%m-%d").tolist()


def flat_asset(symbol, rng, shift_day=None, shift=0.0, listed=0, column="cr_q05", liq=None):
    """A quiet reserve; `column` (one of the three position statistics) drops by `shift` from `shift_day` on."""
    level = {"cr_q05": 1.9 + 0.02 * rng.standard_normal(len(DAYS)), "hf_q05": 1.5 + 0.02 * rng.standard_normal(len(DAYS)),
             "hf_q05_all": 0.4 + 0.02 * rng.standard_normal(len(DAYS))}
    if shift_day is not None:
        level[column][shift_day:] += shift
    debt = 1_000 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(DAYS))))
    rows = []
    for i, d in enumerate(DAYS):
        if i < listed:
            continue
        rows.append({"date": d, "asset": symbol, "supplied": 10_000 + 5 * rng.standard_normal(), "borrowed_variable": 2_000 + rng.standard_normal(), "borrowed_stable": 0.0,
                     "collateral_in_use": 5_000.0 + i, "debt_backed_eth": debt[i], "cr_q05": level["cr_q05"][i], "hf_q05": level["hf_q05"][i],
                     "hf_q05_all": level["hf_q05_all"][i], "liq_collateral": abs(rng.standard_normal()) if liq is None else liq[i]})
    return rows


def test_one_asset_series_and_its_edge_cases():
    rng = np.random.default_rng(0)
    assets = pd.DataFrame(flat_asset("AAA", rng, listed=100))
    s = G.asset_series(assets, "AAA", DAYS)
    assert not s["listed"][:100].any() and s["listed"][100:].all() and np.isnan(s["position"][:100]).all()
    assert np.isnan(s["borrow_growth"][100]) and np.isfinite(s["borrow_growth"][101:]).all()
    # seized that day over the collateral posted the day before, not the same day
    assert s["liq_volume"][200] == pytest.approx(assets.liq_collateral.iloc[100] / (5_000.0 + 199))
    assert s["utilization"][150] == pytest.approx(assets.borrowed_variable.iloc[50] / assets.supplied.iloc[50])
    assert G.asset_series(assets, "ZZZ", DAYS) is None
    # the position outcome is the column the reading names
    assert np.array_equal(G.asset_series(assets, "AAA", DAYS, position="hf_q05")["position"][100:], assets.hf_q05.to_numpy())
    assert np.array_equal(s["position"][100:], assets.cr_q05.to_numpy())
    # with a dollar price the debt growth includes the move of ETH
    usd = 2_000 * np.exp(0.01 * np.arange(len(DAYS)))
    assert np.allclose(G.asset_series(assets, "AAA", DAYS, eth_usd=usd)["borrow_growth"][101:], s["borrow_growth"][101:] + 0.01)


def test_a_shift_at_the_event_is_found_and_a_quiet_event_is_not():
    cfg = dict(G1_DEFAULTS, pre_days=7, post_days=7)
    rng = np.random.default_rng(1)
    hit = G.asset_series(pd.DataFrame(flat_asset("AAA", rng, shift_day=400, shift=-0.3)), "AAA", DAYS)
    r = G.test_event(hit, 400, [400], cfg)
    assert r["tested"] and r["n_outcomes"] == 4 and r["outcomes"]["position"]["effect"] == pytest.approx(-0.3, abs=0.03)
    floor = 1 / (r["outcomes"]["position"]["placebos"] + 1)
    assert r["outcomes"]["position"]["p"] == pytest.approx(floor)
    # Bonferroni over the four outcomes: four times the smallest p, here the position outcome's
    assert r["p_bonferroni"] == pytest.approx(4 * floor) and r["smallest_attainable_p"] == pytest.approx(4 * floor) and r["p_bonferroni"] <= 0.05
    assert abs(r["outcomes"]["position"]["effect_over_noise"]) > 5 and "supply_growth" in r["outcomes"]
    # with nothing at the event the Bonferroni p is at most 0.10 about one time in ten, not more
    low = 0
    for seed in range(40):
        quiet = G.asset_series(pd.DataFrame(flat_asset("BBB", np.random.default_rng(100 + seed))), "BBB", DAYS)
        r = G.test_event(quiet, 400, [400], cfg)
        assert r["tested"]
        low += r["p_bonferroni"] <= 0.10
    assert low <= 10


def test_a_definitional_shift_shows_in_the_health_factor_reading_only():
    """The case the review found: the threshold moves, the health factor moves with it, nobody acts."""
    cfg = dict(G1_DEFAULTS, pre_days=7, post_days=7)
    rows = pd.DataFrame(flat_asset("AAA", np.random.default_rng(5), shift_day=400, shift=-0.3, column="hf_q05"))
    by_hf = G.test_event(G.asset_series(rows, "AAA", DAYS, position="hf_q05"), 400, [400], cfg)
    by_cr = G.test_event(G.asset_series(rows, "AAA", DAYS, position="cr_q05"), 400, [400], cfg)
    assert abs(by_hf["outcomes"]["position"]["effect_over_noise"]) > 5 and by_hf["p_bonferroni"] <= 0.05
    assert abs(by_cr["outcomes"]["position"]["effect_over_noise"]) < 3


def test_placebo_days_keep_clear_of_listing_and_of_every_change_to_the_asset():
    cfg = dict(G1_DEFAULTS, pre_days=7, post_days=7)
    s = G.asset_series(pd.DataFrame(flat_asset("AAA", np.random.default_rng(2), listed=100)), "AAA", DAYS)
    changes = [300, 400, 500]
    pl = G.placebo_days_for(s, changes, dict(cfg, max_placebos=10_000))
    assert len(pl) > 300
    assert pl.min() == 100 + G.LISTING_GAP + 7                       # the first window starts 30 days after the listing
    assert pl.max() <= len(DAYS) - 7
    for c in changes:                                                # no placebo window, widened by the buffer, holds a change
        assert not np.any((pl > c - 7 - 5) & (pl < c + 7 + 5))
    assert 300 - 12 in pl and 300 + 12 in pl
    assert len(G.placebo_days_for(s, changes, cfg)) == cfg["max_placebos"]          # thinned to the configured number
    # a shock at another change of the asset must not enter the null: with it the noise would swallow the event
    shocked = dict(s, position=s["position"].copy())
    shocked["position"][300:] -= 5.0
    shocked["position"][400:] -= 0.3
    r = G.test_event(shocked, 400, changes, cfg)
    assert r["tested"] and abs(r["outcomes"]["position"]["effect_over_noise"]) > 5
    # days with no value drop out of the null instead of poisoning it
    holes = dict(s, position=s["position"].copy())
    holes["position"][600:640] = np.nan
    holes["position"][400:] -= 0.3
    r = G.test_event(holes, 400, [400], cfg)
    assert r["tested"] and np.isfinite(r["outcomes"]["position"]["noise_sd"]) and r["outcomes"]["position"]["p"] < 0.05
    assert r["outcomes"]["position"]["placebos"] < r["outcomes"]["utilization"]["placebos"]


def test_what_makes_an_event_untestable():
    cfg = dict(G1_DEFAULTS, pre_days=7, post_days=7)
    rng = np.random.default_rng(2)
    s = G.asset_series(pd.DataFrame(flat_asset("AAA", rng, listed=100)), "AAA", DAYS)
    assert G.test_event(s, 400, [400, 410], cfg)["reason"] == "window overlaps another change to the asset"
    assert G.test_event(s, 400, [400, 414], cfg)["tested"]             # two full windows away
    assert G.test_event(s, 120, [120], cfg)["reason"] == "window leaves the series"      # within 30 days of listing
    assert G.test_event(s, 697, [697], cfg)["reason"] == "window leaves the series"
    crowded = list(range(140, 700, 15))
    assert G.test_event(s, 400, crowded + [400], cfg).get("reason", "").startswith(("window overlaps", "no outcome"))
    empty = {k: np.full(len(DAYS), np.nan) for k in ("borrow_growth", "liq_volume", "position", "utilization", "supply_growth")}
    empty["listed"] = np.zeros(len(DAYS), bool)
    assert G.test_event(empty, 400, [400], cfg)["reason"] == "no series for the asset"


def test_the_pooled_decision_is_the_fixed_rule():
    cfg = dict(G1_DEFAULTS)
    row = lambda p: {"tested": True, "p_bonferroni": p, "smallest_attainable_p": 0.02, "wind_down": False,
                     "outcomes": {o: {"effect_over_noise": 3.0 if p < 0.1 else 0.2, "p": p / 4} for o in G.PRIMARY}}
    strong = G.pooled([row(0.004), row(0.008), row(0.01), row(0.6), row(0.8), {"tested": False, "reason": "x"}], cfg)
    assert strong["n_tested"] == 5 and strong["n_p_below_alpha"] == 3 and strong["n_bh_reject"] == 3 and strong["passed"]
    assert strong["can_pass"] and strong["needed_at_floor"] == 3
    assert strong["by_outcome"]["position"]["events"] == 5 and strong["decision"].startswith("effects are measurable")
    weak = G.pooled([row(0.004), row(0.3), row(0.5), row(0.6), row(0.8), row(0.9), row(0.7), row(0.95)], cfg)
    assert weak["n_bh_reject"] == 1 and not weak["passed"] and weak["decision"].startswith("not shown")
    few = G.pooled([row(0.004), row(0.008)], cfg)
    assert not few["passed"] and few["decision"].startswith("cannot be assessed") and not few["can_pass"]
    assert G.pooled([], cfg)["n_tested"] == 0
    # both halves of the rule bind. Three clear rejections among sixty events satisfy Benjamini-Hochberg, but three
    # of sixty under alpha is fewer than chance gives, so the binomial count fails and the rule does not pass
    many = G.pooled([row(0.0004), row(0.0008), row(0.001)] + [row(0.5 + 0.005 * k) for k in range(57)], cfg)
    assert many["n_bh_reject"] == 3 and many["binomial_p"] > 0.05 and not many["passed"]
    # how demanding the rule is, from the placebo floors alone: for a group of events with a floor of 4/201 each,
    # three at the floor are not enough for Benjamini-Hochberg in a group of 27 (0.0199 > 0.1 x 3 / 27); six are
    assert G.needed_at_floor([4 / 201] * 27, cfg) == 6
    # in a group of 12, three satisfy Benjamini-Hochberg, but three of twelve is not rare enough for the binomial
    # count (P = 0.11); four are (P = 0.026)
    assert G.needed_at_floor([4 / 201] * 12, cfg) == 4
    assert G.needed_at_floor([0.2] * 12, cfg) is None                # a floor above alpha can never pass
    coarse = G.pooled([dict(row(0.2), smallest_attainable_p=0.2) for _ in range(6)], cfg)
    assert not coarse["can_pass"] and coarse["decision"].startswith("cannot be assessed: the placebo ranks")


def made_market(rng, **over):
    market = pd.DataFrame({"date": DAYS, "asset": "ALL", "eth_usd": 2_000 * np.exp(np.cumsum(0.02 * rng.standard_normal(len(DAYS)))),
                           "solvent_debt_eth": 1e5 * np.exp(np.cumsum(0.005 * rng.standard_normal(len(DAYS)))),
                           "liq_debt": np.abs(rng.standard_normal(len(DAYS))), "n_liq_debt": 1.0, "hf_q05": 1.2 + 0.01 * rng.standard_normal(len(DAYS)),
                           "cr_q05": 1.5 + 0.01 * rng.standard_normal(len(DAYS)), "hf_q05_all": 0.3 + 0.01 * rng.standard_normal(len(DAYS)),
                           "hf_q25": 1.5, "hf_q50": 2.0, "utilization": 0.4 + 0.001 * rng.standard_normal(len(DAYS))})
    for k, v in over.items():
        market[k] = v
    return market


def test_the_protocol_level_test_refuses_days_without_a_value():
    """`outcome_check` turns a NaN in a placebo window into a significant result for every proposal. Two empty
    days at the head of the real panel did exactly that, so the series is cut to its first full day and a later
    hole is an error."""
    cfg = dict(G1_DEFAULTS, pre_days=7, post_days=7)
    rng = np.random.default_rng(7)
    props = [G.Proposal(str(k), d) for k, d in enumerate((200, 300, 400, 500))]
    clean = G.protocol_level(made_market(rng), props, cfg, "cr_q05")
    assert clean["summary"]["n_tested"] == 4 and clean["first_day"] == DAYS[0]
    head = made_market(np.random.default_rng(7))
    head.loc[:1, ["cr_q05", "hf_q05"]] = np.nan                      # the market's first two days have no borrower
    cut = G.protocol_level(head, props, cfg, "cr_q05")
    assert cut["first_day"] == DAYS[2] and cut["summary"]["n_tested"] == 4
    assert cut["summary"]["n_p_below_alpha"] <= 2 and not cut["summary"]["passed"]      # quiet proposals stay quiet
    assert [p["day"] for p in cut["proposals"]] == [198, 298, 398, 498]
    hole = made_market(np.random.default_rng(7))
    hole.loc[350, "cr_q05"] = np.nan
    with pytest.raises(ValueError, match="missing on days"):
        G.protocol_level(hole, props, cfg, "cr_q05")
    with pytest.raises(ValueError, match="no column"):
        G.protocol_level(made_market(rng).drop(columns=["cr_q05"]), props, cfg, "cr_q05")
    # the reading picks the series: a shift in the health factor alone shows under that reading only
    shifted = made_market(np.random.default_rng(7))
    shifted.loc[400:, "hf_q05"] -= 0.2
    by_hf = G.protocol_level(shifted, props, cfg, "hf_q05")["proposals"][2]
    by_cr = G.protocol_level(shifted, props, cfg, "cr_q05")["proposals"][2]
    assert abs(by_hf["outcomes"]["hf_q05"]["effect_over_noise"]) > 5 and abs(by_cr["outcomes"]["hf_q05"]["effect_over_noise"]) < 3


def write_inputs(tmp_path, rng, events):
    """A panel of two assets and an event file with the given (date, tx, symbol, class, old, new, clean) rows.
    ENJ's health factor drops on 2022-01-23 and its collateral ratio does not: a threshold cut nobody reacts to."""
    from wmcredit.data import d1_spec
    spec = d1_spec.build()
    by_symbol = {r.symbol: r.underlying for r in spec.aave_reserves}
    rows = flat_asset("ENJ", rng, shift_day=DAYS.index("2022-01-23"), shift=-0.4, column="hf_q05") + flat_asset("SNX", rng)
    pd.DataFrame(rows).to_csv(tmp_path / "aave_v2_daily_assets.csv.gz", index=False)
    made_market(rng).to_csv(tmp_path / "aave_v2_daily_market.csv", index=False)
    ev = []
    for k, (date, tx, symbol, cls, old, new, clean) in enumerate(events):
        ts = int(pd.Timestamp(date).timestamp()) + 3_600
        ev.append({"date": date, "timestamp": ts, "protocol": "aave_v2_main", "market": by_symbol[symbol], "symbol": symbol, "param_class": cls,
                   "old_pct": old, "new_pct": new, "delta_pp": new - old, "tx": tx, "log_index": k, "proposal_label": "P" + tx,
                   "large_collateral_change": clean, "clean_candidate": clean})
    pd.DataFrame(ev).to_csv(tmp_path / "events.csv", index=False)
    return str(tmp_path), str(tmp_path / "events.csv")


def test_the_run_end_to_end_on_a_made_panel(tmp_path):
    from wmcredit.data import d1_spec
    if not os.path.isdir(d1_spec.RQ1_DIR):
        pytest.skip("rq1-governance-events is not next to this package")
    rng = np.random.default_rng(3)
    events = [("2022-01-23", "0xa", "ENJ", "liquidation_threshold", 70.0, 60.0, 1),
              ("2022-01-23", "0xa", "SNX", "liquidation_threshold", 60.0, 55.0, 1),     # same transaction, smaller move: not the primary asset
              ("2022-06-01", "0xb", "SNX", "ltv", 40.0, 0.0, 1),
              ("2022-06-01", "0xb", "SNX", "liquidation_threshold", 55.0, 0.5, 1),       # a threshold move outranks the larger LTV move
              ("2022-06-05", "0xc", "SNX", "reserve_factor", 20.0, 35.0, 0),             # not clean, yet it blocks the SNX window
              ("2022-07-25", "0xd", "ENJ", "liquidation_threshold", 60.0, 62.0, 1)]      # 5 days before the made-up crisis date below
    panel, csv = write_inputs(tmp_path, rng, events)
    prim, v2 = G.load_events(csv)
    assert prim.tx.tolist() == ["0xa", "0xb", "0xd"] and prim.symbol.tolist() == ["ENJ", "SNX", "ENJ"] and prim.param_class.tolist()[1] == "liquidation_threshold"
    res = G.run(panel, csv, 7, False)
    assert list(res["readings"]) == ["collateral_ratio", "health_factor", "health_factor_all_borrowers"] and res["primary_reading"] == "collateral_ratio"
    rows = {name: {r["tx"]: r for r in res["readings"][name]["per_asset"]["events"]} for name in res["readings"]}
    # the health factor's definitional drop is found under the health-factor reading and not under the primary one
    assert rows["health_factor"]["0xa"]["tested"] and rows["health_factor"]["0xa"]["p_bonferroni"] <= 0.05
    assert rows["collateral_ratio"]["0xa"]["tested"] and abs(rows["collateral_ratio"]["0xa"]["outcomes"]["position"]["effect_over_noise"]) < 3
    for name in res["readings"]:
        assert rows[name]["0xb"]["reason"] == "window overlaps another change to the asset" and rows[name]["0xb"]["wind_down"]
        assert rows[name]["0xd"]["tested"] and not rows[name]["0xd"]["near_curve_exploit"] and not rows[name]["0xa"]["wind_down"]
        assert res["readings"][name]["per_asset"]["summary"]["n_tested"] == 2
        assert res["readings"][name]["protocol_level"]["summary"]["n_proposals"] == 3
    assert res["settings"]["window_days"] == 7 and "independent review" in res["history"]
    md = G._md(res)
    assert "not a clean pre-registration" in md and "collateral ratio (primary)" in md and "ENJ" in md and chr(0x2014) not in md
    # the crisis setting drops the events near the exploit date, in both forms of the test
    old = G.CURVE_EXPLOIT
    try:
        G.CURVE_EXPLOIT = "2022-07-30"
        res = G.run(panel, csv, 7, True)["readings"]["collateral_ratio"]
        rows = {r["tx"]: r for r in res["per_asset"]["events"]}
        assert rows["0xd"]["reason"] == "within 30 days of the Curve exploit" and rows["0xd"]["near_curve_exploit"] and rows["0xa"]["tested"]
        assert [p["reason"] for p in res["protocol_level"]["proposals"] if p["id"] == "0xd"] == ["not a clean proposal"]
        assert G.run(panel, csv, 7, False)["readings"]["collateral_ratio"]["per_asset"]["events"][2]["tested"]
        assert [p.get("reason") for p in G.run(panel, csv, 7, False)["readings"]["collateral_ratio"]["protocol_level"]["proposals"] if p["id"] == "0xd"] != ["not a clean proposal"]
    finally:
        G.CURVE_EXPLOIT = old
    assert G.main(["--window", "7", "--curve", "ordinary", "--panel", panel, "--events", csv, "--out", str(tmp_path / "out")]) == 0
    assert os.path.exists(tmp_path / "out" / "g1_result.json") and os.path.exists(tmp_path / "out" / "g1_result.md")
