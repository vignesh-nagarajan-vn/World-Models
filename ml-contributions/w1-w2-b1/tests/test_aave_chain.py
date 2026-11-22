"""Aave v2 rebuilt from logs (wmcredit/protocol/aave_chain.py).

The histories come from `chain_fixtures.LoggedAave`: the engine runs the
actions and the fixture writes the logs mainnet would. The chain module must
rebuild the engine's state from those logs alone and pass its own checks, and
each check must fail when the log it reads is changed.
"""
import pytest

import chain_fixtures as F
from wmcredit.protocol import aave_chain as C
from wmcredit.protocol.fixedpoint import RAY

ETH = 10**18


def rebuild(world: F.LoggedAave, rows=None, **kw):
    state = C.AaveChainState(world.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, **kw)
    report = C.replay(world.rows if rows is None else rows, state)
    return state, report


def edit(rows, where, change):
    """Rows with `change(row) -> row` applied to the rows `where(row)` selects; the count of edits is returned too."""
    out, n = [], 0
    for r in rows:
        if where(r):
            r = change(r)
            n += 1
        if r is not None:
            out.append(r)
    return out, n


def set_word(row, k, value):
    d = row[C.DATA]
    return row[:C.DATA] + (d[:2 + 64 * k] + format(value, "064x") + d[66 + 64 * k:],) + row[C.DATA + 1:]


def assert_same_state(world: F.LoggedAave, state: C.AaveChainState):
    eng, got = world.pool, state.pool
    assert set(eng.reserves) == set(got.reserves)
    for asset, r in eng.reserves.items():
        g = got.reserves[asset]
        mine = {(F.COLLECTOR if u == "treasury" else u): v for u, v in r.scaled_atoken.items() if v}
        assert mine == {u: v for u, v in g.scaled_atoken.items() if v}, asset
        assert {u: v for u, v in r.scaled_variable_debt.items() if v} == {u: v for u, v in g.scaled_variable_debt.items() if v}, asset
        assert {u: (d.principal, d.rate, d.timestamp) for u, d in r.stable_debt.items()} == \
               {u: (d.principal, d.rate, d.timestamp) for u, d in g.stable_debt.items()}, asset
        for f in ("liquidity_index", "variable_borrow_index", "current_liquidity_rate", "current_variable_borrow_rate",
                  "current_stable_borrow_rate", "last_update_timestamp", "stable_principal_supply", "stable_avg_rate"):
            assert getattr(r, f) == getattr(g, f), (asset, f)
        for f in ("decimals", "ltv_bps", "liquidation_threshold_bps", "liquidation_bonus_bps", "reserve_factor_bps", "borrowing_enabled",
                  "stable_borrowing_enabled"):
            assert getattr(r.config, f) == getattr(g.config, f), (asset, f)
    flags = lambda p: {(u, a) for u, fl in p.using_as_collateral.items() for a, on in fl.items() if on}
    assert flags(eng) == flags(got)


# ---- the whole history ---------------------------------------------------------------------------
@pytest.mark.parametrize("log_underlying", [False, True])
def test_a_logged_history_is_rebuilt_exactly_and_passes_every_check(log_underlying):
    w = F.aave_scenario(log_underlying=log_underlying)
    state, rep = rebuild(w)
    s = rep.summary()
    assert s["liquidations"] == 7 and s["checked"] == 7 and s["all_ok"] == 7 and s["match_rate"] == 1.0
    assert s["index_checks"] > 30 and s["index_mismatches"] == 0
    assert s["stable_checks"] >= 6 and s["stable_mismatches"] == 0 and s["stable_supply_mismatches"] == 0
    assert s["balance_errors"] == 0
    assert rep.by_kind["flash-loan index step"] == 1
    assert_same_state(w, state)
    kinds = {(l.collateral, l.debt, l.receive_atoken, l.capped) for l in rep.liquidations}
    assert ("WETH", "USDC", True, False) in kinds                  # paid in aTokens
    assert any(l.capped for l in rep.liquidations)                  # one takes the user's whole collateral
    assert all(l.health_factor < 1 for l in rep.liquidations)


def test_the_engine_health_factor_is_the_one_the_rebuilt_state_gives():
    w = F.aave_scenario()
    state, _ = rebuild(w)
    now = w.chain.ts
    w.pool.now = now
    for user in {u for r in w.pool.reserves.values() for u in r.scaled_variable_debt if r.scaled_variable_debt[u]}:
        assert state.health_factor(user, now) == w.pool.user_account_data(user).health_factor


# ---- each check can fail -----------------------------------------------------------------------------
def liquidation_rows(rows):
    return [i for i, r in enumerate(rows) if r[C.ADDR] == F.POOL and r[C.T0] == C.T_LIQ]


def test_a_seized_amount_one_wei_off_fails_that_liquidation_only():
    w = F.aave_scenario()
    i = liquidation_rows(w.rows)[0]
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 1, C._w(rows[i][C.DATA], 1) + 1)
    _, rep = rebuild(w, rows)
    bad = [l for l in rep.liquidations if not l.ok]
    assert len(bad) == 1 and bad[0].eligible and bad[0].close_factor_ok and not bad[0].amount_match
    assert bad[0].expected_collateral == bad[0].collateral_amount - 1


def test_a_repayment_above_the_close_factor_is_flagged():
    w = F.aave_scenario()
    i = liquidation_rows(w.rows)[1]                                 # the one that asked for everything and got half the debt
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 0, C._w(rows[i][C.DATA], 0) + 1)
    _, rep = rebuild(w, rows)
    assert not rep.liquidations[1].close_factor_ok and not rep.liquidations[1].ok
    assert rep.liquidations[0].ok


def test_without_the_price_fall_the_borrowers_are_not_liquidatable():
    w = F.aave_scenario()
    usdc_proxy, dai_proxy = w.proxy[w.a("USDC")], w.proxy[w.a("DAI")]
    last = {}
    for i, r in enumerate(w.rows):
        if r[C.T0] == C.T_ANSWER and r[C.ADDR] in (w.aggregator[w.a("USDC")][-1], w.aggregator[w.a("DAI")][-1]):
            last[r[C.ADDR]] = i
    rows = [r for i, r in enumerate(w.rows) if i not in last.values()]
    _, rep = rebuild(w, rows)
    assert usdc_proxy != dai_proxy
    # the borrower with WETH against USDC only was pushed under water by that fall and by nothing else
    hit = [l for l in rep.liquidations if l.user == F.addr(0x1001)]
    assert len(hit) == 1 and not hit[0].eligible and not hit[0].ok and hit[0].health_factor > 1
    assert hit[0].note == "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD"
    assert all(l.ok for l in rep.liquidations[:2])                  # the two before the fall are untouched


def test_a_lost_deposit_shows_as_a_balance_error():
    w = F.aave_scenario()
    weth = w.by_symbol["WETH"]
    victim = F.addr(0x1001)
    rows, n = edit(w.rows, lambda r: r[C.ADDR] == weth.a_token and r[C.T0] == C.T_A_MINT and C._a(r[C.T1]) == victim, lambda r: None)
    assert n == 1
    _, rep = rebuild(w, rows)
    assert rep.summary()["balance_errors"] >= 1
    assert any(not l.ok for l in rep.liquidations if l.user == victim)


def test_a_changed_index_is_caught_by_the_projection():
    w = F.aave_scenario()
    usdc = w.a("USDC")
    idx = [i for i, r in enumerate(w.rows) if r[C.ADDR] == F.POOL and r[C.T0] == C.T_RDU and C._a(r[C.T1]) == usdc]
    rows = list(w.rows)
    i = idx[4]
    rows[i] = set_word(rows[i], 4, C._w(rows[i][C.DATA], 4) + 1)   # variable borrow index, one ray unit high
    _, rep = rebuild(w, rows)
    assert rep.summary()["index_mismatches"] >= 1
    assert rep.index_mismatches[0]["asset"] == "USDC" and rep.index_mismatches[0]["block"] == rows[i][C.BLOCK]


def test_a_liquidity_index_jump_needs_a_flash_loan_premium_of_that_size():
    w = F.aave_scenario()
    rows, n = edit(w.rows, lambda r: r[C.ADDR] == F.POOL and r[C.T0] == C.T_FLASH, lambda r: set_word(r, 1, C._w(r[C.DATA], 1) + 1))
    assert n == 1
    _, rep = rebuild(w, rows)
    assert rep.summary()["index_mismatches"] == 1 and "flash-loan" in rep.index_mismatches[0]["note"]
    rows, _ = edit(w.rows, lambda r: r[C.ADDR] == F.POOL and r[C.T0] == C.T_FLASH, lambda r: None)
    _, rep = rebuild(w, rows)
    assert rep.summary()["index_mismatches"] == 1


def test_a_changed_stable_balance_is_caught():
    w = F.aave_scenario()
    s_tokens = {m.s_token for m in w.reserves}
    hits = [i for i, r in enumerate(w.rows) if r[C.ADDR] in s_tokens and r[C.T0] == C.T_S_BURN]
    rows = list(w.rows)
    rows[hits[0]] = set_word(rows[hits[0]], 1, C._w(rows[hits[0]][C.DATA], 1) + 1)      # currentBalance
    _, rep = rebuild(w, rows)
    assert rep.summary()["stable_mismatches"] >= 1
    rows = list(w.rows)
    rows[hits[0]] = set_word(rows[hits[0]], 4, C._w(rows[hits[0]][C.DATA], 4) + 1)      # newTotalSupply
    _, rep = rebuild(w, rows)
    assert rep.summary()["stable_supply_mismatches"] >= 1


def test_a_wrong_liquidation_bonus_breaks_the_amounts():
    w = F.aave_scenario()
    link = w.a("LINK")
    rows, n = edit(w.rows, lambda r: r[C.ADDR] == F.CONFIGURATOR and r[C.T0] == C.T_COLLCFG and C._a(r[C.T1]) == link,
                   lambda r: set_word(r, 2, 10800))
    assert n == 1
    _, rep = rebuild(w, rows)
    for l in rep.liquidations:
        assert l.amount_match == (l.collateral != "LINK")


# ---- where a liquidation starts ----------------------------------------------------------------------
def test_the_state_before_a_liquidation_excludes_its_own_logs_and_includes_earlier_ones_of_the_transaction():
    w = F.aave_scenario(log_underlying=True)
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    by_tx = {}
    for r in w.rows:
        by_tx.setdefault((r[C.BLOCK], r[C.TXI]), []).append(r)
    two = [rows for rows in by_tx.values() if sum(1 for r in rows if r[C.T0] == C.T_LIQ and r[C.ADDR] == F.POOL) == 2]
    assert len(two) == 1
    rows = two[0]
    js = [j for j, r in enumerate(rows) if r[C.T0] == C.T_LIQ and r[C.ADDR] == F.POOL]
    first, second = state.liquidation_boundary(rows, js[0]), state.liquidation_boundary(rows, js[1])
    assert first == 0 and second == js[0] + 1                       # the second starts right after the first one's event
    assert any(r[C.T0] == C.T_APPROVAL for r in rows[first:js[0]])  # an Approval towards the pool sits inside the first run


def test_a_deposit_by_the_liquidator_in_the_same_transaction_is_not_part_of_the_liquidation():
    w = F.LoggedAave()
    a, b, liq = F.addr(1), F.addr(2), F.addr(3)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.deposit(a, "DAI", 1_000_000 * ETH)
    w.deposit(b, "WETH", 100 * ETH)
    w.borrow(b, "DAI", 150_000 * ETH)
    w.mine(1000)
    w.set_price("DAI", 6 * 10**14)
    w.mine(13)
    w.deposit(liq, "WETH", ETH)                                      # opens the transaction
    w.liquidate(liq, "WETH", "DAI", b, 10_000 * ETH, receive_atoken=True, new_tx=False)
    state, rep = rebuild(w)
    assert rep.liquidations[0].ok
    tx = [r for r in w.rows if (r[C.BLOCK], r[C.TXI]) == (w.rows[-1][C.BLOCK], w.rows[-1][C.TXI])]
    j = len(tx) - 1
    i = state.liquidation_boundary(tx, j)
    assert tx[i - 1][C.T0] == F.E["deposit"] and i > 0              # the run stops at the Deposit event


# ---- the oracle ----------------------------------------------------------------------------------------
def row(block, address, t0, t1=None, t2=None, t3=None, data="0x"):
    return (block, 1_600_000_000 + 13 * block, 0, 0, "0x" + "0" * 64, address, t0, t1, t2, t3, data, 1)


def answer(block, aggregator, price):
    return row(block, aggregator, C.T_ANSWER, F.words(price), F.words(1), data=F.words(0))


def grant(block, aggregator, reader):
    return row(block, aggregator, C.T_ADDED, data=F.words(F.aword(reader)))


def source(block, asset, src):
    return row(block, F.ORACLE, C.T_SOURCE, F.pad(asset), F.pad(src))


ASSET, PROXY, AGG1, AGG2, USD_PROXY, USD_AGG = (F.addr(0xE000 + i) for i in range(6))


def feed_with(rows, **kw):
    f = C.AaveOracleFeed(F.ORACLE, **kw)
    for r in rows:
        f.on_log(r)
    return f


def test_oracle_basics_weth_unknown_assets_and_the_fallback():
    f = feed_with([])
    assert f.price(C.WETH) == 10**18 and f.candidates(C.WETH) == [(10**18, ())]
    assert f.price(ASSET) is None and f.candidates(ASSET) == []
    fb = F.addr(0xFB)
    f = feed_with([row(1, F.ORACLE, C.T_FALLBACK, F.pad(fb)), row(2, fb, C.T_FALLBACK_PRICE, data=F.words(F.aword(ASSET), 123, 5))])
    assert f.price(ASSET) == 123 and f.candidates(ASSET)[0][1] == (("fallback", "fallback"),)
    f = feed_with([source(1, ASSET, PROXY), grant(2, AGG1, PROXY), answer(3, AGG1, 777)])
    assert f.price(ASSET) == 777 and f.candidates(ASSET) == [(777, ((PROXY, AGG1),))]
    f.on_log(answer(4, AGG1, 0))                                    # a non-positive answer is no price
    assert f.price(ASSET) is None


def test_a_migrating_feed_offers_both_aggregators_newest_grant_first():
    base = [source(1, ASSET, PROXY), grant(2, AGG1, PROXY), answer(3, AGG1, 100), grant(10, AGG2, PROXY), answer(11, AGG2, 110), answer(12, AGG1, 101)]
    f = feed_with(base)
    assert [p for p, _ in f.candidates(ASSET)] == [110, 101]
    # the timeline names the aggregator in use at the block
    f = feed_with(base, timeline={PROXY: [(12, AGG1)]})
    assert [p for p, _ in f.candidates(ASSET)] == [101, 110]
    f = feed_with(base, timeline={PROXY: [(5, AGG1), (12, AGG2)]})
    assert f.price(ASSET) == 110
    f = feed_with(base + [answer(30, AGG2, 111)], timeline={PROXY: [(5, AGG1), (40, AGG2)]})
    assert f.price(ASSET) == 101                                    # before the next evidence the earlier one holds
    # an aggregator that stopped answering drops out; if every one is stale they are all kept
    f = feed_with(base + [answer(50_000, AGG2, 120)])
    assert f.candidates(ASSET) == [(120, ((PROXY, AGG2),))]
    f = feed_with(base + [row(90_000, F.ORACLE, C.T_FALLBACK, F.pad(F.addr(9)))])
    assert [p for p, _ in f.candidates(ASSET)] == [110, 101]
    # a removed grant ends the link
    f = feed_with(base + [row(13, AGG2, C.T_REMOVED, data=F.words(F.aword(PROXY)))])
    assert f.candidates(ASSET) == [(101, ((PROXY, AGG1),))]


def test_adapter_formulas():
    e = 2_000 * 10**8
    common = [source(1, C.USD_KEY, USD_PROXY), grant(2, USD_AGG, USD_PROXY), answer(3, USD_AGG, e), grant(2, AGG1, PROXY), grant(2, AGG2, F.addr(0xE0AA))]
    src = F.addr(0xAD)

    def price(kind, a=None, b=None, **spec):
        rows = common + [source(4, ASSET, src)] + ([answer(5, AGG1, a)] if a is not None else []) + ([answer(5, AGG2, b)] if b is not None else [])
        return feed_with(rows, adapters={src: dict(kind=kind, **spec)}).price(ASSET)

    assert price("usd_fixed", usd=10**8) == 10**8 * 10**18 // e
    assert price("usd_fixed", usd=95 * 10**6) == 95 * 10**6 * 10**18 // e
    assert price("eth_fixed") == 10**18
    assert price("usd_feed", a=123_456_789, proxy=PROXY) == 123_456_789 * 10**18 // e
    a = 512_345_678_901_234
    assert price("eth_via_usd", a=a, proxy=PROXY) == (a * e // 10**18) * 10**18 // e != a
    assert price("product", a=15 * 10**18, b=99_950_000, proxies=(PROXY, F.addr(0xE0AA)), scale=10**8) == 15 * 10**18 * 99_950_000 // 10**8
    assert price("usd_feed", proxy=PROXY) is None                   # no answer yet
    # xSUSHI: the feed times the SUSHI held by the bar over the xSUSHI supply
    bar = [row(6, C.SUSHI, C.T_TRANSFER, F.pad(F.addr(7)), F.pad(C.SUSHI_BAR), data=F.words(1_300)),
           row(6, C.SUSHI_BAR, C.T_TRANSFER, F.pad(F.addr(0)), F.pad(F.addr(7)), data=F.words(1_000)),
           row(7, C.SUSHI, C.T_TRANSFER, F.pad(C.SUSHI_BAR), F.pad(F.addr(7)), data=F.words(130)),
           row(7, C.SUSHI_BAR, C.T_TRANSFER, F.pad(F.addr(7)), F.pad(F.addr(0)), data=F.words(100))]
    f = feed_with(common + [source(4, ASSET, src), answer(5, AGG1, 3 * 10**15)] + bar, adapters={src: {"kind": "xsushi", "proxy": PROXY}})
    assert (f.bar_sushi, f.bar_supply) == (1_170, 900) and f.price(ASSET) == 3 * 10**15 * 1_170 // 900
    # an adapter's price carries the feeds it read, so a migration of either one can be learned
    f = feed_with(common + [source(4, ASSET, src), answer(5, AGG1, 10**8)], adapters={src: {"kind": "usd_feed", "proxy": PROXY}})
    assert f.candidates(ASSET)[0][1] == ((PROXY, AGG1), (USD_PROXY, USD_AGG))


def test_every_registered_mainnet_adapter_is_well_formed():
    kinds = {"usd_fixed": {"usd"}, "eth_fixed": set(), "usd_feed": {"proxy"}, "eth_via_usd": {"proxy"}, "product": {"proxies", "scale"}, "xsushi": {"proxy"}}
    for src, spec in C.MAINNET_PRICE_ADAPTERS.items():
        assert src == src.lower() and len(src) == 42
        assert set(spec) - {"kind"} == kinds[spec["kind"]], src
        for p in ([spec["proxy"]] if "proxy" in spec else list(spec.get("proxies", ()))):
            assert p == p.lower() and len(p) == 42


# ---- learning which aggregator a migrating feed was read from -------------------------------------------
def migration_world(read_old: bool):
    """A borrower liquidated while the LINK feed has two live aggregators. The
    proxy reads the old one (`read_old`) or the new one; the logs do not say."""
    w = F.LoggedAave()
    a, b, c, liq = (F.addr(i) for i in (1, 2, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.set_price("LINK", 10**16)
    w.deposit(a, "DAI", 5_000_000 * ETH)
    w.deposit(b, "LINK", 10_000 * ETH)
    w.borrow(b, "DAI", 130_000 * ETH)
    w.deposit(c, "LINK", 10_000 * ETH)                               # holds LINK, is liquidated on WETH collateral
    w.deposit(c, "WETH", 40 * ETH)
    w.borrow(c, "DAI", 190_000 * ETH)
    w.mine(5000)
    old = w.aggregator[w.a("LINK")][0]
    new = w.new_aggregator("LINK")
    w.mine(100)
    used, other = (old, new) if read_old else (new, old)
    w.set_price("LINK", 4 * 10**16, aggregator=other)                # the aggregator the proxy does not read says LINK is high
    w.set_price("LINK", 6 * 10**15, aggregator=used)                 # the one it reads says LINK fell
    w.mine(13)
    w.liquidate(liq, "WETH", "DAI", c, 10_000 * ETH)                 # c's LINK price matters for the health factor only
    w.liquidate(liq, "LINK", "DAI", b, 20_000 * ETH)                 # here the LINK price sets the amount
    return w, used


@pytest.mark.parametrize("read_old", [False, True])
def test_the_aggregator_in_use_is_learned_from_exact_amounts(read_old):
    w, used = migration_world(read_old)
    proxy = w.proxy[w.a("LINK")]
    state, rep = rebuild(w)
    first, second = rep.liquidations
    assert rep.feed_evidence == {proxy: [(second.block, used)]}     # only the liquidation whose amount depends on LINK teaches
    assert (second.assignments, second.matching) == (2, 1) and (first.assignments, first.matching) == (1, 1)
    assert first.ok and second.ok
    if read_old:
        # The reconstruction takes the newest aggregator first, and here the proxy still read the old one. The
        # strict verdict fails for both; the search finds the other aggregator, on the liquidated pair's feed for
        # the second and on a feed of the borrower's other collateral for the first.
        assert (first.first_choice_ok, second.first_choice_ok) == (False, False)
        assert (first.eligible_under, second.eligible_under) == ("other assets", "liquidated pair")
    else:
        assert (first.first_choice_ok, second.first_choice_ok) == (True, True)
        assert (first.eligible_under, second.eligible_under) == ("first choice", "first choice")
    s = rep.summary()
    assert s["first_choice_ok"] == (0 if read_old else 2) and s["several_choices"] == 1 and s["all_ok"] == 2
    # the second pass reads every feed as the evidence says: no search is needed any more
    state, rep2 = rebuild(w, timeline=rep.feed_evidence)
    assert [l.eligible_under for l in rep2.liquidations] == ["first choice", "first choice"]
    assert all(l.ok and l.first_choice_ok for l in rep2.liquidations)
    assert state.oracle.price(w.a("LINK")) == 6 * 10**15


def test_no_search_rescues_a_liquidation_the_engine_would_refuse():
    """Whatever aggregator is tried, the whole of the contract's validation must pass. Here the log that makes
    the seized asset collateral is missing, so no oracle state makes the call valid."""
    w, _ = migration_world(True)
    borrower_c = F.addr(3)
    weth = w.a("WETH")
    rows, n = edit(w.rows, lambda r: r[C.ADDR] == F.POOL and r[C.T0] == C.T_COLL_ON and C._a(r[C.T1]) == weth and C._a(r[C.T2]) == borrower_c,
                   lambda r: None)
    assert n == 1
    _, rep = rebuild(w, rows)
    first, second = rep.liquidations
    # The amounts are reproduced. Under the newest aggregator the borrower looks healthy; under the other one the
    # health factor is below 1, and the call is still invalid because the seized asset is not posted as collateral.
    assert first.amount_match and not first.ok and not first.eligible and first.eligible_under == "" and not first.first_choice_ok
    assert first.note == "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD" and first.health_factor > 1     # the first choice is what is reported
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, timeline={w.proxy[w.a("LINK")]: [(first.block, w.aggregator[w.a("LINK")][0])]})
    told = C.replay(rows, state).liquidations[0]
    assert told.health_factor < 1 and told.note == "LPCM_COLLATERAL_CANNOT_BE_LIQUIDATED" and not told.eligible and not told.ok
    assert second.ok
    # and with every aggregator showing the borrower healthy, the search finds nothing either
    w2, _ = migration_world(True)
    link = w2.a("LINK")
    rows, n = edit(w2.rows, lambda r: r[C.T0] == C.T_ANSWER and r[C.ADDR] in w2.aggregator[link] and C._signed(r[C.T1]) == 6 * 10**15,
                   lambda r: r[:C.T1] + (F.words(3 * 10**16),) + r[C.T1 + 1:])
    assert n == 1
    _, rep = rebuild(w2, rows)
    assert not rep.liquidations[0].eligible and rep.liquidations[0].note == "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD"


def shared_feed_world():
    """Collateral and debt are both dollar-adapter assets, so both read ETH/USD, which has two live aggregators.
    The borrower also posts WETH. The amounts are small, so they do not pin ETH/USD; the health factor does."""
    w = F.LoggedAave()
    lender, b, liq = F.addr(1), F.addr(2), F.addr(3)
    usdc_adapter, dai_adapter = F.addr(0xAD10), F.addr(0xAD11)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("USDC", 6, 8000, 8500, 10500)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    spec = {}

    def reprice(e_engine: int) -> None:
        spec[usdc_adapter] = {"kind": "usd_feed", "proxy": w.post("USDC/USD", 10**8)}
        spec[dai_adapter] = {"kind": "usd_feed", "proxy": w.post("DAI/USD", 10**8)}
        w.set_price("WETH", ETH)
        w.set_adapter_price("USDC", usdc_adapter, 10**8 * 10**18 // e_engine)
        w.set_adapter_price("DAI", dai_adapter, 10**8 * 10**18 // e_engine)

    w.set_eth_usd(2_000 * 10**8)
    reprice(2_000 * 10**8)
    w.deposit(lender, "DAI", 10_000_000 * ETH)
    w.deposit(b, "WETH", 100 * ETH)
    w.deposit(b, "USDC", 50_000 * 10**6)
    w.borrow(b, "DAI", 195_000 * ETH)
    w.mine(5_000)
    old = w.aggregator["ETH/USD"][0]
    new = w.second_aggregator("ETH/USD")
    w.mine(50)
    w.post("ETH/USD", 1_500 * 10**8, aggregator=old)                 # the proxy still reads the old aggregator: ETH fell
    w.post("ETH/USD", 2_050 * 10**8, aggregator=new)                 # the new one, granted later, says it did not
    reprice(1_500 * 10**8)
    w.mine(13)
    w.liquidate(liq, "USDC", "DAI", b, 3 * ETH)                      # three dollars: the seizure has seven digits
    return w, spec, old, new


def test_assets_that_share_a_feed_are_priced_from_one_choice_of_it():
    w, spec, old, new = shared_feed_world()
    state, rep = rebuild(w, adapters=spec)
    l = rep.liquidations[0]
    # three feeds, ETH/USD with two live aggregators: two joint choices, not the four of pricing each asset alone
    assert l.assignments == 2 and l.adapter == "USDC,DAI"
    # both reproduce the small amounts, since ETH/USD cancels between two dollar assets, and they disagree on
    # whether the borrower was under water: the amounts cannot say which was read
    assert l.matching == 2 and l.eligibility_differs
    assert rep.feed_evidence == {}                                   # so nothing is learned about ETH/USD here
    assert not l.first_choice_ok and l.ok and l.eligible_under == "liquidated pair"
    assert state.pool.prices[w.a("DAI")] == 10**8 * 10**18 // (1_500 * 10**8)       # the engine is left at the choice reported
    s = rep.summary()
    assert (s["first_choice_ok"], s["several_matching"], s["eligibility_differs"], s["ok_under"]) == (0, 1, 1, {"liquidated pair": 1})
    # told which aggregator the proxy read, the reconstruction needs no search
    proxy = w.proxy["ETH/USD"]
    _, rep = rebuild(w, adapters=spec, timeline={proxy: [(l.block, old)]})
    assert rep.liquidations[0].first_choice_ok and rep.liquidations[0].eligible_under == "first choice"
    _, rep = rebuild(w, adapters=spec, timeline={proxy: [(l.block, new)]})
    assert not rep.liquidations[0].first_choice_ok and rep.liquidations[0].ok


# ---- the user's other assets ---------------------------------------------------------------------------
def many_assets_world(favourable: tuple = ()):
    """A borrower liquidated on WETH against DAI who also posts five other reserves and owes five more, each on
    a feed with two live aggregators: 1,024 joint choices, four times the cap on any search. The proxies read
    the older aggregators, which say the collateral fell and the debts rose; the newer ones say nothing moved.
    For the reserves named in `favourable` the proxy reads the newer one instead."""
    w = F.LoggedAave()
    lender, b, liq = F.addr(1), F.addr(2), F.addr(4)
    names = [f"T{i}" for i in range(10)]
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    for n in names:
        w.list_reserve(n, 18, 7000, 7500, 11000)
        w.set_price(n, 10**16)
    w.deposit(lender, "DAI", 5_000_000 * ETH)
    for n in names[5:]:
        w.deposit(lender, n, 1_000_000 * ETH)
    w.deposit(b, "WETH", 50 * ETH)
    for n in names[:5]:
        w.deposit(b, n, 1_000 * ETH)                                 # 10 ETH each
    w.borrow(b, "DAI", 60_000 * ETH)                                 # 30 ETH
    for n in names[5:]:
        w.borrow(b, n, 500 * ETH)                                    # 5 ETH each
    w.mine(5000)
    for n in names:
        w.new_aggregator(n)
    w.mine(100)
    for i, n in enumerate(names):
        old, new = w.aggregator[w.a(n)]
        moved = 4 * 10**15 if i < 5 else 2 * 10**16
        if n in favourable:
            w.set_price(n, moved, aggregator=old)
            w.set_price(n, 10**16, aggregator=new)                   # the proxy reads this one
        else:
            w.set_price(n, 10**16, aggregator=new)
            w.set_price(n, moved, aggregator=old)                    # the proxy reads this one
    w.mine(13)
    w.liquidate(liq, "WETH", "DAI", b, 10_000 * ETH)
    return w


def test_many_other_assets_are_settled_by_the_least_favourable_choice_not_by_trying_all():
    state, rep = rebuild(many_assets_world())
    (l,) = rep.liquidations
    assert (l.assignments, l.matching) == (1, 1) and not l.first_choice_ok          # its own choice, the newest, finds the user healthy
    assert l.ok and l.eligible_under == "other assets" and l.note == ""             # no cap reached
    # collateral 50 * 0.825 + 5 * 4 * 0.75, debt 30 + 5 * 10: the state the proxies were in
    assert l.health_factor == pytest.approx(56.25 / 80, rel=1e-4)
    assert rep.feed_evidence == {}                                   # eligibility teaches the timeline nothing
    # two feeds were in fact read from the aggregator kinder to the user. The verdict is the same, and the health
    # factor reported is the least favourable one, a lower bound on the one the contract saw.
    _, rep = rebuild(many_assets_world(favourable=("T0", "T9")))
    (l,) = rep.liquidations
    assert l.ok and l.eligible_under == "other assets" and l.health_factor == pytest.approx(56.25 / 80, rel=1e-4)


def test_a_higher_collateral_price_can_sink_a_borrower_through_the_truncated_threshold():
    """The contract truncates a user's average liquidation threshold to a whole basis point. Here the lower price
    of the borrower's other collateral leaves that average one basis point higher, and the health factor just
    above one; the higher price, which the proxy read, puts it just below. So the least favourable price does
    not settle a case this close, and every combination is tried."""
    w = F.LoggedAave()
    lender, b, liq = F.addr(1), F.addr(2), F.addr(4)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("K", 18, 7000, 7500, 11000)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.set_price("K", 10**16)
    w.deposit(lender, "DAI", 5_000_000 * ETH)
    w.deposit(b, "WETH", 100 * ETH)
    w.deposit(b, "K", 996_584 * ETH // 1000)                         # 9.96584 ETH at the lower price
    w.borrow(b, "DAI", 150_000 * ETH)
    w.mine(5000)
    old = w.aggregator[w.a("K")][0]
    new = w.new_aggregator("K")
    w.mine(100)
    low, high = 10**16, 1001 * 10**13
    w.set_price("K", low, aggregator=new)                            # the newest aggregator: the reconstruction's own choice
    w.set_price("K", high, aggregator=old)                           # the one the proxy reads
    w.mine(13)
    pool, k = w.pool, w.a("K")

    def account(price):
        pool.prices[k] = price
        return pool.user_account_data(b)
    lo, hi = account(low), account(high)
    assert hi.total_collateral_eth > lo.total_collateral_eth and hi.avg_liquidation_threshold_bps == lo.avg_liquidation_threshold_bps - 1
    weighted = lambda d: d.total_collateral_eth * d.avg_liquidation_threshold_bps // 10_000
    assert weighted(hi) < weighted(lo)                               # more collateral, less of it counted
    debt = pool.reserves[w.a("DAI")].variable_debt_balance(b, pool.now)
    w.set_price("DAI", (weighted(hi) + weighted(lo)) // 2 * ETH // debt)        # the debt lands between the two
    assert account(low).health_factor >= ETH > account(high).health_factor
    w.liquidate(liq, "WETH", "DAI", b, 10_000 * ETH)
    state, rep = rebuild(w)
    (l,) = rep.liquidations
    assert not l.first_choice_ok and l.ok and l.eligible_under == "other assets" and l.note == ""
    assert 0.9999 < l.health_factor < 1 and state.pool.prices[k] == high


def shared_other_world(case: str):
    """A borrower liquidated on WETH against LINK who also posts USDC and owes DAI. Both are dollar-adapter assets,
    so one ETH/USD feed, with two live aggregators, prices both. The proxy reads the older aggregator.

      "debt heavy"        the older aggregator says ETH fell: dollars are worth more ether, and the DAI debt sinks
                          the borrower
      "collateral heavy"  the older one says ETH rose: dollars are worth less, and the USDC collateral no longer
                          covers the LINK debt
      "mixed"             the engine is handed USDC at one aggregator's ETH/USD and DAI at the other's, a state no
                          oracle can be in
    """
    w = F.LoggedAave()
    lender, b, liq = F.addr(1), F.addr(2), F.addr(3)
    usdc_adapter, dai_adapter = F.addr(0xAD10), F.addr(0xAD11)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("USDC", 6, 8000, 8500, 10500)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    spec = {}

    def reprice(e_usdc: int, e_dai: int) -> None:
        spec[usdc_adapter] = {"kind": "usd_feed", "proxy": w.post("USDC/USD", 10**8)}
        spec[dai_adapter] = {"kind": "usd_feed", "proxy": w.post("DAI/USD", 10**8)}
        w.set_price("WETH", ETH)
        w.set_adapter_price("USDC", usdc_adapter, 10**8 * 10**18 // e_usdc)
        w.set_adapter_price("DAI", dai_adapter, 10**8 * 10**18 // e_dai)

    start = {"debt heavy": 2_000, "collateral heavy": 1_400, "mixed": 2_000}[case] * 10**8
    weth, usdc, dai, link = {"debt heavy": (100, 15_000, 138_000, 100), "collateral heavy": (10, 150_000, 20_000, 7_000),
                             "mixed": (10, 150_000, 130_000, 100)}[case]
    w.set_eth_usd(start)
    reprice(start, start)
    w.set_price("LINK", 10**16)
    w.deposit(lender, "DAI", 10_000_000 * ETH)
    w.deposit(lender, "LINK", 1_000_000 * ETH)
    w.deposit(b, "WETH", weth * ETH)
    w.deposit(b, "USDC", usdc * 10**6)
    w.borrow(b, "DAI", dai * ETH)
    w.borrow(b, "LINK", link * ETH)
    w.mine(5_000)
    old = w.aggregator["ETH/USD"][0]
    new = w.second_aggregator("ETH/USD")
    w.mine(50)
    read, unread = {"debt heavy": (1_500, 2_050), "collateral heavy": (2_050, 1_500), "mixed": (1_500, 2_050)}[case]
    w.post("ETH/USD", read * 10**8, aggregator=old)
    w.post("ETH/USD", unread * 10**8, aggregator=new)
    reprice((unread if case == "mixed" else read) * 10**8, read * 10**8)
    w.set_price("LINK", 10**16)
    w.mine(13)
    w.liquidate(liq, "WETH", "LINK", b, 20 * ETH)
    return w, spec, read * 10**8


@pytest.mark.parametrize("case", ["debt heavy", "collateral heavy"])
def test_other_assets_on_a_shared_feed_are_tried_together(case):
    """Which ETH/USD sinks the borrower depends on the whole position, not on either dollar asset alone: the
    collateral wants it high and the debt wants it low. So a shared feed is tried in both states."""
    w, spec, read = shared_other_world(case)
    state, rep = rebuild(w, adapters=spec)
    (l,) = rep.liquidations
    assert not l.first_choice_ok and l.ok and l.eligible_under == "other assets" and l.note == ""
    assert state.pool.prices[w.a("USDC")] == state.pool.prices[w.a("DAI")] == 10**8 * 10**18 // read


def test_other_assets_on_a_shared_feed_are_never_priced_apart():
    """USDC low and DAI high would sink this borrower, and each asset alone has such a price on offer. No single
    oracle state has both, so the liquidation is reported as one the engine would refuse."""
    w, spec, _ = shared_other_world("mixed")
    _, rep = rebuild(w, adapters=spec)
    (l,) = rep.liquidations
    assert l.status == "checked" and l.amount_match and not l.eligible and not l.ok and l.eligible_under == ""
    assert l.note == "LPCM_HEALTH_FACTOR_NOT_BELOW_THRESHOLD" and l.health_factor > 1


# ---- statuses other than checked ----------------------------------------------------------------------
def test_a_liquidation_without_a_logged_price_is_reported_as_unpriced():
    w = F.aave_scenario()
    link_aggs = set(w.aggregator[w.a("LINK")])
    rows = [r for r in w.rows if not (r[C.T0] == C.T_ANSWER and r[C.ADDR] in link_aggs)]
    _, rep = rebuild(w, rows)
    unpriced = [l for l in rep.liquidations if l.status == "no_price"]
    assert unpriced and all("LINK" in l.note for l in unpriced)
    assert all(l.collateral == "LINK" or "LINK" in l.collaterals for l in unpriced)
    assert rep.summary()["checked"] + len(unpriced) == 7


def test_a_reserve_named_unsupported_is_set_aside_not_checked():
    w = F.aave_scenario()
    _, rep = rebuild(w, unsupported=[w.a("LINK")])
    s = rep.summary()
    assert s["unsupported"] >= 3 and s["checked"] + s["unsupported"] == 7 and s["all_ok"] == s["checked"]
    assert all("LINK" in l.note for l in rep.liquidations if l.status == "unsupported")


# ---- the rebasing reserve --------------------------------------------------------------------------------
def test_the_rebasing_reserve_keeps_balances_in_the_internal_unit_and_follows_the_share_rate():
    w = F.LoggedAave()
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    st = w.list_reserve("stETH", 18, 7000, 7500, 10750)
    user = F.addr(5)
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, steth=st.underlying)
    for r in w.rows:
        state.apply(r)
    # Lido's legacy oracle report: 1.05 ETH per share
    state.apply(row(10, C.LIDO_LEGACY_ORACLE, C.T_LIDO_LEGACY, data=F.words(105 * ETH, 100 * ETH, 86_400, 100 * ETH)))
    assert state.steth_index == RAY * 105 // 100
    state.apply(row(11, st.a_token, C.T_A_MINT, F.pad(user), data=F.words(21 * ETH, RAY)))
    assert state.steth_internal[user] == 20 * ETH                   # 21 stETH are 20 shares at 1.05
    state.prepare_user(user)
    assert state.pool.reserves[st.underlying].scaled_atoken[user] == 21 * ETH
    # the report of the next day raises the balance with no token event
    state.apply(row(20, st.underlying, C.T_LIDO_V2, F.words(1), data=F.words(0, 100 * ETH, 105 * ETH, 100 * ETH, 110 * ETH, 0, 0)))
    assert state.steth_index == RAY * 110 // 100
    state.prepare_user(user)
    assert state.pool.reserves[st.underlying].scaled_atoken[user] == 22 * ETH
    # a full exit may read a few wei high between two reports; it is not a balance error
    state.apply(row(21, st.a_token, C.T_A_BURN, F.pad(user), F.pad(user), data=F.words(22 * ETH + 500, RAY)))
    assert user not in state.steth_internal and state.report.counts["balance_errors"] == 0 and state.report.by_kind["rebasing dust"] == 1
    # a report from another contract is ignored
    state.apply(row(22, F.addr(0xBAD), C.T_LIDO_LEGACY, data=F.words(999 * ETH, 1, 1, ETH)))
    assert state.steth_index == RAY * 110 // 100


# ---- more ways a check must fail ---------------------------------------------------------------------------
def test_the_repayment_must_equal_the_engines_too():
    """A seizure that takes the whole collateral fixes the repayment: one wei more in the event is a mismatch even
    though the seized amount still agrees."""
    w = F.aave_scenario()
    _, rep = rebuild(w)
    k = next(i for i, l in enumerate(rep.liquidations) if l.capped)
    i = liquidation_rows(w.rows)[k]
    rows = list(w.rows)
    cover = C._w(rows[i][C.DATA], 0)
    rows[i] = set_word(rows[i], 0, cover + 10**15)                   # a thousandth of a DAI: more than rounding can hide
    _, rep2 = rebuild(w, rows)
    l = rep2.liquidations[k]
    assert not l.amount_match and not l.ok and l.expected_collateral == l.collateral_amount and l.expected_debt == cover
    assert l.eligible                                                # the borrower was liquidatable; only the amount is off


def test_a_removed_collateral_flag_makes_the_call_invalid_not_merely_cheaper():
    w = F.aave_scenario()
    victim, link = F.addr(0x1002), w.a("LINK")
    rows, n = edit(w.rows, lambda r: r[C.ADDR] == F.POOL and r[C.T0] == C.T_COLL_ON and C._a(r[C.T1]) == link and C._a(r[C.T2]) == victim, lambda r: None)
    assert n == 1
    _, rep = rebuild(w, rows)
    l = rep.liquidations[0]
    assert l.user == victim and not l.eligible and l.note == "LPCM_COLLATERAL_CANNOT_BE_LIQUIDATED" and l.health_factor == 0


def test_a_lost_borrow_shows_when_more_debt_is_repaid_than_was_tracked():
    w = F.aave_scenario()
    v_tokens = {m.v_token for m in w.reserves}
    victim = F.addr(0x1004)
    rows, n = edit(w.rows, lambda r: r[C.ADDR] in v_tokens and r[C.T0] == C.T_V_MINT and C._a(r[C.T2]) == victim, lambda r: None)
    assert n == 1
    _, rep = rebuild(w, rows)
    assert rep.summary()["balance_errors"] >= 1 and rep.balance_errors[0]["token"] == "variable debt" and rep.balance_error_assets["USDC"] >= 1
    assert any(not l.ok for l in rep.liquidations if l.user == victim)


def test_a_missing_repayment_is_not_seen_by_the_liquidation_checks():
    """The limit the review found, kept here so it is not forgotten: debt that is too high only lowers a health
    factor, so the liquidation checks pass. Debt is bounded from above by other means (the panel is compared
    with an outside series)."""
    w = F.aave_scenario()
    v_tokens = {m.v_token for m in w.reserves}
    repays = [i for i, r in enumerate(w.rows) if r[C.ADDR] in v_tokens and r[C.T0] == C.T_V_BURN and C._a(r[C.T1]) == F.addr(0x1001)]
    rows = [r for i, r in enumerate(w.rows) if i != repays[0]]       # the 5,000 USDC repayment of the first WETH borrower
    state, rep = rebuild(w, rows)
    assert all(l.ok for l in rep.liquidations)
    assert state.pool.reserves[w.a("USDC")].scaled_variable_debt[F.addr(0x1001)] > w.pool.reserves[w.a("USDC")].scaled_variable_debt[F.addr(0x1001)]


def test_the_stable_tokens_rounding_guard_zeroes_the_stored_supply():
    """`StableDebtToken.burn` logs the supply it computed and then, when the leaving user's rate times the amount
    is at least the average rate times the supply, stores zero. The next event builds on the stored zero."""
    w = F.LoggedAave()
    lender, a, b, v, c = (F.addr(i) for i in (1, 2, 3, 4, 5))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.deposit(lender, "DAI", 1_000_000 * ETH)
    for u in (a, b, v, c):
        w.deposit(u, "WETH", 10_000 * ETH)
    w.borrow(b, "DAI", ETH // 1000, stable=True)                     # dust, at the rate of an idle reserve
    w.borrow(v, "DAI", 850_000 * ETH)                                # utilisation up, and the stable rate with it
    w.borrow(a, "DAI", 30_000 * ETH, stable=True)
    w.mine(300 * 86400)
    w.repay(a, "DAI", None, stable=True)
    r = w.pool.reserves[w.a("DAI")]
    assert r.stable_principal_supply == 0 and r.stable_avg_rate == 0 and b in r.stable_debt     # the guard fired with debt outstanding
    burn = [x for x in w.rows if x[C.T0] == F.E["s_burn"]][-1]
    assert int(burn[C.DATA][2 + 64 * 4: 2 + 64 * 5], 16) > 0          # yet the event carries the supply from before the guard
    w.mine(100)
    w.borrow(c, "DAI", 1_000 * ETH, stable=True)                     # this one's logged supply starts from zero
    w.mine(100)
    w.repay(b, "DAI", None, stable=True)
    state, rep = rebuild(w)
    s = rep.summary()
    assert s["stable_supply_mismatches"] == 0 and s["stable_mismatches"] == 0 and s["balance_errors"] == 0 and s["stable_supply_checks"] >= 5
    assert_same_state(w, state)


def test_stable_debt_identities_are_checked_one_by_one():
    w = F.aave_scenario()
    s_tokens = {m.s_token for m in w.reserves}
    burns = [i for i, r in enumerate(w.rows) if r[C.ADDR] in s_tokens and r[C.T0] == C.T_S_BURN]
    i = burns[0]
    base = rebuild(w)[1].summary()
    assert base["stable_mismatches"] == 0 and rebuild(w)[1].by_kind["stable mint (burn path)"] == 1
    # the balance and the interest moved together: only the comparison with the engine's balance can notice
    rows = list(w.rows)
    rows[i] = set_word(set_word(rows[i], 1, C._w(rows[i][C.DATA], 1) + 1), 2, C._w(rows[i][C.DATA], 2) + 1)
    assert rebuild(w, rows)[1].summary()["stable_mismatches"] >= 1
    # the interest alone: only the identity balance minus principal can notice
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 2, C._w(rows[i][C.DATA], 2) + 1)
    rep = rebuild(w, rows)[1]
    assert rep.summary()["stable_mismatches"] >= 1 and rep.stable_mismatches[0]["engine_balance"] == rep.stable_mismatches[0]["chain_balance"]
    # the Mint a burn logs when the interest exceeds the repayment: its principal follows the burn's arithmetic
    mints = [k for k, r in enumerate(w.rows) if r[C.ADDR] in s_tokens and r[C.T0] == C.T_S_MINT]
    state, rep = rebuild(w)
    assert_same_state(w, state)                                      # a wrong principal on that path would show here
    assert len(mints) == 3


def test_indices_follow_the_contracts_two_conditions():
    """The liquidity index moves only when the liquidity rate is positive, and the variable index only if there
    is variable debt as well. A reserve whose factor takes all the interest has a zero liquidity rate, so neither
    index moves while its borrowers' rate is positive; a reserve with stable debt only moves the first alone."""
    w = F.LoggedAave()
    a, b, c = F.addr(1), F.addr(2), F.addr(3)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("ALL", 18, 0, 0, 0, reserve_factor=10_000)        # every unit of interest goes to the treasury
    w.list_reserve("STB", 18, 0, 0, 0, stable=True,
                   strategy=F.RateStrategy(8 * C.RAY // 10, 0, 4 * C.RAY // 100, 75 * C.RAY // 100, 2 * C.RAY // 100, 75 * C.RAY // 100, 4 * C.RAY // 100))
    for sym in ("WETH", "ALL", "STB"):
        w.set_price(sym, ETH if sym == "WETH" else 5 * 10**14)
    w.deposit(a, "ALL", 1_000_000 * ETH)
    w.deposit(a, "STB", 1_000_000 * ETH)
    w.deposit(b, "WETH", 1_000 * ETH)
    w.borrow(b, "ALL", 300_000 * ETH)
    w.borrow(b, "STB", 200_000 * ETH, stable=True)
    for _ in range(3):
        w.mine(86_400 * 30)
        w.deposit(c, "ALL", ETH)
        w.deposit(c, "STB", ETH)
    r_all, r_stb = w.pool.reserves[w.a("ALL")], w.pool.reserves[w.a("STB")]
    assert r_all.current_liquidity_rate == 0 and r_all.current_variable_borrow_rate > 0 and r_all.variable_borrow_index == C.RAY
    assert r_stb.liquidity_index > C.RAY and r_stb.variable_borrow_index == C.RAY and not r_stb.scaled_variable_debt
    state, rep = rebuild(w)
    assert rep.summary()["index_checks"] >= 8 and rep.summary()["index_mismatches"] == 0
    assert_same_state(w, state)


def test_configurator_events_set_the_engines_configuration():
    w = F.LoggedAave()
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    state, _ = rebuild(w)
    cfg = state.pool.reserves[w.a("DAI")].config
    assert (cfg.active, cfg.frozen, cfg.borrowing_enabled, cfg.stable_borrowing_enabled, cfg.reserve_factor_bps) == (True, False, True, True, 1000)
    steps = [("ReserveFrozen(address)", (), lambda c: c.frozen), ("ReserveUnfrozen(address)", (), lambda c: not c.frozen),
             ("StableRateDisabledOnReserve(address)", (), lambda c: not c.stable_borrowing_enabled and c.borrowing_enabled),
             ("StableRateEnabledOnReserve(address)", (), lambda c: c.stable_borrowing_enabled),
             ("BorrowingDisabledOnReserve(address)", (), lambda c: not c.borrowing_enabled),
             ("BorrowingEnabledOnReserve(address,bool)", (0,), lambda c: c.borrowing_enabled and not c.stable_borrowing_enabled),
             ("ReserveFactorChanged(address,uint256)", (2500,), lambda c: c.reserve_factor_bps == 2500),
             ("CollateralConfigurationChanged(address,uint256,uint256,uint256)", (5000, 6000, 11000),
              lambda c: (c.ltv_bps, c.liquidation_threshold_bps, c.liquidation_bonus_bps) == (5000, 6000, 11000)),
             ("ReserveDeactivated(address)", (), lambda c: not c.active), ("ReserveActivated(address)", (), lambda c: c.active)]
    for event, data, holds in steps:
        w.configure("DAI", event, *data)
        state, _ = rebuild(w)
        assert holds(state.pool.reserves[w.a("DAI")].config), event
        assert state.pool.reserves[w.a("WETH")].config.reserve_factor_bps == 1000          # the other reserve is untouched


def test_a_deactivated_reserve_cannot_be_liquidated():
    w = F.aave_scenario()
    i = liquidation_rows(w.rows)[0]
    off = (w.rows[i][C.BLOCK], w.rows[i][C.TS], 0, 0, "0x" + "f" * 64, F.CONFIGURATOR, C.T_DEACTIVATED, F.pad(w.a("LINK")), None, None, "0x", 1)
    first_of_block = next(k for k, r in enumerate(w.rows) if r[C.BLOCK] == w.rows[i][C.BLOCK])
    rows = w.rows[:first_of_block] + [off] + w.rows[first_of_block:]
    _, rep = rebuild(w, rows)
    assert not rep.liquidations[0].eligible and rep.liquidations[0].note == "VL_NO_ACTIVE_RESERVE"


# ---- where a liquidation starts, with other reserves' logs in front -----------------------------------------
def boundary_world(front: str):
    """A borrower liquidated on WETH against DAI. Just before, in the same transaction, the borrower's LINK stops
    counting as collateral, by an aToken transfer or by a flag change. Neither logs a pool action event, and
    only after it is the borrower under water."""
    w = F.LoggedAave()
    lender, b, other, liq = F.addr(1), F.addr(2), F.addr(3), F.addr(4)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.set_price("LINK", 10**16)
    w.deposit(lender, "DAI", 5_000_000 * ETH)
    w.deposit(other, "LINK", ETH)
    w.deposit(b, "WETH", 100 * ETH)
    w.deposit(b, "LINK", 5_000 * ETH)
    w.borrow(b, "DAI", 200_000 * ETH)                                # 100 ETH of debt against 100 ETH and 50 ETH of collateral
    w.mine(1_000)
    if front == "transfer":
        w.transfer_atoken(b, other, "LINK", 4_900 * ETH)             # opens the transaction
    else:
        w.set_flag(b, "LINK", False)
    w.liquidate(liq, "WETH", "DAI", b, 10_000 * ETH, new_tx=False)
    return w


@pytest.mark.parametrize("front", ["transfer", "flag"])
def test_logs_of_another_reserve_in_front_are_not_part_of_the_liquidation(front):
    w = boundary_world(front)
    state, rep = rebuild(w)
    l = rep.liquidations[0]
    assert l.ok and l.first_choice_ok and 0.8 < l.health_factor < 1                # judged after the LINK left
    tx = [r for r in w.rows if (r[C.BLOCK], r[C.TXI]) == (w.rows[-1][C.BLOCK], w.rows[-1][C.TXI])]
    j = len(tx) - 1
    i = state.liquidation_boundary(tx, j)
    assert i > 0 and tx[i - 1][C.ADDR] in ({w.by_symbol["LINK"].a_token} if front == "transfer" else {F.POOL})
    assert all(g[C.ADDR] != w.by_symbol["LINK"].a_token for g in tx[i:j])
    # had the run swallowed those logs, the engine would have seen the LINK still posted and refused
    state2 = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE)
    before = [r for r in w.rows if (r[C.BLOCK], r[C.TXI]) != (w.rows[-1][C.BLOCK], w.rows[-1][C.TXI])]
    for r in before:
        state2.apply(r)
    early = state2.check_liquidation(tx[j])
    assert not early.eligible and early.health_factor > 1


@pytest.mark.parametrize("foreign", ["rdu", "approval_token", "approval_spender"])
def test_the_run_stops_at_a_log_that_is_not_the_liquidations_own(foreign):
    """The run takes `ReserveDataUpdated` of its two reserves only, and an `Approval` only from one of the two
    tokens towards the pool. Anything else ends it, so the state is never judged before an earlier action."""
    w = boundary_world("flag")
    state, _ = rebuild(w)
    tx = [r for r in w.rows if (r[C.BLOCK], r[C.TXI]) == (w.rows[-1][C.BLOCK], w.rows[-1][C.TXI])]
    j = len(tx) - 1
    i = state.liquidation_boundary(tx, j)
    blk, ts, txi, li, h = tx[i][:5]
    row = {"rdu": (blk, ts, txi, li, h, F.POOL, C.T_RDU, F.pad(w.a("LINK")), None, None, F.words(0, 0, 0, RAY, RAY), 1),
           "approval_token": (blk, ts, txi, li, h, w.a("LINK"), C.T_APPROVAL, F.pad(F.addr(4)), F.pad(F.POOL), None, F.words(0), 1),
           "approval_spender": (blk, ts, txi, li, h, w.a("DAI"), C.T_APPROVAL, F.pad(F.addr(4)), F.pad(F.addr(9)), None, F.words(0), 1)}[foreign]
    with_foreign = tx[:i] + [row] + tx[i:]
    assert state.liquidation_boundary(with_foreign, j + 1) == i + 1
    # the debt token's own approval towards the pool does belong to the run
    own = (blk, ts, txi, li, h, w.a("DAI"), C.T_APPROVAL, F.pad(F.addr(4)), F.pad(F.POOL), None, F.words(0), 1)
    assert state.liquidation_boundary(tx[:i] + [own] + tx[i:], j + 1) == i


# ---- the oracle's clock, and the timeline before its first evidence ------------------------------------------
def test_freshness_is_judged_at_the_current_block_whatever_log_moved_it():
    w = F.LoggedAave()
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    link = w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.set_price("LINK", 10**16)
    old = w.aggregator[link.underlying][0]
    new = w.new_aggregator("LINK")
    w.set_price("LINK", 2 * 10**16, aggregator=new)
    state, _ = rebuild(w)
    assert [p for p, _ in state.oracle.candidates(link.underlying)] == [2 * 10**16, 10**16]
    # a log that is not the oracle's, 30,000 blocks on: neither aggregator is fresh, so both stay
    blk = w.chain.block + 30_000
    state.apply((blk, w.chain.ts + 400_000, 0, 0, "0x" + "e" * 64, link.a_token, C.T_TRANSFER, F.pad(F.addr(1)), F.pad(F.addr(2)), None, F.words(0), 1))
    assert state.oracle.block == blk and len(state.oracle.candidates(link.underlying)) == 2
    # the new one answers again; the old one, silent for 30,000 blocks, drops out at the next log of any kind
    state.apply((blk + 1, w.chain.ts + 400_013, 0, 0, "0x" + "e" * 64, new, C.T_ANSWER, F.words(3 * 10**16), F.words(9), None, F.words(0), 1))
    assert state.oracle.candidates(link.underlying) == [(3 * 10**16, ((w.proxy[link.underlying], new),))]


def test_before_its_first_evidence_the_timeline_names_that_evidences_aggregator():
    base = [source(1, ASSET, PROXY), grant(2, AGG1, PROXY), answer(3, AGG1, 100), grant(10, AGG2, PROXY), answer(11, AGG2, 110), answer(12, AGG1, 101)]
    f = feed_with(base, timeline={PROXY: [(50, AGG1)]})              # the only evidence lies ahead
    assert f.block == 12 and [p for p, _ in f.candidates(ASSET)] == [101, 110]
    f = feed_with(base, timeline={PROXY: [(50, AGG2)]})
    assert [p for p, _ in f.candidates(ASSET)] == [110, 101]


@pytest.mark.parametrize("unsupported", [False, True])
def test_a_collateral_flag_on_an_empty_reserve_needs_no_price(unsupported):
    """The contract reads the price of every flagged reserve and multiplies it by the balance. On a supported
    reserve a flag left on with nothing behind it must neither stop the check nor widen the search."""
    w = F.LoggedAave()
    a, c, liq = (F.addr(i) for i in (1, 3, 4))
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("DAI", 18, 7500, 8000, 10500)
    w.list_reserve("AMPL", 9, 0, 0, 0)
    w.set_price("WETH", ETH)
    w.set_price("DAI", 5 * 10**14)
    w.pool.set_price(w.a("AMPL"), 10**15)                            # the engine has a price; the logs never show one
    w.deposit(a, "DAI", 5_000_000 * ETH)
    w.deposit(c, "WETH", 40 * ETH)
    w.set_flag(c, "AMPL", True)                                      # flagged, and c holds none of it
    w.borrow(c, "DAI", 60_000 * ETH)
    w.mine(5000)
    w.set_price("DAI", 6 * 10**14)
    w.liquidate(liq, "WETH", "DAI", c, 10_000 * ETH)
    state, rep = rebuild(w, unsupported=[w.a("AMPL")] if unsupported else [])
    (l,) = rep.liquidations
    if unsupported:
        # the tracked balance of an unsupported reserve proves nothing; the flag says the user holds it
        assert l.status == "unsupported" and "AMPL" in l.note
    else:
        assert l.status == "checked" and l.ok and l.first_choice_ok and l.assignments == 1
        assert state.pool.prices[w.a("AMPL")] == 0


def test_a_user_who_only_holds_an_unsupported_reserve_is_set_aside_too():
    w, _ = migration_world(False)
    _, rep = rebuild(w, unsupported=[w.a("LINK")])
    first, second = rep.liquidations                                 # WETH against DAI for a holder of LINK; then LINK itself
    assert first.status == "unsupported" and first.collateral == "WETH" and "LINK" in first.note
    assert second.status == "unsupported"
