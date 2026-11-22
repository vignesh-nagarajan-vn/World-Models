"""Compound v2 rebuilt from logs (wmcredit/protocol/compound_chain.py).

Histories come from `chain_fixtures.LoggedCompound`: the engine runs the
actions, the fixture writes the logs. The chain module must rebuild the
engine's state from the logs alone, pass its own checks, and fail the right
check when a log is changed.
"""
import pytest

import chain_fixtures as F
from wmcredit.protocol import compound_chain as K
from wmcredit.protocol.compound_v2 import JumpRateModel, WhitePaperModel2019

E18 = 10**18
LEGACY = ("cUSDC", "cETH", "cWBTC")


def rebuild(world: F.LoggedCompound, rows=None, **kw):
    state = K.CompoundChainState(world.ctokens, F.UNITROLLER, oracle=K.CompoundOracleFeed(world.ctokens), **kw)
    return state, K.replay(world.rows if rows is None else rows, state)


def set_word(row, k, value):
    d = row[K.DATA]
    return row[:K.DATA] + (d[:2 + 64 * k] + format(value, "064x") + d[66 + 64 * k:],) + row[K.DATA + 1:]


def first(rows, address, t0, nth=0):
    return [i for i, r in enumerate(rows) if r[K.ADDR] == address and r[K.T0] == t0][nth]


def assert_same_state(world: F.LoggedCompound, state: K.CompoundChainState):
    eng, got = world.comp, state.comp
    assert (eng.close_factor, eng.liquidation_incentive) == (got.close_factor, got.liquidation_incentive)
    assert {u: sorted(v) for u, v in eng.account_assets.items() if v} == {u: sorted(v) for u, v in got.account_assets.items() if v}
    for sym, m in eng.markets.items():
        g = got.markets[sym]
        for f in ("cash", "total_borrows", "total_reserves", "total_supply", "borrow_index", "reserve_factor", "collateral_factor"):
            assert getattr(m, f) == getattr(g, f), (sym, f)
        # the block of the last accrual is known from the first AccrueInterest on; a market's deployment block is in no log
        assert g.accrual_block in (m.accrual_block, 0), sym
        assert {u: v for u, v in m.account_tokens.items() if v} == {u: v for u, v in g.account_tokens.items() if v}, sym
        assert {u: (b.principal, b.interest_index) for u, b in m.account_borrows.items() if b.principal} == \
               {u: (b.principal, b.interest_index) for u, b in g.account_borrows.items() if b.principal}, sym
        assert m.exchange_rate_stored() == g.exchange_rate_stored()


# ---- the whole history ---------------------------------------------------------------------------
ALL_LEGACY = ("cUSDC", "cETH", "cWBTC", "cDAI")


@pytest.mark.parametrize("legacy", [(), LEGACY, ALL_LEGACY])
def test_a_logged_history_is_rebuilt_exactly_and_passes_every_check(legacy):
    w = F.compound_scenario(legacy=legacy)
    state, rep = rebuild(w)
    s = rep.summary()
    assert s["liquidations"] == 5 and s["checked"] == 5 and s["all_ok"] == 5 and s["match_rate"] == 1.0
    assert s["accrual_checks"] >= 11 and s["accrual_mismatches"] == 0
    assert s["model_checks"] >= 11 and s["model_mismatches"] == 0 and s["accruals_without_known_model"] == 0
    assert s["exchange_checks"] == 10 and s["exchange_mismatches"] == 0     # eight mints, a redeem and a redeemUnderlying
    assert s["borrow_checks"] == 12 and s["borrow_mismatches"] == 0 and s["balance_errors"] == 0
    assert_same_state(w, state)
    assert any(l.borrowed == l.collateral for l in rep.liquidations)        # one liquidation inside a single market
    assert s["eligible_by"] == {"shortfall": 5} and s["close_factor_rule"] == {"close factor": 5}
    assert rep.by_kind["reserves added"] >= 1 and rep.by_kind["reserves reduced"] == 1
    assert "cWBTC" not in state.comp.account_assets.get(F.addr(0x2005), [])          # entered, then left
    if legacy:
        assert rep.by_kind["accrual within the block"] > 0 and dict(rep.direct_transfers) == {"cUSDC": 1}
    else:
        assert s["direct_transfers"] == 0 and s["cash_resyncs"] == 0


def test_the_protocol_share_of_a_seizure_is_read_off_the_two_transfers():
    w = F.compound_scenario()
    state, rep = rebuild(w)
    assert all(l.protocol_share == K.PROTOCOL_SEIZE_SHARE for l in rep.liquidations)
    sh = state.seize_share
    assert sh["cETH"]["with"] == 3 and sh["cETH"]["with_exact_2_8_percent"] == 3 and sh["cETH"]["without"] == 0
    assert sh["cETH"]["first_block_with"] == rep.liquidations[0].block
    w = F.compound_scenario(protocol_seize_share=0)
    state, rep = rebuild(w)
    assert all(l.ok and l.protocol_share == 0 for l in rep.liquidations)
    assert state.seize_share["cETH"]["without"] == 3 and state.seize_share["cETH"]["last_block_without"] == rep.liquidations[-1].block
    assert_same_state(w, state)


# ---- each check can fail -----------------------------------------------------------------------------
def test_a_seizure_one_token_off_fails_that_liquidation_only():
    w = F.compound_scenario()
    usdc = w.ctokens["cUSDC"]["address"]
    i = first(w.rows, usdc, K.T_LIQ)
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 4, K._w(rows[i][K.DATA], 4) + 1)
    _, rep = rebuild(w, rows)
    bad = [l for l in rep.liquidations if not l.ok]
    assert len(bad) == 1 and not bad[0].seize_match and bad[0].eligible and bad[0].close_factor_ok
    assert bad[0].expected_seize == bad[0].seize_tokens - 1


def test_a_wrong_incentive_or_price_breaks_the_seizures():
    w = F.compound_scenario()
    i = first(w.rows, F.UNITROLLER, K.T_INCENTIVE)
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 1, 110 * 10**16)
    _, rep = rebuild(w, rows)
    assert not any(l.seize_match for l in rep.liquidations)
    # the fall of ETH is what put the first borrower under water: without it there is no shortfall
    eth_posts = [i for i, r in enumerate(w.rows) if r[K.ADDR] == F.VIEW and r[K.T0] == K.T_PRICE_HASH and K._w(r[K.DATA], 0) == 1_500 * 10**6]
    assert len(eth_posts) == 1
    rows = [r for i, r in enumerate(w.rows) if i != eth_posts[0]]
    _, rep = rebuild(w, rows)
    l = rep.liquidations[0]
    assert (l.borrowed, l.collateral) == ("cUSDC", "cETH") and not l.eligible and l.shortfall == 0 and not l.ok


def test_a_repayment_above_the_close_factor_is_flagged():
    w = F.compound_scenario()
    i = first(w.rows, F.UNITROLLER, K.T_CLOSE)
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 1, 10**17)                           # a 10% close factor
    _, rep = rebuild(w, rows)
    assert any(not l.close_factor_ok for l in rep.liquidations) and all(l.seize_match for l in rep.liquidations)


def test_changed_interest_is_caught_by_the_accrual_check():
    w = F.compound_scenario()
    dai = w.ctokens["cDAI"]["address"]
    idx = [i for i, r in enumerate(w.rows) if r[K.ADDR] == dai and r[K.T0] == K.T_ACCRUE4 and K._w(r[K.DATA], 1) > 0]
    for word, bump in ((1, 1), (2, 1), (3, 1)):                      # interest, index, total borrows
        rows = list(w.rows)
        rows[idx[1]] = set_word(rows[idx[1]], word, K._w(rows[idx[1]][K.DATA], word) + bump)
        _, rep = rebuild(w, rows)
        assert rep.summary()["accrual_mismatches"] >= 1, word
        assert rep.accrual_mismatches[0]["market"] == "cDAI" and rep.accrual_mismatches[0]["block"] == rows[idx[1]][K.BLOCK]


def test_a_rate_the_model_does_not_give_is_caught_by_the_model_check():
    w = F.compound_scenario()
    params = [i for i, r in enumerate(w.rows) if r[K.T0] == K.T_PARAMS4]
    rows = list(w.rows)
    j = params[2]                                                     # cDAI's model: a different base rate
    rows[j] = set_word(rows[j], 0, K._w(rows[j][K.DATA], 0) + 7)
    _, rep = rebuild(w, rows)
    s = rep.summary()
    assert s["accrual_mismatches"] == 0 and s["model_mismatches"] >= 1 and rep.model_mismatches[0]["market"] == "cDAI"


def test_a_changed_mint_or_borrow_is_caught():
    w = F.compound_scenario()
    usdc = w.ctokens["cUSDC"]["address"]
    i = first(w.rows, usdc, K.T_MINT, 1)
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 2, K._w(rows[i][K.DATA], 2) + 1)     # one cToken too many
    _, rep = rebuild(w, rows)
    assert rep.summary()["exchange_mismatches"] >= 1 and rep.exchange_mismatches[0]["kind"] == "mint"
    i = first(w.rows, usdc, K.T_BORROW)
    rows = list(w.rows)
    rows[i] = set_word(rows[i], 2, K._w(rows[i][K.DATA], 2) + 1)     # the account's new borrow balance
    _, rep = rebuild(w, rows)
    assert rep.summary()["borrow_mismatches"] >= 1
    eth = w.ctokens["cETH"]["address"]
    borrower = F.pad(F.addr(0x2001))
    hit = [k for k, r in enumerate(w.rows) if r[K.ADDR] == eth and r[K.T0] == K.T_TRANSFER and r[K.T2] == borrower]
    rows = [r for k, r in enumerate(w.rows) if k != hit[0]]          # the cTokens of a mint never arrive; they are seized later
    _, rep = rebuild(w, rows)
    assert rep.summary()["balance_errors"] >= 1 and rep.balance_errors[0]["market"] == "cETH"


def test_a_stray_transfer_of_the_underlying_is_cash_for_a_market_that_does_not_log_its_cash():
    w = F.compound_scenario(legacy=LEGACY)
    usdc = w.ctokens["cUSDC"]
    strays = [i for i, r in enumerate(w.rows) if r[K.ADDR] == usdc["underlying"] and K._w(r[K.DATA], 0) == 9_991_544]
    assert len(strays) == 1
    rows = [r for i, r in enumerate(w.rows) if i != strays[0]]
    _, rep = rebuild(w, rows)
    s = rep.summary()
    assert s["direct_transfers"] == 0 and (s["exchange_mismatches"] >= 1 or s["model_mismatches"] >= 1)   # without it the cash is short


def test_an_empty_market_mints_at_the_canonical_rate_when_the_address_book_is_off():
    w = F.compound_scenario()
    book = {s: dict(c) for s, c in w.ctokens.items()}
    book["cDAI"]["initial_exchange_rate"] = 2 * 10**16                # as the saved address book has it for eight markets
    state = K.CompoundChainState(book, F.UNITROLLER, oracle=K.CompoundOracleFeed(book))
    rep = K.replay(w.rows, state)
    assert rep.summary()["exchange_mismatches"] == 0 and rep.summary()["all_ok"] == 5
    assert rep.initial_rate_corrections == {"cDAI": (str(2 * 10**16), str(2 * 10**26))}


# ---- rate models -----------------------------------------------------------------------------------------
def test_the_two_readings_of_the_four_word_parameters_are_settled_by_the_chain():
    base, mult, kink = 9_512_937_595, 10_569_930_661, 9 * 10**17
    words = (base, mult, kink, 40)                                    # the 2019 layout: (base, multiplier, kink, jump as a multiple)
    either = K._JumpEither({"per-block jump multiplier": JumpRateModel(*words),
                            "jump as a multiple (2019)": JumpRateModel(words[0], words[1], words[1] * words[3], words[2])})
    truth = JumpRateModel(base, mult, mult * 40, kink)
    low = (10**24, 10**23, 0)                                         # utilization 9%: the readings differ already
    assert either.settle(*low, truth.borrow_rate(*low)) == truth.borrow_rate(*low)
    assert either.layout == "jump as a multiple (2019)" and len(either.readings) == 1
    high = (10**22, 10**24, 0)                                        # above the kink
    assert either.settle(*high, truth.borrow_rate(*high)) == truth.borrow_rate(*high)
    assert either.settle(*high, truth.borrow_rate(*high) + 1) != truth.borrow_rate(*high) + 1     # a wrong chain rate is not adopted
    # when the chain's rate fits neither reading nothing is settled
    either = K._JumpEither({"a": JumpRateModel(1, 2, 3, kink), "b": JumpRateModel(4, 5, 6, kink)})
    either.settle(*low, 123456789)
    assert either.layout is None and len(either.readings) == 2


def test_a_model_known_only_from_the_address_book_is_checked_too():
    w = F.LoggedCompound()
    model = WhitePaperModel2019(5 * 10**16, 12 * 10**16)
    meta = w.list_market("cDAI", 18, 75 * 10**16, model=JumpRateModel(1, 1, 1, 1), legacy=True)
    w.comp.markets["cDAI"].model = model                              # the engine runs the 2019 model; no event carries its constants
    irm = [r for r in w.rows if r[K.T0] == K.T_NEW_IRM][0]
    address = K._wa(irm[K.DATA], 1)
    rows = [r for r in w.rows if r[K.T0] != K.T_PARAMS4]
    w.chain.rows[:] = rows
    w.set_price("cDAI", 10**6)
    a, b = F.addr(1), F.addr(2)
    w.mint(a, "cDAI", 1_000_000 * E18)
    w.enter(a, "cDAI")
    w.borrow(a, "cDAI", 300_000 * E18)
    w.mine(50_000)
    w.mint(b, "cDAI", 10 * E18)
    w.mine(70_000)
    w.repay(a, "cDAI", 1_000 * E18)
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, models={address: model}, oracle=K.CompoundOracleFeed(w.ctokens))
    rep = K.replay(w.rows, state)
    assert rep.summary()["model_checks"] == 2 and rep.summary()["model_mismatches"] == 0
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER, models={address: WhitePaperModel2019(5 * 10**16, 12 * 10**16, blocks_per_year=2_628_000)})
    rep = K.replay(w.rows, state)
    assert rep.summary()["model_mismatches"] == 2                     # the other blocks-per-year constant does not reproduce the chain
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER)
    rep = K.replay(w.rows, state)
    assert rep.summary()["accruals_without_known_model"] == 2 and rep.summary()["accrual_mismatches"] == 0
    assert meta["legacy"]


# ---- prices ------------------------------------------------------------------------------------------------
CT = {"cETH": {"address": F.addr(0x51), "underlying": None, "decimals": 18, "initial_exchange_rate": 2 * 10**26},
      "cUSDC": {"address": F.addr(0x52), "underlying": F.addr(0x62), "decimals": 6, "initial_exchange_rate": 2 * 10**14},
      "cDAI": {"address": F.addr(0x53), "underlying": F.addr(0x63), "decimals": 18, "initial_exchange_rate": 2 * 10**26},
      "cSAI": {"address": F.addr(0x54), "underlying": F.addr(0x64), "decimals": 18, "initial_exchange_rate": 2 * 10**26},
      "cBAT": {"address": F.addr(0x55), "underlying": F.addr(0x65), "decimals": 18, "initial_exchange_rate": 2 * 10**26},
      "cWBTC": {"address": F.addr(0x56), "underlying": F.addr(0x66), "decimals": 8, "initial_exchange_rate": 2 * 10**16},
      "cUSDT": {"address": F.addr(0x57), "underlying": F.addr(0x67), "decimals": 6, "initial_exchange_rate": 2 * 10**14}}
V1 = F.addr(0x71)


def row(block, address, t0, t1=None, t2=None, t3=None, data="0x", ts=None):
    return (block, 1_560_000_000 + 13 * block if ts is None else ts, 0, 0, "0x" + "0" * 64, address, t0, t1, t2, t3, data, 1)


def posted(block, key, price):
    return row(block, V1, K.T_PRICE_POSTED, data=F.words(F.aword(key), 0, price, price))


def test_the_maker_medianizer_is_the_median_of_live_member_feeders():
    m = K.MakerMedianizer()
    f = [F.addr(0x80 + i) for i in range(4)]
    post = lambda blk, feeder, value, expiry, ts: row(blk, feeder, K.N_FEED_POST, F.pad(F.addr(9)), F.words(value), F.words(expiry), ts=ts)
    poke = lambda blk, guy, ts: row(blk, m.address, K.N_MEDIAN_POKE[0], F.pad(guy), ts=ts)
    assert not m.has and m.value == 0
    for k, (feeder, v) in enumerate(zip(f[:3], (200 * E18, 210 * E18, 190 * E18))):
        m.on_log(post(1, feeder, v, 2_000, 1_000))
        m.on_log(poke(1, feeder, 1_000))
    assert m.has and m.value == 200 * E18 and m.members == set(f[:3])                 # odd count: the middle value
    m.on_log(post(2, f[3], 205 * E18 + 1, 2_000, 1_100))
    assert m.value == 200 * E18                                                       # a post alone changes nothing: the median is taken on poke
    m.on_log(poke(2, f[3], 1_100))
    assert m.value == (200 * E18 + 205 * E18 + 1 + 1) // 2                            # even count: mean of the middle two, half up
    m.on_log(poke(3, F.addr(0x99), 2_000))                                            # every feeder has expired (now < expiry fails)
    assert not m.has and m.value == (200 * E18 + 205 * E18 + 2) // 2                  # the stored value stays, flagged as not valid
    m.on_log(post(4, f[0], 300 * E18, 9_000, 2_100))
    m.on_log(row(4, f[1], K.N_FEED_POKE, F.pad(F.addr(9)), F.words(100 * E18), F.words(9_000), ts=2_100))
    m.on_log(poke(4, f[0], 2_100))
    assert m.has and m.value == 200 * E18                                             # two live feeders: (300 + 100 + 1) // 2
    m.on_log(row(5, f[1], K.N_FEED_VOID, F.pad(F.addr(9)), ts=2_200))
    m.on_log(poke(5, f[0], 2_200))
    assert m.value == 300 * E18
    outsider = F.addr(0xAA)                                                           # posts but never poked the medianizer: not a member
    m.on_log(row(6, outsider, K.N_FEED_POKE, F.pad(F.addr(9)), F.words(1), F.words(9_000), ts=2_300))
    m.on_log(poke(6, f[0], 2_300))
    assert m.value == 300 * E18


def v1_feed(proxy, rows):
    f = K.CompoundOracleFeed(CT, V1)
    f.set_oracle(proxy, 1)
    for r in rows:
        f.on_log(r)
    return f


def maker_rows(value):
    feeder = F.addr(0x80)
    return [row(1, feeder, K.N_FEED_POST, F.pad(F.addr(9)), F.words(value), F.words(10**10)), row(1, K.MAKER_MEDIANIZER, K.N_MEDIAN_POKE[0], F.pad(feeder))]


def test_the_five_price_oracle_proxies_apply_their_own_rules():
    p1, p2, p3, p4, p5 = list(K.V1_PROXY_RULES)
    usdc_key, dai_key, bat = 5 * 10**27, 51 * 10**14, 9 * 10**14
    base = [posted(1, K.V1_KEY_USDC, usdc_key), posted(1, K.V1_KEY_DAI, dai_key), posted(1, CT["cBAT"]["underlying"], bat)] + maker_rows(200 * E18)
    usd = 10**36 // (200 * E18)                                       # one dollar in ETH from the medianizer
    f = v1_feed(p1, base)
    assert f.kind() == "v1 oracle"
    assert (f.price("cETH"), f.price("cBAT"), f.price("cUSDC"), f.price("cSAI")) == (E18, bat, usdc_key, usd)
    assert f.price("cWBTC") is None                                   # nothing posted for it
    ratio = dai_key * 10**30 // usdc_key                              # 1.02
    for proxy in (p2, p3):
        f = v1_feed(proxy, base)
        assert f.price("cUSDC") == usd * 10**12 and f.price("cSAI") == usd * ratio // E18 != usd
    assert v1_feed(p2, base).price("cDAI") is None and v1_feed(p3, base).price("cDAI") == usd * ratio // E18
    # the posted DAI/USDC ratio is held within 5% of one
    high = v1_feed(p3, [posted(1, K.V1_KEY_USDC, usdc_key), posted(1, K.V1_KEY_DAI, 6 * 10**15)] + maker_rows(200 * E18))
    low = v1_feed(p3, [posted(1, K.V1_KEY_USDC, usdc_key), posted(1, K.V1_KEY_DAI, 4 * 10**15)] + maker_rows(200 * E18))
    assert high.price("cDAI") == usd * 105 // 100 and low.price("cDAI") == usd * 95 // 100
    assert v1_feed(p3, base[:3]).price("cUSDC") is None               # no medianizer value yet
    f = v1_feed(p4, base)
    assert (f.price("cUSDC"), f.price("cUSDT"), f.price("cDAI"), f.price("cSAI")) == (usdc_key, usdc_key, dai_key, dai_key)
    f = v1_feed(p5, base)
    assert f.price("cSAI") == dai_key                                 # until the price is frozen
    f.on_log(posted(K.V1_FIXED_FROM[p5], K.V1_KEY_DAI, dai_key + 1))
    assert f.price("cSAI") == K.SAI_FROZEN_PRICE and f.price("cDAI") == dai_key + 1
    assert v1_feed(F.addr(0x1234), base).price("cETH") is None        # an oracle with no known rule gives nothing


def test_the_price_feed_views_keep_their_own_prices_and_fixed_configurations():
    from wmcredit.data.abi import keccak256
    h = lambda s: "0x" + keccak256(s.encode()).hex()
    view1, view2 = F.addr(0x91), F.addr(0x92)

    def string_post(view, symbol, price):
        body = symbol.encode().hex().ljust(64, "0")
        return row(5, view, K.T_PRICE_STR, data="0x" + format(64, "064x") + format(price, "064x") + format(len(symbol), "064x") + body)

    f = K.CompoundOracleFeed(CT, V1)
    for r in (string_post(view1, "ETH", 2_000 * 10**6), string_post(view1, "BTC", 30_000 * 10**6), string_post(view1, "DAI", 1_010_000),
              row(6, view2, K.T_PRICE_HASH, h("ETH"), data=F.words(2_500 * 10**6)), row(6, view2, K.T_PRICE_HASH, h("WBTC"), data=F.words(40_000 * 10**6))):
        f.on_log(r)
    assert f.price("cETH") is None                                    # no oracle set yet
    f.set_oracle(view1, 10)
    assert f.kind() == "view (string symbols)"
    assert f.price("cETH") == 2_000 * 10**18 and f.price("cWBTC") == 30_000 * 10**6 * 10**30 // 10**8
    assert f.price("cDAI") == 1_010_000 * 10**12
    assert f.price("cUSDC") == 10**30 and f.price("cUSDT") == 10**30  # fixed at one dollar: 1e6 x 1e30 / 1e6
    assert f.price("cSAI") == 2_000 * 10**6 * 5285 * 10**12 // 10**18 * 10**12        # a fixed price in ETH
    assert f.price("cBAT") is None
    f.set_oracle(view2, 20)                                           # the next view starts from its own posts
    assert f.kind() == "view (hashed symbols)"
    assert f.price("cETH") == 2_500 * 10**18 and f.price("cWBTC") == 40_000 * 10**6 * 10**30 // 10**8 and f.price("cDAI") is None
    assert [b for b, _ in f.history] == [10, 20]


def test_a_liquidation_whose_prices_are_not_logged_is_reported_as_unpriced():
    w = F.compound_scenario()
    rows = [r for r in w.rows if not (r[K.ADDR] == F.VIEW and r[K.T0] == K.T_PRICE_HASH and K._w(r[K.DATA], 0) in (30_000 * 10**6, 22_000 * 10**6))]
    _, rep = rebuild(w, rows)
    unpriced = [l for l in rep.liquidations if l.status == "no_price"]
    assert len(unpriced) == 1 and unpriced[0].collateral == "cWBTC" and "cWBTC" in unpriced[0].note
    assert rep.summary()["checked"] == 4 and rep.summary()["all_ok"] == 4


# ---- more ways a check must fail ---------------------------------------------------------------------------
def test_a_changed_redeem_is_caught_in_both_of_its_forms():
    w = F.compound_scenario()
    dai, usdc = w.ctokens["cDAI"]["address"], w.ctokens["cUSDC"]["address"]
    # redeem by tokens on cDAI, redeemUnderlying by amount on cUSDC. One cDAI token unit is worth 2e8 wei of DAI,
    # so an amount moved by less than that is still what redeemUnderlying would log; the bump is larger.
    # Likewise 5,000 cUSDC token units make one unit of USDC, so a token count moved by one is what a redeem by
    # tokens of that count would log.
    for market, word, bump in ((dai, 2, 1), (dai, 1, 10**10), (usdc, 2, 10_000), (usdc, 1, 1)):
        i = first(w.rows, market, K.T_REDEEM)
        rows = list(w.rows)
        rows[i] = set_word(rows[i], word, K._w(rows[i][K.DATA], word) + bump)
        rep = rebuild(w, rows)[1]
        assert rep.summary()["exchange_mismatches"] >= 1 and rep.exchange_mismatches[0]["kind"] == "redeem", (market, word)
    # redeemUnderlying rounds the other way: its tokens follow from the amount, and the amount from the tokens would be less
    i = first(w.rows, usdc, K.T_REDEEM)
    amount, tokens = K._w(w.rows[i][K.DATA], 1), K._w(w.rows[i][K.DATA], 2)
    state = K.CompoundChainState(w.ctokens, F.UNITROLLER)
    for r in w.rows[:i]:
        state.apply(r)
    xr = state.comp.markets["cUSDC"].exchange_rate_stored()
    assert tokens == amount * 10**18 // xr and xr * tokens // 10**18 != amount


def test_interest_and_totals_are_tied_together():
    w = F.compound_scenario()
    dai = w.ctokens["cDAI"]["address"]
    idx = [i for i, r in enumerate(w.rows) if r[K.ADDR] == dai and r[K.T0] == K.T_ACCRUE4 and K._w(r[K.DATA], 1) > 0]
    i = idx[1]
    # interest and total borrows raised together: the sum still closes, the rate behind the interest does not
    rows = list(w.rows)
    rows[i] = set_word(set_word(rows[i], 1, K._w(rows[i][K.DATA], 1) + 10**9), 3, K._w(rows[i][K.DATA], 3) + 10**9)
    rep = rebuild(w, rows)[1]
    assert rep.summary()["accrual_mismatches"] >= 1 and rep.accrual_mismatches[0]["block"] == rows[i][K.BLOCK]
    # the total borrows of a Borrow event
    j = first(w.rows, dai, K.T_BORROW)
    rows = list(w.rows)
    rows[j] = set_word(rows[j], 3, K._w(rows[j][K.DATA], 3) + 1)
    rep = rebuild(w, rows)[1]
    assert rep.summary()["borrow_mismatches"] >= 1 and rep.borrow_mismatches[0]["total_borrows"][0] != rep.borrow_mismatches[0]["total_borrows"][1]
    # an accrual of a market nobody borrows from must still be a no-interest accrual
    eth = w.ctokens["cETH"]["address"]
    quiet = [i for i, r in enumerate(w.rows) if r[K.ADDR] == eth and r[K.T0] == K.T_ACCRUE4]
    assert len(quiet) >= 2 and all(K._w(w.rows[i][K.DATA], 1) == 0 for i in quiet)
    rows = list(w.rows)
    rows[quiet[-1]] = set_word(rows[quiet[-1]], 1, 5)
    assert rebuild(w, rows)[1].summary()["accrual_mismatches"] >= 1


def test_an_accrual_within_a_block_must_change_nothing():
    w = F.compound_scenario(legacy=LEGACY)
    usdc = w.ctokens["cUSDC"]["address"]
    same = []
    last = {}
    for i, r in enumerate(w.rows):
        if r[K.ADDR] == usdc and r[K.T0] == K.T_ACCRUE3:
            if last.get("block") == r[K.BLOCK]:
                same.append(i)
            last["block"] = r[K.BLOCK]
    assert same
    rows = list(w.rows)
    rows[same[0]] = set_word(rows[same[0]], 0, 1)                    # one unit of interest with no block passed
    rep = rebuild(w, rows)[1]
    assert rep.summary()["accrual_mismatches"] >= 1 and rep.accrual_mismatches[0]["blocks"] == 0


def test_a_price_missing_for_another_market_of_the_borrower_leaves_the_shortfall_unjudged():
    w = F.compound_scenario()
    dai_posts = [i for i, r in enumerate(w.rows) if r[K.ADDR] == F.VIEW and r[K.T0] == K.T_PRICE_HASH and K._w(r[K.DATA], 0) == 1_001_000]
    assert len(dai_posts) == 1
    rows = [r for i, r in enumerate(w.rows) if i != dai_posts[0]]
    rep = rebuild(w, rows)[1]
    last = rep.liquidations[-1]                                      # cUSDC against cETH, for a borrower who also owes cDAI
    assert (last.borrowed, last.collateral, last.status) == ("cUSDC", "cETH", "no_price")
    assert last.note == "shortfall not computed: no oracle price for cDAI" and last.seize_match and last.eligible is None
    assert rep.summary()["no_price"] == 4 and rep.summary()["checked"] == 1


def test_the_first_jump_model_logs_its_constants_in_another_order():
    for jump in (None, 40):
        w = F.LoggedCompound()
        w.list_market("cETH", 18, 75 * 10**16)
        w.list_market("cDAI", 18, 75 * 10**16, jump_2019=jump)
        w.set_price("cETH", 2_000 * 10**6)
        w.set_price("cDAI", 10**6)
        a, b = F.addr(1), F.addr(2)
        w.mint(a, "cDAI", 1_000_000 * E18)
        w.mint(b, "cETH", 1_000 * E18)
        w.enter(b, "cETH")
        w.borrow(b, "cDAI", 100_000 * E18)                           # 10% of the pool: below the kink
        for amount in (50_000, 600_000, 200_000):                    # then 15%, 75% and 95%: across the kink of 90%
            w.mine(20_000)
            w.borrow(b, "cDAI", amount * E18)
        w.mine(20_000)
        w.repay(b, "cDAI", 1_000 * E18)
        state, rep = rebuild(w)
        s = rep.summary()
        # four accruals are logged; the first has no earlier accrual to project from (the market was borrowed from
        # in the block it was listed, so that accrual already carries debt), the last is above the kink
        assert s["model_checks"] == 3 and s["model_mismatches"] == 0 and s["accrual_mismatches"] == 0, jump
        assert state.comp.markets["cDAI"].total_borrows * 10 > 9 * (state.comp.markets["cDAI"].cash + state.comp.markets["cDAI"].total_borrows)
        model = state.model_of["cDAI"]
        assert state.model_layout.get(model) == ("jump as a multiple (2019)" if jump else "per-block jump multiplier")
        assert_same_state(w, state)


def test_only_the_borrow_pause_enters_the_deprecation_rule_and_the_record_says_which_rule_allowed_the_call():
    w = F.LoggedCompound()
    for sym, dec, cf in (("cETH", 18, 75 * 10**16), ("cSAI", 18, 75 * 10**16)):
        w.list_market(sym, dec, cf)
    w.set_price("cETH", 2_000 * 10**6)
    w.set_price("cSAI", 10**6)
    lender, b, liq = F.addr(1), F.addr(2), F.addr(3)
    w.mint(lender, "cSAI", 1_000_000 * E18)
    w.mint(b, "cETH", 100 * E18)
    w.enter(b, "cETH")
    w.borrow(b, "cSAI", 50_000 * E18)                                # a third of what the collateral allows
    w.mine(1_000)
    w.pause("cSAI", "Mint", True)                                    # some other pause: not the deprecation condition
    w.set_collateral_factor("cSAI", 0)
    w.set_reserve_factor("cSAI", 10**18)
    state, _ = rebuild(w)
    assert not state.comp.markets["cSAI"].borrow_guardian_paused and not state.comp.is_deprecated(state.comp.markets["cSAI"])
    w.pause("cSAI", "Borrow", True)
    state, _ = rebuild(w)
    assert state.comp.is_deprecated(state.comp.markets["cSAI"])
    w.mine(10)
    w.liquidate(liq, b, "cSAI", "cETH", 40_000 * E18)                # no shortfall, and four fifths of the balance
    state, rep = rebuild(w)
    l = rep.liquidations[0]
    assert l.ok and l.shortfall == 0 and l.eligible_by == "deprecated market" and l.close_factor_rule == "deprecated market"
    assert rep.summary()["eligible_by"] == {"deprecated market": 1}
    assert_same_state(w, state)
    # without the pause log the market is not deprecated, and the same call is neither allowed nor within the close factor
    rows = [r for r in w.rows if not (r[K.T0] == K.T_PAUSED and "426f72726f77" in r[K.DATA])]
    l = rebuild(w, rows)[1].liquidations[0]
    assert not l.eligible and not l.close_factor_ok and not l.ok and l.seize_match


def test_a_logged_cash_that_differs_from_the_tracked_one_is_counted():
    w = F.compound_scenario()
    dai = w.ctokens["cDAI"]["address"]
    accr = [i for i, r in enumerate(w.rows) if r[K.ADDR] == dai and r[K.T0] == K.T_ACCRUE4]
    rows = list(w.rows)
    rows[accr[3]] = set_word(rows[accr[3]], 0, K._w(rows[accr[3]][K.DATA], 0) + 10**18)          # one DAI appears with no event
    rep = rebuild(w, rows)[1]
    assert rep.cash_resyncs["cDAI"] >= 1 and rep.summary()["cash_resyncs"] >= 1


def test_a_view_that_reports_a_price_uses_it_over_its_fixed_configuration():
    from wmcredit.data.abi import keccak256
    view = F.addr(0x93)
    f = K.CompoundOracleFeed(CT, V1)
    f.set_oracle(view, 1)
    f.on_log(row(2, view, K.T_PRICE_HASH, "0x" + keccak256(b"ETH").hex(), data=F.words(2_000 * 10**6)))
    assert f.price("cUSDC") == 10**30                                # nothing reported for USDC: the fixed dollar
    f.on_log(row(3, view, K.T_PRICE_HASH, "0x" + keccak256(b"USDC").hex(), data=F.words(999_000)))
    assert f.price("cUSDC") == 999_000 * 10**24                      # a reported price takes precedence
