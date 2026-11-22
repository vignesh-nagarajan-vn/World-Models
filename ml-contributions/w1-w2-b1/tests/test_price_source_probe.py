"""The search for unlogged price formulas (experiments/w1_probe_price_sources.py).

A market is built where some reserves are priced through adapters: the oracle
logs the adapter's address and nothing about what it computes. The probe must
recover each formula from the liquidation amounts, and the main replay must
then match those liquidations with the recovered adapters and leave them
unpriced without.
"""
import importlib.util
import os

import chain_fixtures as F
from wmcredit.protocol import aave_chain as C

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("w1_probe_price_sources", os.path.join(HERE, "..", "experiments", "w1_probe_price_sources.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

ETH = 10**18
GUSD_ADAPTER, ENS_ADAPTER, SUSD_ADAPTER, WBTC_ADAPTER = (F.addr(0xAD00 + i) for i in range(4))


def adapter_world():
    """Four adapter-priced reserves, each liquidated several times while the feeds move."""
    w = F.LoggedAave()
    lender, liq = F.addr(1), F.addr(2)
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=F.WETH)
    w.list_reserve("GUSD", 2, 0, 0, 0)                                # borrowed only
    w.list_reserve("ENS", 18, 5000, 6000, 10800)
    w.list_reserve("sUSD", 18, 0, 0, 0)
    w.list_reserve("WBTC", 8, 7000, 7500, 10650)
    feeds = {"e": 2_000 * 10**8, "ens": 20 * 10**8, "susd_eth": 5 * 10**14, "btc_eth": 15 * ETH, "wbtc_btc": 99_900_000}
    spec = {}

    def reprice():
        e = feeds["e"]
        w.set_eth_usd(e)
        spec[ENS_ADAPTER] = {"kind": "usd_feed", "proxy": w.post("ENS/USD", feeds["ens"])}
        spec[SUSD_ADAPTER] = {"kind": "eth_via_usd", "proxy": w.post("sUSD/ETH", feeds["susd_eth"])}
        spec[WBTC_ADAPTER] = {"kind": "product", "scale": 10**8, "proxies": (w.post("BTC/ETH", feeds["btc_eth"]), w.post("WBTC/BTC", feeds["wbtc_btc"]))}
        spec[GUSD_ADAPTER] = {"kind": "usd_fixed", "usd": 10**8}
        w.set_price("WETH", ETH)
        w.set_adapter_price("GUSD", GUSD_ADAPTER, 10**8 * 10**18 // e)
        w.set_adapter_price("ENS", ENS_ADAPTER, feeds["ens"] * 10**18 // e)
        w.set_adapter_price("sUSD", SUSD_ADAPTER, (feeds["susd_eth"] * e // 10**18) * 10**18 // e)
        w.set_adapter_price("WBTC", WBTC_ADAPTER, feeds["btc_eth"] * feeds["wbtc_btc"] // 10**8)

    reprice()
    w.deposit(lender, "GUSD", 10**12)
    w.deposit(lender, "sUSD", 10**9 * ETH)
    w.deposit(lender, "WETH", 10_000 * ETH)
    borrowers = [F.addr(0x100 + i) for i in range(12)]
    for i, b in enumerate(borrowers):
        if i % 3 == 0:                                                 # WETH against GUSD
            w.deposit(b, "WETH", (10 + i) * ETH)
            w.borrow(b, "GUSD", (15_000 + 1_371 * i) * 100)
        elif i % 3 == 1:                                               # ENS against sUSD
            w.deposit(b, "ENS", (1_000 + 37 * i) * ETH)
            w.borrow(b, "sUSD", (9_000 + 411 * i) * ETH)
        else:                                                          # WBTC against WETH
            w.deposit(b, "WBTC", (2 + i) * 10**8)
            w.borrow(b, "WETH", 9 * (2 + i) * ETH)
    w.mine(86_400 * 3)
    for step in range(4):
        feeds["e"] = feeds["e"] * 83 // 100 + 12_345                   # ETH falls: GUSD and sUSD debts weigh more
        feeds["ens"] = feeds["ens"] * 78 // 100 + 77
        feeds["susd_eth"] = feeds["susd_eth"] * 121 // 100 + 9
        feeds["btc_eth"] = feeds["btc_eth"] * 80 // 100 + 123_456_789
        feeds["wbtc_btc"] -= 1_111
        reprice()
        w.mine(60)
        for i, b in enumerate(borrowers):
            pair = (("WETH", "GUSD"), ("ENS", "sUSD"), ("WBTC", "WETH"))[i % 3]
            w.pool.now = w.chain.ts
            if w.pool.user_account_data(b).health_factor < ETH and w.pool.reserves[w.a(pair[0])].scaled_atoken.get(b, 0) > 0:
                w.liquidate(liq, pair[0], pair[1], b, F.UINT if (i + step) % 2 else 10**(4 if pair[1] == "GUSD" else 20))
        w.mine(86_400)
    return w, spec


def test_adapters_are_what_the_engine_ran_on_and_without_them_nothing_is_priced():
    w, spec = adapter_world()
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, adapters=spec)
    rep = C.replay(w.rows, state)
    s = rep.summary()
    assert s["liquidations"] >= 12 and s["checked"] == s["liquidations"] and s["all_ok"] == s["checked"]
    assert {l.adapter for l in rep.liquidations} >= {"GUSD", "ENS,sUSD", "WBTC"}
    state = C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, adapters={})
    rep = C.replay(w.rows, state)
    assert rep.summary()["checked"] == 0 and rep.summary()["no_price"] == s["liquidations"]
    wrong = dict(spec, **{GUSD_ADAPTER: {"kind": "usd_fixed", "usd": 10**8 + 10**5}})     # a tenth of a cent off
    rep = C.replay(w.rows, C.AaveChainState(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, adapters=wrong))
    assert all(not l.amount_match for l in rep.liquidations if l.debt == "GUSD") and any(l.debt == "GUSD" for l in rep.liquidations)


def test_the_probe_recovers_each_formula_from_the_amounts():
    w, spec = adapter_world()
    # GUSD and WBTC are each the one unknown of their liquidations; ENS and sUSD are liquidated against each
    # other, so each is probed with the other one known
    for unknown, known in ((GUSD_ADAPTER, ()), (WBTC_ADAPTER, ()), (ENS_ADAPTER, (SUSD_ADAPTER,)), (SUSD_ADAPTER, (ENS_ADAPTER,))):
        probe = P.SourceProbe(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, adapters={k: spec[k] for k in known})
        C.replay(w.rows, probe)
        table = {e["source"]: e for e in probe.table()}
        assert unknown in table, unknown
        entry = table[unknown]
        best = entry["formulas"][0]
        assert best["reproduced"] == best["tried"] >= 3 and best["failed"] == 0, (unknown, entry)
        assert best["reproduced"] == entry["probed"] or spec[unknown]["kind"] == "usd_fixed"    # a constant is tried where the amounts pin it
        kind = spec[unknown]["kind"]
        if kind == "usd_fixed":
            assert best["formula"] == "usd_fixed:100000000"
        elif kind == "usd_feed":
            assert best["formula"].startswith("usd:") and spec[unknown]["proxy"] in list(best["readers"].values())[0]
        elif kind == "eth_via_usd":
            assert best["formula"].startswith("via_usd:") and spec[unknown]["proxy"] in list(best["readers"].values())[0]
        else:
            assert best["formula"].startswith("product8:")
            assert sorted(r for rs in best["readers"].values() for r in rs) == sorted(spec[unknown]["proxies"])
        assert "(none)" not in probe.votes[unknown]


def test_the_probe_says_so_when_no_formula_fits():
    w, spec = adapter_world()
    liq = [i for i, r in enumerate(w.rows) if r[C.ADDR] == F.POOL and r[C.T0] == C.T_LIQ and C._a(r[C.T2]) == w.a("GUSD")]
    rows = list(w.rows)
    for i in liq:                                                     # seized amounts that no price in the family explains
        d = rows[i][C.DATA]
        rows[i] = rows[i][:C.DATA] + (d[:66] + format(C._w(d, 1) * 3 // 2, "064x") + d[130:],) + rows[i][C.DATA + 1:]
    probe = P.SourceProbe(w.reserves, F.POOL, F.CONFIGURATOR, F.ORACLE, adapters={}, pair_families=False)
    C.replay(rows, probe)
    assert probe.votes[GUSD_ADAPTER]["(none)"] == probe.probed[GUSD_ADAPTER] == len(liq)
