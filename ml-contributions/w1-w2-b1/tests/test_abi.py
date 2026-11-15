"""ABI decoders (item 7): Keccak against published vectors, topics and field
decoding against real logs saved by the RQ1 event count, hand-built logs with
known contents, and a round trip of engine-generated histories through raw
logs and back into the replayer. Nothing here touches the network."""
import json
import os

import pytest

from wmcredit.data.abi import (AAVE_V2_EVENTS, COMPOUND_V2_EVENTS, AddressBook, EventSpec, LogDecoder, decode_event,
                               encode_event, keccak256, normalise_log, topic0)
from wmcredit.protocol.replay import Replayer

RQ1 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rq1-governance-events"))
HAVE_RQ1 = os.path.exists(os.path.join(RQ1, "raw", "aave_v2_main_cfg.json"))

A = {e.name: e for e in AAVE_V2_EVENTS if e.name != "Burn"}
C = {e.name: e for e in COMPOUND_V2_EVENTS if not (e.name == "AccrueInterest" and len(e.inputs) == 3)}
POOL = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
CONFIGURATOR = "0x311bb771e4f8952e6da169b425e7e92d6ac45756"
COMPTROLLER = "0x3d9819210a31b4961b30ef54be2aed79b9c9cd3b"
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
USDC = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"


def w(x: int) -> str:
    return f"{x:064x}"


def aw(addr: str) -> str:
    return addr[2:].lower().rjust(64, "0")


# ---- Keccak ---------------------------------------------------------------------------
def test_keccak_published_vectors():
    assert keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert keccak256(b"abc").hex() == "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"
    assert topic0("Transfer(address,address,uint256)") == "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


def test_keccak_block_boundaries_against_pycryptodome():
    keccak = pytest.importorskip("Crypto.Hash.keccak")
    import random
    rng = random.Random(0)
    for n in [0, 1, 55, 135, 136, 137, 271, 272, 273, 1000]:
        b = bytes(rng.getrandbits(8) for _ in range(n))
        assert keccak.new(digest_bits=256, data=b).digest() == keccak256(b)


def test_topics_recalled_for_the_user_action_events():
    """Topic hashes written down independently of this module's signatures.
    A wrong field type in a signature would change the hash."""
    assert A["Deposit"].topic == "0xde6857219544bb5b7746f48ed30be6386fefc61b2f864cacf559893bf50fd951"
    assert A["Borrow"].topic == "0xc6a898309e823ee50bac64e45ca8adba6690e99e7841c45d754e2a38e9019d9b"
    assert A["Repay"].topic == "0x4cdde6e09bb755c9a5589ebaec640bbfedff1362d4b255ebf8339782b9942faa"
    assert A["LiquidationCall"].topic == "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
    assert A["AnswerUpdated"].topic == "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
    assert C["Mint"].topic == "0x4c209b5fc8ad50758f13e2e1088ba56a560dff690a1c6fef26394f4c03821c4f"
    assert C["Redeem"].topic == "0xe5b754fb1abb7f01b499791d0b820ae3b6af3424ac1c59768edb53f4ec31a929"
    assert C["Borrow"].topic == "0x13ed6866d4e1ee6da46f845c46d7e54120883d75c5ea9a2dacc1c4ca8984ab80"
    assert C["RepayBorrow"].topic == "0x1a2a22cb034d26d1854bdc6666a5b91fe25efbbb5dcad3b0355478d6f5c362a1"
    assert C["LiquidateBorrow"].topic == "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"
    assert C["AccrueInterest"].topic == "0x4dec04e750ca11537cabcd8a9eab06494de08da3735bc8871cd41250e190bc04"
    assert C["MarketEntered"].topic == "0x3ab23ab0d51cccc0c3085aec51f99228625aa1a922b3a8ca89a26b0f2027a1a5"


def test_no_topic_collisions():
    for evs in (AAVE_V2_EVENTS, COMPOUND_V2_EVENTS):
        assert len({e.topic for e in evs}) == len(evs)


# ---- real logs saved by the RQ1 event count -----------------------------------------------
@pytest.mark.skipif(not HAVE_RQ1, reason="rq1-governance-events/raw not available")
def test_real_aave_v2_configurator_logs_match_the_event_csv():
    import pandas as pd
    logs = json.load(open(os.path.join(RQ1, "raw", "aave_v2_main_cfg.json")))
    res = LogDecoder(AddressBook(configurators=[CONFIGURATOR])).decode(logs)
    got = {}
    for e in res.events:
        if e["type"] == "param" and e["parameter"] == "collateral_configuration":
            for k, v in e["new"].items():
                got[(e["tx"], e["log_index"], e["asset"], k)] = int(v)
        elif e["type"] == "param" and e["parameter"] == "reserve_factor":
            got[(e["tx"], e["log_index"], e["asset"], "reserve_factor")] = int(e["new"])
    assert len(got) > 500
    csv = pd.read_csv(os.path.join(RQ1, "out", "risk_parameter_changes.csv"))
    csv = csv[(csv.protocol == "aave_v2_main") & csv.parameter.isin(["ltv", "liquidation_threshold", "liquidation_bonus", "reserve_factor"])]
    assert len(csv) > 300
    for row in csv.itertuples(index=False):
        new = int(float(row.new))
        if row.parameter == "liquidation_bonus" and got[(row.tx, int(row.log_index), row.market, row.parameter)] >= 10000:
            new += 10000                                   # the CSV stores the bonus net of 100%
        assert got[(row.tx, int(row.log_index), row.market, row.parameter)] == new
    # every log was either decoded, set aside with a reason, or counted as skipped
    assert all(e["timestamp"] > 1_600_000_000 and e["block"] > 11_000_000 for e in res.events)
    reasons = {u["reason"].split(" 0x")[0] for u in res.unresolved}
    assert reasons <= {"rate strategy", "reserve"}          # strategy constants and decimals are not in logs
    assert sum(res.skipped.values()) + len(res.unresolved) + len({(e["tx"], e["log_index"]) for e in res.events}) == len(logs)


@pytest.mark.skipif(not HAVE_RQ1, reason="rq1-governance-events/raw not available")
def test_real_compound_comptroller_logs_match_the_event_csv():
    import pandas as pd
    csv = pd.read_csv(os.path.join(RQ1, "out", "risk_parameter_changes.csv"))
    csv = csv[csv.protocol == "compound_v2"]
    book = AddressBook(comptrollers=[COMPTROLLER], ctokens=dict(zip(csv.market, csv.symbol)))
    logs = []
    for name in ("comp_cf", "comp_cl", "comp_li", "comp_bc"):
        logs += json.load(open(os.path.join(RQ1, "raw", name + ".json")))
    res = LogDecoder(book).decode(logs)
    got = {(e["tx"], e["log_index"], e["parameter"]): e for e in res.events if e["type"] == "param"}
    n = 0
    for row in csv[csv.parameter == "collateral_factor"].itertuples(index=False):
        e = got[(row.tx, int(row.log_index), "collateral_factor")]
        assert e["symbol"] == row.symbol
        assert abs(int(e["new"]) - float(row.new) * 10**18) < 10**6 and abs(int(e["old"]) - float(row.old) * 10**18) < 10**6
        n += 1
    assert n > 100
    cl = [e for e in res.events if e.get("parameter") == "close_factor"]
    assert len(cl) == 1 and int(cl[0]["new"]) == 5 * 10**17 and cl[0]["block"] == 0x75A7D5       # 0.5, set at deployment
    assert any(e.get("parameter") == "borrow_cap" for e in res.events) and any(e.get("parameter") == "liquidation_incentive" for e in res.events)
    # blockscout pads topics with nulls; an unknown cToken is reported, not guessed
    assert all("is not in the address book" in u["reason"] for u in res.unresolved)


@pytest.mark.skipif(not HAVE_RQ1, reason="rq1-governance-events/raw not available")
def test_real_ctoken_reserve_factor_logs():
    addr = "0x39aa39c021dfbae8fac545936693ac917d5e7563"           # cUSDC
    logs = json.load(open(os.path.join(RQ1, "raw", f"ctok_rf_{addr}.json")))
    res = LogDecoder(AddressBook(ctokens={addr: "cUSDC"})).decode(logs)
    rf = [e for e in res.events if e.get("parameter") == "reserve_factor"]
    assert len(rf) == len(logs) and all(e["symbol"] == "cUSDC" for e in rf)
    first_2020 = [e for e in rf if e["tx"] == "0xb7b3ffcb3adf5b5a10770851d1ecb674d713f160232da7d1f42ab82c7e01650e"][0]
    assert int(first_2020["old"]) == 10**17 and int(first_2020["new"]) == 5 * 10**16          # 10% -> 5%, the CSV's second row


# ---- hand-built logs with known contents ---------------------------------------------------
USER = "0x00000000000000000000000000000000000000a1"
LIQ = "0x00000000000000000000000000000000000000b2"
PAYER = "0x00000000000000000000000000000000000000c3"


def test_hand_built_aave_liquidation_call_bigquery_layout():
    """LiquidationCall written out word by word: 1000 USDC of debt covered,
    0.525 WETH seized, liquidator LIQ, receiveAToken false."""
    log = {"block_number": 12_000_000, "block_timestamp": "2021-03-08T14:30:00+00:00", "log_index": 17,
           "transaction_hash": "0xAB" + "0" * 62, "address": POOL.upper().replace("0X", "0x"),
           "topics": ["0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286", "0x" + aw(WETH), "0x" + aw(USDC), "0x" + aw(USER)],
           "data": "0x" + w(1000 * 10**6) + w(525 * 10**15) + aw(LIQ) + w(0)}
    res = LogDecoder(AddressBook(lending_pools=[POOL], asset_keys={WETH: "WETH", USDC: "USDC"})).decode([log])
    assert res.unresolved == [] and len(res.events) == 1
    assert res.events[0] == {"protocol": "aave_v2", "block": 12_000_000, "timestamp": 1615213800, "type": "liquidation_call",
                             "tx": "0xab" + "0" * 62, "log_index": 17, "user": USER, "collateral_asset": "WETH", "debt_asset": "USDC",
                             "debt_to_cover": "1000000000", "liquidated_collateral_amount": "525000000000000000",
                             "liquidator": LIQ, "receive_atoken": False}


def test_hand_built_aave_user_actions_blockscout_layout():
    def log(i, topics, data, address=POOL):
        return {"address": address, "blockNumber": hex(12_000_100), "timeStamp": hex(1_615_300_000), "logIndex": hex(i) if i else "0x",
                "transactionHash": "0x" + f"{i:064x}", "topics": topics + [None] * (4 - len(topics)), "data": data}
    VDEBT = "0x00000000000000000000000000000000000000d4"
    logs = [
        # Deposit(reserve, user, onBehalfOf, amount, referral): PAYER deposits 2 WETH for USER
        log(0, [A["Deposit"].topic, "0x" + aw(WETH), "0x" + aw(USER), "0x" + w(0)], "0x" + aw(PAYER) + w(2 * 10**18)),
        # Borrow(reserve, user, onBehalfOf, amount, rateMode, rate, referral): PAYER draws 500 USDC against USER's credit, variable
        log(1, [A["Borrow"].topic, "0x" + aw(USDC), "0x" + aw(USER), "0x" + w(0)], "0x" + aw(PAYER) + w(500 * 10**6) + w(2) + w(3 * 10**25)),
        # Repay(reserve, user, repayer, amount): PAYER repays 100 USDC of USER's debt, and the variable debt token burns
        log(2, [[e for e in AAVE_V2_EVENTS if e.name == "Burn" and len(e.inputs) == 3][0].topic, "0x" + aw(USER)], "0x" + w(100 * 10**6) + w(10**27), VDEBT),
        log(3, [A["Repay"].topic, "0x" + aw(USDC), "0x" + aw(USER), "0x" + aw(PAYER)], "0x" + w(100 * 10**6)),
        log(4, [A["ReserveUsedAsCollateralDisabled"].topic, "0x" + aw(WETH), "0x" + aw(USER)], "0x"),
        log(5, [A["Withdraw"].topic, "0x" + aw(WETH), "0x" + aw(USER), "0x" + aw(PAYER)], "0x" + w(10**18)),
        log(6, [A["FlashLoan"].topic, "0x" + aw(LIQ), "0x" + aw(LIQ), "0x" + aw(USDC)], "0x" + w(10**12) + w(9 * 10**8) + w(0)),
    ]
    logs[2]["transactionHash"] = logs[3]["transactionHash"]            # the burn and the repay share a transaction
    book = AddressBook(lending_pools=[POOL], asset_keys={WETH: "WETH", USDC: "USDC"}, debt_tokens={VDEBT: (USDC, 2)})
    res = LogDecoder(book).decode(list(reversed(logs)))               # input order must not matter
    ev = res.events
    assert [e["type"] for e in ev] == ["deposit", "borrow", "repay", "set_collateral", "withdraw", "flashloan"]
    assert [e["log_index"] for e in ev] == [0, 1, 3, 4, 5, 6] and all(e["block"] == 12_000_100 and e["timestamp"] == 1_615_300_000 for e in ev)
    assert (ev[0]["user"], ev[0]["on_behalf_of"], ev[0]["asset"], ev[0]["amount"]) == (PAYER, USER, "WETH", str(2 * 10**18))
    assert (ev[1]["user"], ev[1]["caller"], ev[1]["rate_mode"], ev[1]["amount"]) == (USER, PAYER, 2, "500000000")     # the debtor is onBehalfOf
    assert (ev[2]["user"], ev[2]["on_behalf_of"], ev[2]["rate_mode"], ev[2]["amount"]) == (PAYER, USER, 2, "100000000")
    assert ev[3]["use"] is False and ev[3]["user"] == USER
    assert (ev[4]["user"], ev[4]["amount"]) == (USER, str(10**18))
    assert (ev[5]["asset"], ev[5]["premium"]) == ("USDC", "900000000")
    # without the debt-token map the repay carries no rate mode (the replayer then assumes variable)
    res2 = LogDecoder(AddressBook(lending_pools=[POOL])).decode(logs)
    assert "rate_mode" not in [e for e in res2.events if e["type"] == "repay"][0]
    assert [e for e in res2.events if e["type"] == "repay"][0]["asset"] == USDC       # default asset key: the address


def test_hand_built_compound_logs():
    CETH, CUSDC = "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5", "0x39aa39c021dfbae8fac545936693ac917d5e7563"
    book = AddressBook(comptrollers=[COMPTROLLER], ctokens={CETH: "cETH", CUSDC: "cUSDC"})
    base = {"block_number": 13_000_000, "block_timestamp": 1_628_000_000, "transaction_hash": "0x" + "1" * 64}
    string_data = aw(CUSDC) + w(0x60) + w(1) + w(6) + b"Borrow".hex().ljust(64, "0")
    logs = [
        # LiquidateBorrow(liquidator, borrower, repayAmount, cTokenCollateral, seizeTokens), emitted by cUSDC
        {**base, "log_index": 5, "address": CUSDC, "topics": [C["LiquidateBorrow"].topic],
         "data": "0x" + aw(LIQ) + aw(USER) + w(250 * 10**6) + aw(CETH) + w(6_543_210_000)},
        {**base, "log_index": 1, "address": CETH, "topics": [C["Mint"].topic], "data": "0x" + aw(USER) + w(3 * 10**18) + w(149 * 10**8)},
        {**base, "log_index": 2, "address": COMPTROLLER, "topics": [C["MarketEntered"].topic], "data": "0x" + aw(CETH) + aw(USER)},
        {**base, "log_index": 3, "address": CUSDC, "topics": [C["AccrueInterest"].topic],
         "data": "0x" + w(10**12) + w(12345) + w(1_050_000_000_000_000_000) + w(777 * 10**9)},
        {**base, "log_index": 4, "address": CUSDC, "topics": [C["Borrow"].topic], "data": "0x" + aw(USER) + w(600 * 10**6) + w(600 * 10**6) + w(778 * 10**9)},
        {**base, "log_index": 6, "address": CUSDC, "topics": [C["RepayBorrow"].topic],
         "data": "0x" + aw(PAYER) + aw(USER) + w(50 * 10**6) + w(300 * 10**6) + w(777 * 10**9)},
        {**base, "log_index": 7, "address": CETH, "topics": [C["Redeem"].topic], "data": "0x" + aw(USER) + w(10**18) + w(4_990_000_000)},
        {**base, "log_index": 8, "address": COMPTROLLER, "topics": [C["ActionPaused"].topic], "data": "0x" + string_data},
        {**base, "log_index": 9, "address": COMPTROLLER, "topics": [C["NewBorrowCap"].topic, "0x" + aw(CUSDC)], "data": "0x" + w(10**15)},
        {**base, "log_index": 10, "address": "0x00000000000000000000000000000000000000ee", "topics": [C["Mint"].topic], "data": "0x"},
        {**base, "log_index": 11, "address": CETH, "topics": ["0x" + "9" * 64], "data": "0x"},
    ]
    res = LogDecoder(book).decode(logs)
    t = {e["type"]: e for e in res.events}
    assert [e["type"] for e in res.events] == ["mint", "enter_market", "accrue", "borrow", "liquidate", "repay", "redeem", "borrow_paused", "param"]
    assert t["liquidate"] == {"protocol": "compound_v2", "block": 13_000_000, "timestamp": 1_628_000_000, "type": "liquidate", "tx": "0x" + "1" * 64,
                              "log_index": 5, "liquidator": LIQ, "borrower": USER, "borrowed": "cUSDC", "collateral": "cETH",
                              "repay_amount": "250000000", "seize_tokens": "6543210000"}
    assert (t["mint"]["user"], t["mint"]["symbol"], t["mint"]["amount"]) == (USER, "cETH", str(3 * 10**18))
    assert (t["accrue"]["borrow_index"], t["accrue"]["total_borrows"]) == ("1050000000000000000", "777000000000")
    assert (t["repay"]["user"], t["repay"]["borrower"], t["repay"]["amount"]) == (PAYER, USER, "50000000")
    assert (t["redeem"]["tokens"], t["redeem"]["amount_out"]) == ("4990000000", str(10**18)) and "amount" not in t["redeem"]
    assert t["borrow_paused"]["symbol"] == "cUSDC" and t["borrow_paused"]["state"] is True
    assert (t["param"]["parameter"], t["param"]["symbol"], t["param"]["new"]) == ("borrow_cap", "cUSDC", str(10**15))
    assert sum(res.skipped.values()) == 2 and res.unresolved == []


def test_malformed_and_unresolvable_logs_are_reported_not_guessed():
    AGG = "0x00000000000000000000000000000000000000f1"
    STRAT = "0x00000000000000000000000000000000000000f2"
    base = {"block_number": 1, "block_timestamp": 1_600_000_000, "transaction_hash": "0x" + "2" * 64}
    logs = [
        {**base, "log_index": 0, "address": POOL, "topics": [A["Deposit"].topic, "0x" + aw(WETH)], "data": "0x" + aw(USER) + w(1)},          # topics missing
        {**base, "log_index": 1, "address": POOL, "topics": [A["Withdraw"].topic, "0x" + aw(WETH), "0x" + aw(USER), "0x" + aw(USER)], "data": "0x" + w(1)[:40]},  # short data
        {**base, "log_index": 2, "address": AGG, "topics": [A["AnswerUpdated"].topic, "0x" + "f" * 64, "0x" + w(7)], "data": "0x" + w(1_600_000_000)},  # answer -1
        {**base, "log_index": 3, "address": CONFIGURATOR, "topics": [A["ReserveInterestRateStrategyChanged"].topic, "0x" + aw(WETH)], "data": "0x" + aw(STRAT)},
        {**base, "log_index": 4, "address": AGG, "topics": [A["AnswerUpdated"].topic, "0x" + w(5 * 10**14), "0x" + w(8)], "data": "0x" + w(1_600_000_100)},
        {"block_number": 2, "log_index": 0, "transaction_hash": "0x" + "3" * 64, "address": POOL,
         "topics": [A["Repay"].topic, "0x" + aw(USDC), "0x" + aw(USER), "0x" + aw(USER)], "data": "0x" + w(5)},                              # no timestamp
    ]
    book = AddressBook(lending_pools=[POOL], configurators=[CONFIGURATOR], aggregators={AGG: USDC}, asset_keys={USDC: "USDC", WETH: "WETH"})
    res = LogDecoder(book).decode(logs)
    assert [(e["type"], e["asset"], e["price"]) for e in res.events] == [("price", "USDC", str(5 * 10**14))]
    assert len(res.unresolved) == 5
    reasons = " | ".join(u["reason"] for u in res.unresolved)
    for needle in ("expected 4 topics", "data has", "not positive", "rate strategy", "no timestamp"):
        assert needle in reasons
    # with the strategy constants supplied, the swap decodes into a replayable param event
    consts = dict(optimal_utilization=8 * 10**26, base_variable_rate=0, variable_slope1=4 * 10**25, variable_slope2=75 * 10**25,
                  stable_slope1=2 * 10**25, stable_slope2=75 * 10**25, market_borrow_rate=3 * 10**25)
    book2 = AddressBook(configurators=[CONFIGURATOR], strategies={STRAT: consts}, asset_keys={WETH: "WETH"})
    e = LogDecoder(book2).decode([logs[3]]).events[0]
    assert e["parameter"] == "strategy" and int(e["new"]["variable_slope2"]) == 75 * 10**25


def test_encode_decode_inverse_and_layout_normalisation():
    spec = A["LiquidationCall"]
    vals = {"collateralAsset": WETH, "debtAsset": USDC, "user": USER, "debtToCover": 123, "liquidatedCollateralAmount": 2**200 + 7,
            "liquidator": LIQ, "receiveAToken": True}
    topics, data = encode_event(spec, vals)
    assert decode_event(spec, topics, bytes.fromhex(data[2:])) == vals
    spec = C["ActionPaused"]
    vals = {"cToken": USER, "action": "Mint", "pauseState": False}
    topics, data = encode_event(spec, vals)
    assert decode_event(spec, topics, bytes.fromhex(data[2:])) == vals
    a = normalise_log({"block_number": 5, "block_timestamp": "2021-01-01 00:00:00 UTC", "log_index": 3, "transaction_hash": "0xAA",
                       "address": "0xABCD", "topics": ["0xFF"], "data": "0x"})
    b = normalise_log({"blockNumber": "0x5", "timeStamp": hex(1609459200), "logIndex": "0x3", "transactionHash": "0xaa",
                       "address": "0xabcd", "topics": ["0xff", None, None, None], "data": "0x"})
    assert a == b and a.timestamp == 1609459200


# ---- round trip: engine history -> raw logs -> decoder -> replayer ---------------------------
def _addr(name: str) -> str:
    return "0x" + keccak256(name.encode())[-20:].hex()


def _aave_history_as_logs(events):
    """Encode an engine-generated Aave history as the raw logs the chain would
    have emitted, with the facts that are not in logs put in the address book."""
    asset_addr = {"WETH": WETH, "USDC": USDC}
    agg = {a: _addr("agg" + a) for a in asset_addr}
    strat = {a: _addr("strategy" + a) for a in asset_addr}
    book = dict(lending_pools=[POOL], configurators=[CONFIGURATOR], asset_keys={v: k for k, v in asset_addr.items()},
                aggregators={agg[a]: asset_addr[a] for a in asset_addr}, reserves={}, strategies={})
    logs, names = [], {}

    def user(n):
        names[_addr(n)] = n
        return _addr(n)

    def emit(ev, spec, vals, address=POOL):
        topics, data = encode_event(spec, vals)
        logs.append({"block_number": ev["block"], "block_timestamp": ev["timestamp"], "log_index": len(logs), "transaction_hash": "0x" + f"{len(logs):064x}",
                     "address": address, "topics": topics, "data": data})
    for ev in events:
        t = ev["type"]
        if t == "reserve_init":
            a = asset_addr[ev["asset"]]
            book["reserves"][a] = {"decimals": ev["decimals"], "reserve_factor": ev.get("reserve_factor", 0),
                                   "stable_borrowing_enabled": ev.get("stable_borrowing_enabled", False)}
            book["strategies"][strat[ev["asset"]]] = ev["strategy"]
            emit(ev, A["ReserveInitialized"], {"asset": a, "aToken": _addr("a" + ev["asset"]), "stableDebtToken": _addr("s" + ev["asset"]),
                                               "variableDebtToken": _addr("v" + ev["asset"]), "interestRateStrategyAddress": strat[ev["asset"]]}, CONFIGURATOR)
            emit(ev, A["CollateralConfigurationChanged"], {"asset": a, "ltv": ev["ltv"], "liquidationThreshold": ev["lt"], "liquidationBonus": ev["bonus"]}, CONFIGURATOR)
        elif t == "price":
            emit(ev, A["AnswerUpdated"], {"current": ev["price"], "roundId": len(logs), "updatedAt": ev["timestamp"]}, agg[ev["asset"]])
        elif t == "deposit":
            emit(ev, A["Deposit"], {"reserve": asset_addr[ev["asset"]], "user": user(ev["user"]), "onBehalfOf": user(ev["user"]), "amount": ev["amount"], "referral": 0})
        elif t == "withdraw":
            emit(ev, A["Withdraw"], {"reserve": asset_addr[ev["asset"]], "user": user(ev["user"]), "to": user(ev["user"]), "amount": ev["amount"]})
        elif t == "borrow":
            emit(ev, A["Borrow"], {"reserve": asset_addr[ev["asset"]], "user": user(ev["user"]), "onBehalfOf": user(ev["user"]), "amount": ev["amount"],
                                   "borrowRateMode": ev["rate_mode"], "borrowRate": 0, "referral": 0})
        elif t == "repay":
            emit(ev, A["Repay"], {"reserve": asset_addr[ev["asset"]], "user": user(ev["user"]), "repayer": user(ev["user"]), "amount": ev["amount"]})
        elif t == "flashloan":
            emit(ev, A["FlashLoan"], {"target": user("fl"), "initiator": user("fl"), "asset": asset_addr[ev["asset"]], "amount": 10**12, "premium": ev["premium"], "referralCode": 0})
        elif t == "liquidation_call":
            emit(ev, A["LiquidationCall"], {"collateralAsset": asset_addr[ev["collateral_asset"]], "debtAsset": asset_addr[ev["debt_asset"]], "user": user(ev["user"]),
                                            "debtToCover": ev["debt_to_cover"], "liquidatedCollateralAmount": ev["liquidated_collateral_amount"],
                                            "liquidator": user(ev["liquidator"]), "receiveAToken": ev["receive_atoken"]})
        else:
            raise AssertionError(t)
    return logs, AddressBook(**book), names


def test_round_trip_aave_history_through_raw_logs():
    from wmcredit.data.synthetic_history import aave_history
    events, _ = aave_history(seed=3, n_users=12, steps=40)
    # the three param events of one configuration change are one log on chain
    grouped, i = [], 0
    while i < len(events):
        e = events[i]
        if e["type"] == "param":
            trio = {x["parameter"]: x["new"] for x in events[i: i + 3]}
            assert set(trio) == {"ltv", "liquidation_threshold", "liquidation_bonus"}
            grouped.append({"type": "_cfg", "asset": e["asset"], "block": e["block"], "timestamp": e["timestamp"], **trio})
            i += 3
        else:
            grouped.append(e); i += 1
    cfg_events = [g for g in grouped if g["type"] == "_cfg"]
    logs, book, names = _aave_history_as_logs([g for g in grouped if g["type"] != "_cfg"])
    # splice the configuration logs in at their position in the history
    out, k = [], 0
    for g in grouped:
        if g["type"] == "_cfg":
            topics, data = encode_event(A["CollateralConfigurationChanged"], {"asset": WETH, "ltv": g["ltv"], "liquidationThreshold": g["liquidation_threshold"],
                                                                              "liquidationBonus": g["liquidation_bonus"]})
            out.append({"block_number": g["block"], "block_timestamp": g["timestamp"], "transaction_hash": "0xcc", "address": CONFIGURATOR, "topics": topics, "data": data})
        elif g["type"] == "reserve_init":
            out += logs[k: k + 2]; k += 2
        else:
            out.append(logs[k]); k += 1
    for j, l in enumerate(out):
        l["log_index"] = j
    res = LogDecoder(book).decode(out)
    assert res.unresolved == [] and not res.skipped and len(cfg_events) == 1
    decoded = json.loads(json.dumps(res.events))                       # through JSON, as the replay file would be
    rep = Replayer().run(decoded).summary()
    ref = Replayer().run(events).summary()
    assert rep["liquidations"] == ref["liquidations"] > 5
    assert rep["all_ok"] == rep["liquidations"] and rep["match_rate"] == 1.0 and rep["errors"] == 0
    # same liquidations in the same order, to the wei
    a = [(e["user"], int(e["debt_to_cover"]), int(e["liquidated_collateral_amount"])) for e in decoded if e["type"] == "liquidation_call"]
    b = [(_addr(e["user"]), int(e["debt_to_cover"]), int(e["liquidated_collateral_amount"])) for e in events if e["type"] == "liquidation_call"]
    assert a == b


def test_round_trip_compound_history_through_raw_logs():
    from wmcredit.data.synthetic_history import compound_history
    events, _ = compound_history(seed=2, n_users=12, steps=40)
    ct = {"cETH": "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5", "cUSDC": "0x39aa39c021dfbae8fac545936693ac917d5e7563"}
    book = AddressBook(comptrollers=[COMPTROLLER], ctokens={v: k for k, v in ct.items()}, markets={})
    stream = []          # raw logs, with the events logs cannot carry (oracle prices) kept as they are

    def emit(ev, spec, vals, address):
        topics, data = encode_event(spec, vals)
        stream.append(("log", {"block_number": ev["block"], "block_timestamp": ev["timestamp"], "log_index": len(stream),
                               "transaction_hash": "0x" + f"{len(stream):064x}", "address": address, "topics": topics, "data": data}))
    for ev in events:
        t, s = ev["type"], ev.get("symbol")
        if t == "market_init":
            book.markets[s] = {k: v for k, v in ev.items() if k not in ("type", "symbol", "protocol", "block", "timestamp")}
            emit(ev, C["MarketListed"], {"cToken": ct[s]}, COMPTROLLER)
        elif t == "price":
            stream.append(("event", {**ev, "log_index": len(stream)}))
        elif t == "mint":
            emit(ev, C["Mint"], {"minter": _addr(ev["user"]), "mintAmount": ev["amount"], "mintTokens": 0}, ct[s])
        elif t == "redeem":
            emit(ev, C["Redeem"], {"redeemer": _addr(ev["user"]), "redeemAmount": 0, "redeemTokens": ev["tokens"]}, ct[s])
        elif t == "borrow":
            emit(ev, C["Borrow"], {"borrower": _addr(ev["user"]), "borrowAmount": ev["amount"], "accountBorrows": 0, "totalBorrows": 0}, ct[s])
        elif t == "repay":
            emit(ev, C["RepayBorrow"], {"payer": _addr(ev["user"]), "borrower": _addr(ev["user"]), "repayAmount": ev["amount"], "accountBorrows": 0, "totalBorrows": 0}, ct[s])
        elif t == "enter_market":
            emit(ev, C["MarketEntered"], {"cToken": ct[s], "account": _addr(ev["user"])}, COMPTROLLER)
        elif t == "accrue":
            emit(ev, C["AccrueInterest"], {"cashPrior": 0, "interestAccumulated": 0, "borrowIndex": ev["borrow_index"], "totalBorrows": ev["total_borrows"]}, ct[s])
        elif t == "param":
            assert ev["parameter"] == "collateral_factor"
            emit(ev, C["NewCollateralFactor"], {"cToken": ct[s], "oldCollateralFactorMantissa": 0, "newCollateralFactorMantissa": ev["new"]}, COMPTROLLER)
        elif t == "liquidate":
            emit(ev, C["LiquidateBorrow"], {"liquidator": _addr(ev["liquidator"]), "borrower": _addr(ev["borrower"]), "repayAmount": ev["repay_amount"],
                                            "cTokenCollateral": ct[ev["collateral"]], "seizeTokens": ev["seize_tokens"]}, ct[ev["borrowed"]])
        else:
            raise AssertionError(t)
    res = LogDecoder(book).decode([l for kind, l in stream if kind == "log"])
    assert res.unresolved == [] and not res.skipped
    merged = sorted(res.events + [e for kind, e in stream if kind == "event"], key=lambda e: (e["block"], e["log_index"]))
    rep = Replayer().run(json.loads(json.dumps(merged))).summary()
    ref = Replayer().run(events).summary()
    assert rep["liquidations"] == ref["liquidations"] > 3
    assert rep["match_rate"] == 1.0 and rep["errors"] == 0
    assert rep["accrual_checks"] == ref["accrual_checks"] > 0 and rep["accrual_mismatches"] == 0
