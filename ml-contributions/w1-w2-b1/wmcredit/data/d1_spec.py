"""What D1 pulls from the chain for Aave v2 (main market) and Compound v2:
the contracts, the event signatures and the cash-flow parties, as a
`aws_logs.LogFilter`.

Every address comes from a file already in the repository:
  rq1-governance-events/ext/AaveV2Ethereum.sol    Aave address book (MIT): core contracts, and per
                                                  reserve the underlying, decimals, aToken and
                                                  variable debt token
  rq1-governance-events/raw/aave_v2_main_cfg.json real LendingPoolConfigurator logs: every
                                                  ReserveInitialized names the reserve's aToken,
                                                  stable and variable debt tokens and first strategy
  rq1-governance-events/ext/mainnet.json          Compound's networks/mainnet.json: Unitroller,
                                                  cTokens, rate models and price feeds
Two sets must agree where they overlap (aTokens and variable debt tokens), and
`build()` raises if they do not.

Contracts whose addresses are not in those files (Chainlink aggregators
behind each price feed, Compound's oracles over the years, redeployed rate
models, Maker's price feeders) are caught by event signature instead:
`TOPIC0_SIGNATURES` and `NOTE_CALLS` list the events kept from any emitter.
Two addresses are written here: the SushiBar and Maker's ETH/USD medianizer.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .abi import AAVE_V2_EVENTS, decode_event, keccak256, topic0
from .aws_logs import LogFilter

HERE = os.path.dirname(os.path.abspath(__file__))
RQ1_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "..", "rq1-governance-events"))

AAVE_GENESIS_DATE = "2020-11-30"        # the day the v2 LendingPool proxy was deployed (block 11,362,579)
COMPOUND_GENESIS_DATE = "2019-05-07"    # Unitroller at block 7,710,671

# Events kept from any address. Each is here because the emitting contract is
# not known ahead of the pass, or changes over time.
TOPIC0_SIGNATURES = [
    # Chainlink: answers of every aggregator, and the read-access grants that tie an aggregator to the proxy reading it
    "AnswerUpdated(int256,uint256,uint256)",
    "AddedAccess(address)",
    "RemovedAccess(address)",
    # Aave oracle wiring (AaveOracle and its fallback)
    "AssetSourceUpdated(address,address)",
    "FallbackOracleUpdated(address)",
    "WethSet(address)",
    "AssetPriceUpdated(address,uint256,uint256)",
    "EthPriceUpdated(uint256,uint256)",
    # Compound oracles over the years: v1 price oracle, Open Price Feed views with string and with hashed symbols
    "NewPriceOracle(address,address)",
    "PricePosted(address,uint256,uint256,uint256)",
    "CappedPricePosted(address,uint256,uint256,uint256)",
    "PriceUpdated(string,uint256)",
    "PriceUpdated(bytes32,uint256)",
    "AnchorPriceUpdated(string,uint256,uint256,uint256)",
    "AnchorPriceUpdated(bytes32,uint256,uint256,uint256)",
    "PriceGuarded(string,uint256,uint256)",
    "PriceGuarded(bytes32,uint256,uint256)",
    # Compound rate models announce their per-block constants when built or updated
    "NewInterestParams(uint256,uint256,uint256,uint256)",
    "NewInterestParams(uint256,uint256)",
    # Lido reports, which set the stETH share rate that the rebasing aSTETH balance follows
    "PostTotalShares(uint256,uint256,uint256,uint256)",
    "TokenRebased(uint256,uint256,uint256,uint256,uint256,uint256,uint256)",
    # Ampleforth rebases, which the aAMPL balance follows
    "LogRebase(uint256,uint256)",
]

SUSHI_BAR = "0x8798249c2e607446efb7ad49ec89dd1865ff4272"     # xSUSHI; its SUSHI balance over its supply prices xSUSHI

# Maker's ETH/USD medianizer of the single-collateral DAI system. Compound's first price oracle read the SAI price
# from it until 2020-04. The medianizer and its price feeders log only DSNote's anonymous `LogNote`, whose first
# topic is the 4-byte selector of the call, so the feeders are caught by the selectors of the three calls that
# change a feeder's value. The address is not in the repository's files; the replay confirms it, since the
# prices rebuilt from these logs reproduce every liquidation that depends on them.
MAKER_MEDIANIZER = "0x729d19f657bd0614b4985cf1d82531c67569197b"
NOTE_CALLS = ["post(uint128,uint32,address)", "poke(uint128,uint32)", "void()"]


def note_topic(signature: str) -> str:
    """First topic of DSNote's anonymous LogNote for a call: the selector, left-aligned in 32 bytes."""
    return "0x" + keccak256(signature.encode()).hex()[:8] + "0" * 56


@dataclass
class AaveReserve:
    symbol: str
    underlying: str
    decimals: int
    a_token: str
    v_token: str
    s_token: Optional[str] = None
    strategy_at_init: Optional[str] = None
    init_block: Optional[int] = None
    oracle_now: Optional[str] = None


@dataclass
class D1Spec:
    aave_core: Dict[str, str] = field(default_factory=dict)
    aave_reserves: List[AaveReserve] = field(default_factory=list)
    compound_core: Dict[str, str] = field(default_factory=dict)
    ctokens: Dict[str, dict] = field(default_factory=dict)          # symbol -> {address, underlying, decimals, initial_exchange_rate}
    rate_models: Dict[str, dict] = field(default_factory=dict)      # address -> the address book's description
    topic0: Dict[str, str] = field(default_factory=dict)            # topic hash -> signature

    def log_filter(self) -> LogFilter:
        addrs = set(self.aave_core.values()) | set(self.compound_core.values()) | {SUSHI_BAR}
        parties = {SUSHI_BAR}
        for r in self.aave_reserves:
            addrs |= {r.a_token, r.v_token} | ({r.s_token} if r.s_token else set())
            parties.add(r.a_token)
        for c in self.ctokens.values():
            addrs.add(c["address"])
            parties.add(c["address"])
        addrs |= set(self.rate_models)
        return LogFilter(frozenset(a.lower() for a in addrs), frozenset(self.topic0), frozenset(a.lower() for a in parties))

    def summary(self) -> dict:
        f = self.log_filter()
        return {"aave_reserves": len(self.aave_reserves), "aave_reserves_with_stable_token": sum(1 for r in self.aave_reserves if r.s_token),
                "ctokens": len(self.ctokens), "rate_models": len(self.rate_models), **f.describe()}


def _aave_address_book(path: str):
    src = open(path, encoding="utf-8").read()
    core_part, asset_part = src.split("library AaveV2EthereumAssets", 1)
    core = {}
    for name in ("POOL", "POOL_CONFIGURATOR", "ORACLE", "POOL_ADDRESSES_PROVIDER", "LENDING_RATE_ORACLE", "COLLECTOR"):
        m = re.search(r"constant\s+%s\s*=\s*(?:[A-Za-z0-9_]+\()?\s*(0x[0-9a-fA-F]{40})" % name, core_part)
        if not m:
            raise ValueError(f"{name} not found in the Aave address book")
        core[name] = m.group(1).lower()
    assets: Dict[str, dict] = {}
    for m in re.finditer(r"constant\s+([A-Za-z0-9_]+?)_(UNDERLYING|A_TOKEN|V_TOKEN|S_TOKEN|ORACLE|INTEREST_RATE_STRATEGY)\s*=\s*(0x[0-9a-fA-F]{40})", asset_part):
        assets.setdefault(m.group(1), {})[m.group(2)] = m.group(3).lower()
    for m in re.finditer(r"constant\s+([A-Za-z0-9_]+?)_DECIMALS\s*=\s*(\d+)", asset_part):
        assets.setdefault(m.group(1), {})["DECIMALS"] = int(m.group(2))
    return core, assets


def build(rq1_dir: str = RQ1_DIR) -> D1Spec:
    spec = D1Spec(topic0={**{topic0(s): s for s in TOPIC0_SIGNATURES}, **{note_topic(s): "LogNote of " + s for s in NOTE_CALLS}})
    # ---- Aave v2 main market
    core, assets = _aave_address_book(os.path.join(rq1_dir, "ext", "AaveV2Ethereum.sol"))
    spec.aave_core = core
    init = next(e for e in AAVE_V2_EVENTS if e.name == "ReserveInitialized")
    inits = {}
    with open(os.path.join(rq1_dir, "raw", "aave_v2_main_cfg.json")) as fh:
        for g in json.load(fh):
            topics = [t for t in g["topics"] if t]
            if topics and topics[0].lower() == init.topic:
                f = decode_event(init, topics, bytes.fromhex(g["data"][2:]))
                inits[f["asset"]] = (f, int(g["blockNumber"], 16))
    for sym, a in assets.items():
        if a["UNDERLYING"] not in inits:
            raise ValueError(f"{sym}: the address book lists it, the saved configurator logs have no ReserveInitialized for it")
        f, blk = inits[a["UNDERLYING"]]
        if f["aToken"] != a["A_TOKEN"] or f["variableDebtToken"] != a["V_TOKEN"]:
            raise ValueError(f"{sym}: the address book and the ReserveInitialized log disagree on its tokens")
        if "S_TOKEN" in a and a["S_TOKEN"] != f["stableDebtToken"]:
            raise ValueError(f"{sym}: the address book and the ReserveInitialized log disagree on its stable debt token")
        spec.aave_reserves.append(AaveReserve(sym, a["UNDERLYING"], a["DECIMALS"], a["A_TOKEN"], a["V_TOKEN"], f["stableDebtToken"],
                                              f["interestRateStrategyAddress"], blk, a.get("ORACLE")))
    extra = set(inits) - {a["UNDERLYING"] for a in assets.values()}
    if extra:
        raise ValueError(f"reserves initialised on chain but absent from the address book: {sorted(extra)}")
    spec.aave_reserves.sort(key=lambda r: (r.init_block, r.symbol))
    # ---- Compound v2
    with open(os.path.join(rq1_dir, "ext", "mainnet.json")) as fh:
        m = json.load(fh)
    C = {k: v.lower() for k, v in m["Contracts"].items()}
    spec.compound_core = {"Unitroller": C["Unitroller"], "PriceOracleV1": C["PriceOracle"], "PriceOracleProxy": C["PriceOracleProxy"],
                          "PriceData": C["PriceData"], "PriceFeed": C["PriceFeed"], "Proposal72PriceFeed": C["Proposal72PriceFeed"],
                          "MakerMedianizer": MAKER_MEDIANIZER}
    for sym, c in m["cTokens"].items():
        und = (c.get("underlying") or "").lower()
        dec = 18 if sym == "cETH" else next(int(t["decimals"]) for t in m["Tokens"].values() if t.get("address", "").lower() == und) \
            if any(t.get("address", "").lower() == und for t in m["Tokens"].values()) else None
        spec.ctokens[sym] = {"address": c["address"].lower(), "underlying": und or None, "decimals": dec,
                             "initial_exchange_rate": int(c["initial_exchange_rate_mantissa"]), "block": m["Blocks"].get(sym)}
    for name, r in m["InterestRateModel"].items():
        spec.rate_models[r["address"].lower()] = {k: v for k, v in r.items() if k != "address"} | {"name": name, "block": m["Blocks"].get(name)}
    return spec
