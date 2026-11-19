"""ABI decoders: raw Aave v2 and Compound v2 logs -> the replay event stream
of docs/data_schema.md (the input of protocol/replay.py).

No network access and no dependency beyond the standard library. Topic
hashes are computed from the event signatures with the Keccak-256 below,
which is checked against published test vectors and against real logs saved
in ml-contributions/rq1-governance-events/raw (tests/test_abi.py).

Input: one dict per log, in either of the two layouts D1 produces.
  BigQuery crypto_ethereum.logs (d1-data-pipeline/scripts/bq_logs.py):
      block_number, block_timestamp (ISO string or unix seconds), log_index,
      transaction_hash, address, topics [hex], data hex
  Blockscout / Etherscan getLogs (rq1-governance-events/raw):
      blockNumber, timeStamp, logIndex (hex strings), transactionHash,
      address, topics [hex or null], data hex

Output of LogDecoder.decode(logs): a DecodeResult with
  events       replay events, ordered by (block, log index); each carries
               `tx` and `log_index` for tracing, which the replayer ignores
  unresolved   logs whose event needs facts that logs do not contain (reserve
               decimals, rate-strategy constants, a market's symbol), with the
               reason. They are never turned into a guessed event
  skipped      counts of logs with a topic this module does not decode

What logs alone cannot give, and what to supply instead:
  - Aave reserve decimals and rate-strategy constants: `AddressBook.reserves`
    and `AddressBook.strategies` (read once from the contracts).
  - Compound market metadata and rate-model constants: `AddressBook.markets`
    and `AddressBook.rate_models`.
  - Oracle prices: Chainlink `AnswerUpdated` logs are decoded for feeds listed
    in `AddressBook.aggregators`; Compound prices need an archive node.
  - The rate mode of an Aave `Repay` (the event does not carry it): the
    decoder reads it from the debt-token `Burn` log of the same transaction
    when `AddressBook.debt_tokens` is given, and otherwise leaves it out, in
    which case the replayer assumes variable.
  - `debt_to_cover_input` of a liquidation comes from calldata, not logs.
"""
from __future__ import annotations

import datetime as _dt
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---- Keccak-256 (the pre-NIST padding Ethereum uses; hashlib.sha3_256 differs) ----
_RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B,
       0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088,
       0x0000000080008009, 0x000000008000000A, 0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
       0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
       0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]
_M64 = (1 << 64) - 1


def _rol(x: int, n: int) -> int:
    n %= 64
    return ((x << n) | (x >> (64 - n))) & _M64 if n else x


def _keccak_f(A: List[List[int]]) -> None:
    for rc in _RC:
        C = [A[x][0] ^ A[x][1] ^ A[x][2] ^ A[x][3] ^ A[x][4] for x in range(5)]
        D = [C[(x - 1) % 5] ^ _rol(C[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                A[x][y] ^= D[x]
        B = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                B[y][(2 * x + 3 * y) % 5] = _rol(A[x][y], _ROT[x][y])
        for x in range(5):
            for y in range(5):
                A[x][y] = B[x][y] ^ ((~B[(x + 1) % 5][y]) & B[(x + 2) % 5][y])
        A[0][0] ^= rc


def keccak256(data: bytes) -> bytes:
    rate = 136
    msg = bytearray(data)
    msg.append(0x01)
    while len(msg) % rate:
        msg.append(0x00)
    msg[-1] |= 0x80
    A = [[0] * 5 for _ in range(5)]
    for off in range(0, len(msg), rate):
        for i in range(rate // 8):
            A[i % 5][i // 5] ^= int.from_bytes(msg[off + 8 * i: off + 8 * i + 8], "little")
        _keccak_f(A)
    out = b"".join(A[i % 5][i // 5].to_bytes(8, "little") for i in range(4))
    return out


def topic0(signature: str) -> str:
    return "0x" + keccak256(signature.encode()).hex()


# ---- event specifications -------------------------------------------------------------
@dataclass(frozen=True)
class EventSpec:
    name: str
    inputs: Tuple[Tuple[str, str, bool], ...]        # (field name, ABI type, indexed)

    @property
    def signature(self) -> str:
        return f"{self.name}({','.join(t for _, t, _ in self.inputs)})"

    @property
    def topic(self) -> str:
        return topic0(self.signature)


def _ev(name: str, *inputs: str) -> EventSpec:
    """'address indexed reserve' / 'uint256 amount' style declarations."""
    parsed = []
    for s in inputs:
        parts = s.split()
        parsed.append((parts[-1], parts[0], "indexed" in parts))
    return EventSpec(name, tuple(parsed))


AAVE_V2_EVENTS = [
    # ILendingPool
    _ev("Deposit", "address indexed reserve", "address user", "address indexed onBehalfOf", "uint256 amount", "uint16 indexed referral"),
    _ev("Withdraw", "address indexed reserve", "address indexed user", "address indexed to", "uint256 amount"),
    _ev("Borrow", "address indexed reserve", "address user", "address indexed onBehalfOf", "uint256 amount", "uint256 borrowRateMode",
        "uint256 borrowRate", "uint16 indexed referral"),
    _ev("Repay", "address indexed reserve", "address indexed user", "address indexed repayer", "uint256 amount"),
    _ev("Swap", "address indexed reserve", "address indexed user", "uint256 rateMode"),
    _ev("RebalanceStableBorrowRate", "address indexed reserve", "address indexed user"),
    _ev("ReserveUsedAsCollateralEnabled", "address indexed reserve", "address indexed user"),
    _ev("ReserveUsedAsCollateralDisabled", "address indexed reserve", "address indexed user"),
    _ev("FlashLoan", "address indexed target", "address indexed initiator", "address indexed asset", "uint256 amount", "uint256 premium",
        "uint16 referralCode"),
    _ev("LiquidationCall", "address indexed collateralAsset", "address indexed debtAsset", "address indexed user", "uint256 debtToCover",
        "uint256 liquidatedCollateralAmount", "address liquidator", "bool receiveAToken"),
    _ev("ReserveDataUpdated", "address indexed reserve", "uint256 liquidityRate", "uint256 stableBorrowRate", "uint256 variableBorrowRate",
        "uint256 liquidityIndex", "uint256 variableBorrowIndex"),
    # ILendingPoolConfigurator
    _ev("ReserveInitialized", "address indexed asset", "address indexed aToken", "address stableDebtToken", "address variableDebtToken",
        "address interestRateStrategyAddress"),
    _ev("CollateralConfigurationChanged", "address indexed asset", "uint256 ltv", "uint256 liquidationThreshold", "uint256 liquidationBonus"),
    _ev("ReserveFactorChanged", "address indexed asset", "uint256 factor"),
    _ev("ReserveInterestRateStrategyChanged", "address indexed asset", "address strategy"),
    _ev("BorrowingEnabledOnReserve", "address indexed asset", "bool stableRateEnabled"),
    _ev("BorrowingDisabledOnReserve", "address indexed asset"),
    _ev("StableRateEnabledOnReserve", "address indexed asset"),
    _ev("StableRateDisabledOnReserve", "address indexed asset"),
    _ev("ReserveFrozen", "address indexed asset"),
    _ev("ReserveUnfrozen", "address indexed asset"),
    # debt tokens (used only to recover the rate mode of a repay)
    _ev("Burn", "address indexed user", "uint256 amount", "uint256 index"),                                  # variable debt token
    _ev("Burn", "address indexed user", "uint256 amount", "uint256 currentBalance", "uint256 balanceIncrease", "uint256 avgStableRate",
        "uint256 newTotalSupply"),                                                                           # stable debt token
    # Chainlink aggregator
    _ev("AnswerUpdated", "int256 indexed current", "uint256 indexed roundId", "uint256 updatedAt"),
]

COMPOUND_V2_EVENTS = [
    # CToken (none of these has indexed fields)
    _ev("Mint", "address minter", "uint256 mintAmount", "uint256 mintTokens"),
    _ev("Redeem", "address redeemer", "uint256 redeemAmount", "uint256 redeemTokens"),
    _ev("Borrow", "address borrower", "uint256 borrowAmount", "uint256 accountBorrows", "uint256 totalBorrows"),
    _ev("RepayBorrow", "address payer", "address borrower", "uint256 repayAmount", "uint256 accountBorrows", "uint256 totalBorrows"),
    _ev("LiquidateBorrow", "address liquidator", "address borrower", "uint256 repayAmount", "address cTokenCollateral", "uint256 seizeTokens"),
    _ev("AccrueInterest", "uint256 cashPrior", "uint256 interestAccumulated", "uint256 borrowIndex", "uint256 totalBorrows"),
    _ev("AccrueInterest", "uint256 interestAccumulated", "uint256 borrowIndex", "uint256 totalBorrows"),     # cTokens deployed before 2019-10
    _ev("ReservesAdded", "address benefactor", "uint256 addAmount", "uint256 newTotalReserves"),
    _ev("ReservesReduced", "address admin", "uint256 reduceAmount", "uint256 newTotalReserves"),
    _ev("NewReserveFactor", "uint256 oldReserveFactorMantissa", "uint256 newReserveFactorMantissa"),
    _ev("NewMarketInterestRateModel", "address oldInterestRateModel", "address newInterestRateModel"),
    # Comptroller
    _ev("MarketListed", "address cToken"),
    _ev("MarketEntered", "address cToken", "address account"),
    _ev("MarketExited", "address cToken", "address account"),
    _ev("NewCollateralFactor", "address cToken", "uint256 oldCollateralFactorMantissa", "uint256 newCollateralFactorMantissa"),
    _ev("NewCloseFactor", "uint256 oldCloseFactorMantissa", "uint256 newCloseFactorMantissa"),
    _ev("NewLiquidationIncentive", "uint256 oldLiquidationIncentiveMantissa", "uint256 newLiquidationIncentiveMantissa"),
    _ev("NewBorrowCap", "address indexed cToken", "uint256 newBorrowCap"),
    _ev("ActionPaused", "address cToken", "string action", "bool pauseState"),
]

_AAVE_BY_TOPIC: Dict[str, EventSpec] = {e.topic: e for e in AAVE_V2_EVENTS}
_COMP_BY_TOPIC: Dict[str, EventSpec] = {e.topic: e for e in COMPOUND_V2_EVENTS}


# ---- ABI word coding ---------------------------------------------------------------------
def _hex_bytes(h: Optional[str]) -> bytes:
    if not h or h == "0x":
        return b""
    return bytes.fromhex(h[2:] if h.startswith("0x") else h)


def _word_value(word: bytes, typ: str):
    if typ == "address":
        return "0x" + word[-20:].hex()
    if typ == "bool":
        return int.from_bytes(word, "big") != 0
    if typ.startswith("uint"):
        return int.from_bytes(word, "big")
    if typ.startswith("int"):
        return int.from_bytes(word, "big", signed=True)
    if typ.startswith("bytes") and typ != "bytes":
        return "0x" + word[: int(typ[5:])].hex()
    raise ValueError(f"unsupported ABI type {typ}")


def _dynamic(typ: str) -> bool:
    return typ in ("string", "bytes")


def decode_event(spec: EventSpec, topics: Sequence[str], data: bytes) -> dict:
    """Field values of one log under `spec`. Raises ValueError when the topic
    count or the data length does not fit the specification."""
    idx = [(n, t) for n, t, i in spec.inputs if i]
    non = [(n, t) for n, t, i in spec.inputs if not i]
    if len(topics) != 1 + len(idx):
        raise ValueError(f"{spec.name}: expected {1 + len(idx)} topics, got {len(topics)}")
    if len(data) < 32 * len(non) or len(data) % 32:
        raise ValueError(f"{spec.name}: data has {len(data)} bytes, needs at least {32 * len(non)} in whole words")
    out = {}
    for (n, t), tp in zip(idx, topics[1:]):
        if _dynamic(t):
            raise ValueError(f"{spec.name}: indexed dynamic field {n} is stored as a hash")
        out[n] = _word_value(_hex_bytes(tp).rjust(32, b"\0"), t)
    for k, (n, t) in enumerate(non):
        word = data[32 * k: 32 * k + 32]
        if _dynamic(t):
            off = int.from_bytes(word, "big")
            if off + 32 > len(data):
                raise ValueError(f"{spec.name}: offset of {n} is outside the data")
            ln = int.from_bytes(data[off: off + 32], "big")
            raw = data[off + 32: off + 32 + ln]
            if len(raw) != ln:
                raise ValueError(f"{spec.name}: {n} is truncated")
            out[n] = raw.decode("utf-8") if t == "string" else "0x" + raw.hex()
        else:
            out[n] = _word_value(word, t)
    return out


def encode_event(spec: EventSpec, values: dict) -> Tuple[List[str], str]:
    """(topics, data hex) for a log of `spec` with the given field values. Used
    to build fixtures and to round-trip engine-generated histories."""
    def word(v, t) -> bytes:
        if t == "address":
            return bytes.fromhex(v[2:]).rjust(32, b"\0")
        if t == "bool":
            return int(bool(v)).to_bytes(32, "big")
        if t.startswith("uint"):
            return int(v).to_bytes(32, "big")
        if t.startswith("int"):
            return int(v).to_bytes(32, "big", signed=True)
        raise ValueError(t)
    topics = [spec.topic]
    head, tail = [], b""
    non = [(n, t) for n, t, i in spec.inputs if not i]
    for n, t, i in spec.inputs:
        if i:
            topics.append("0x" + word(values[n], t).hex())
    for n, t in non:
        if _dynamic(t):
            raw = values[n].encode() if t == "string" else _hex_bytes(values[n])
            head.append((32 * len(non) + len(tail)).to_bytes(32, "big"))
            tail += len(raw).to_bytes(32, "big") + raw + b"\0" * (-len(raw) % 32)
        else:
            head.append(word(values[n], t))
    return topics, "0x" + (b"".join(head) + tail).hex()


# ---- raw log normalisation -------------------------------------------------------------------
@dataclass(frozen=True)
class RawLog:
    block: int
    timestamp: Optional[int]
    log_index: int
    tx: str
    address: str
    topics: Tuple[str, ...]
    data: bytes


def _int(v) -> int:
    if isinstance(v, int):
        return v
    s = str(v)
    if s in ("0x", ""):
        return 0
    return int(s, 16) if s.startswith("0x") else int(s)


def _timestamp(v) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v)
    if s.startswith("0x") or s.isdigit():
        return _int(s)
    d = _dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace(" UTC", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=_dt.timezone.utc)
    return int(d.timestamp())


def normalise_log(raw: dict) -> RawLog:
    """BigQuery, Blockscout or JSON-RPC layout -> RawLog. The RPC layout is
    Blockscout's with `blockTimestamp` in place of `timeStamp` (see
    rpc_logs.py). Null topics (Blockscout pads to four) are dropped."""
    if "block_number" in raw:
        blk, ts, li, tx = raw["block_number"], raw.get("block_timestamp"), raw.get("log_index", 0), raw.get("transaction_hash", "")
    else:
        ts = raw.get("timeStamp", raw.get("blockTimestamp"))
        blk, li, tx = raw["blockNumber"], raw.get("logIndex", 0), raw.get("transactionHash", "")
    topics = tuple(t.lower() for t in (raw.get("topics") or []) if t)
    return RawLog(_int(blk), _timestamp(ts), _int(li), str(tx).lower(), str(raw["address"]).lower(), topics, _hex_bytes(raw.get("data")))


# ---- address book ---------------------------------------------------------------------------
def _lower_keys(d: Optional[dict]) -> dict:
    return {str(k).lower(): v for k, v in (d or {}).items()}


@dataclass
class AddressBook:
    """What the decoder needs to know besides the logs. All addresses are
    matched case-insensitively.

    Aave v2
      lending_pools     LendingPool proxy addresses
      configurators     LendingPoolConfigurator proxy addresses
      asset_keys        underlying address -> the key the replay uses for the
                        reserve (default: the lowercase address)
      reserves          underlying address -> {decimals, [reserve_factor],
                        [stable_borrowing_enabled]} for `reserve_init`
      strategies        rate-strategy address -> the seven ray constants
      aggregators       Chainlink aggregator address -> underlying address
      debt_tokens       debt-token address -> (underlying address, rate mode 1 or 2)
    Compound v2
      comptrollers      Comptroller (Unitroller) addresses
      ctokens           cToken address -> symbol
      markets           symbol -> {decimals, initial_exchange_rate, model{...},
                        [reserve_factor], [protocol_seize_share]} for `market_init`
      rate_models       rate-model address -> model dict of the schema
    """
    lending_pools: Sequence[str] = ()
    configurators: Sequence[str] = ()
    asset_keys: Dict[str, str] = field(default_factory=dict)
    reserves: Dict[str, dict] = field(default_factory=dict)
    strategies: Dict[str, dict] = field(default_factory=dict)
    aggregators: Dict[str, str] = field(default_factory=dict)
    debt_tokens: Dict[str, Tuple[str, int]] = field(default_factory=dict)
    comptrollers: Sequence[str] = ()
    ctokens: Dict[str, str] = field(default_factory=dict)
    markets: Dict[str, dict] = field(default_factory=dict)
    rate_models: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.lending_pools = {a.lower() for a in self.lending_pools}
        self.configurators = {a.lower() for a in self.configurators}
        self.comptrollers = {a.lower() for a in self.comptrollers}
        for f in ("asset_keys", "reserves", "strategies", "aggregators", "debt_tokens", "ctokens", "rate_models"):
            setattr(self, f, _lower_keys(getattr(self, f)))
        self.aggregators = {k: v.lower() for k, v in self.aggregators.items()}
        self.debt_tokens = {k: (v[0].lower(), int(v[1])) for k, v in self.debt_tokens.items()}

    def asset(self, address: str) -> str:
        return self.asset_keys.get(address.lower(), address.lower())


@dataclass
class DecodeResult:
    events: List[dict] = field(default_factory=list)
    unresolved: List[dict] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)

    def summary(self) -> dict:
        return {"events": len(self.events), "by_type": dict(Counter((e["protocol"], e["type"]) for e in self.events)),
                "unresolved": len(self.unresolved), "skipped": dict(self.skipped)}


# ---- the decoder --------------------------------------------------------------------------------
class LogDecoder:
    def __init__(self, book: AddressBook):
        self.book = book

    def decode(self, logs: Iterable[dict]) -> DecodeResult:
        raws = sorted((normalise_log(l) for l in logs), key=lambda r: (r.block, r.log_index))
        res = DecodeResult()
        # rate mode of each Aave repay, from the debt-token Burn in the same transaction
        burns: Dict[Tuple[str, str, str], int] = {}
        for r in raws:
            if r.address in self.book.debt_tokens and r.topics and _AAVE_BY_TOPIC.get(r.topics[0], EventSpec("", ())).name == "Burn":
                underlying, mode = self.book.debt_tokens[r.address]
                user = "0x" + r.topics[1][-40:]
                key = (r.tx, underlying, user)
                burns[key] = mode if key not in burns or burns[key] == mode else 0      # 0 = both burned: ambiguous
        b = self.book
        for r in raws:
            if not r.topics:
                res.skipped["no topics"] += 1
                continue
            try:
                if r.address in b.lending_pools or r.address in b.configurators or r.address in b.aggregators:
                    self._aave(r, res, burns)
                elif r.address in b.ctokens or r.address in b.comptrollers:
                    self._compound(r, res)
                elif r.address in b.debt_tokens:
                    res.skipped["debt token log (used for repay rate modes only)"] += 1
                else:
                    res.skipped[f"address not in the address book: {r.address}"] += 1
            except ValueError as e:
                res.unresolved.append({"block": r.block, "log_index": r.log_index, "tx": r.tx, "address": r.address, "reason": str(e)})
        return res

    @staticmethod
    def _base(r: RawLog, protocol: str, typ: str) -> dict:
        if r.timestamp is None:
            raise ValueError("log has no timestamp; join the block time before decoding")
        return {"protocol": protocol, "block": r.block, "timestamp": r.timestamp, "type": typ, "tx": r.tx, "log_index": r.log_index}

    # ---- Aave v2 ----------------------------------------------------------------------------
    def _aave(self, r: RawLog, res: DecodeResult, burns: dict) -> None:
        b = self.book
        spec = _AAVE_BY_TOPIC.get(r.topics[0])
        if spec is None:
            res.skipped[f"aave topic {r.topics[0]}"] += 1
            return
        f = decode_event(spec, r.topics, r.data)
        ev = lambda typ, **kw: res.events.append({**self._base(r, "aave_v2", typ), **kw})
        n = spec.name
        if r.address in b.aggregators:
            if n != "AnswerUpdated":
                res.skipped[f"aggregator event {n}"] += 1
                return
            if f["current"] <= 0:
                raise ValueError("Chainlink answer is not positive")
            ev("price", asset=b.asset(b.aggregators[r.address]), price=str(f["current"]))
        elif n == "Deposit":
            ev("deposit", user=f["user"], asset=b.asset(f["reserve"]), amount=str(f["amount"]), on_behalf_of=f["onBehalfOf"])
        elif n == "Withdraw":
            ev("withdraw", user=f["user"], asset=b.asset(f["reserve"]), amount=str(f["amount"]), to=f["to"])
        elif n == "Borrow":
            # the debt is opened for onBehalfOf (credit delegation); the replayer
            # books a borrow against `user`, so `user` is the debtor here
            ev("borrow", user=f["onBehalfOf"], asset=b.asset(f["reserve"]), amount=str(f["amount"]), rate_mode=int(f["borrowRateMode"]),
               on_behalf_of=f["onBehalfOf"], caller=f["user"])
        elif n == "Repay":
            # event: `user` is the debtor, `repayer` pays. Replay: user pays for on_behalf_of
            extra = {}
            mode = burns.get((r.tx, f["reserve"], f["user"]))
            if mode in (1, 2):
                extra["rate_mode"] = mode
            ev("repay", user=f["repayer"], asset=b.asset(f["reserve"]), amount=str(f["amount"]), on_behalf_of=f["user"], **extra)
        elif n in ("ReserveUsedAsCollateralEnabled", "ReserveUsedAsCollateralDisabled"):
            ev("set_collateral", user=f["user"], asset=b.asset(f["reserve"]), use=n.endswith("Enabled"))
        elif n == "FlashLoan":
            ev("flashloan", asset=b.asset(f["asset"]), premium=str(f["premium"]), amount=str(f["amount"]))
        elif n == "LiquidationCall":
            ev("liquidation_call", user=f["user"], collateral_asset=b.asset(f["collateralAsset"]), debt_asset=b.asset(f["debtAsset"]),
               debt_to_cover=str(f["debtToCover"]), liquidated_collateral_amount=str(f["liquidatedCollateralAmount"]),
               liquidator=f["liquidator"], receive_atoken=bool(f["receiveAToken"]))
        elif n == "CollateralConfigurationChanged":
            # one atomic event: the contract validates the three values as a set
            # (ltv <= threshold, threshold x bonus <= 100%), so applying them one
            # at a time can pass through a state the contract would reject
            ev("param", parameter="collateral_configuration", asset=b.asset(f["asset"]),
               new={"ltv": str(f["ltv"]), "liquidation_threshold": str(f["liquidationThreshold"]), "liquidation_bonus": str(f["liquidationBonus"])})
        elif n == "ReserveFactorChanged":
            ev("param", parameter="reserve_factor", asset=b.asset(f["asset"]), new=str(f["factor"]))
        elif n == "ReserveInterestRateStrategyChanged":
            s = b.strategies.get(f["strategy"])
            if s is None:
                raise ValueError(f"rate strategy {f['strategy']} is not in the address book (its constants are not in any log)")
            ev("param", parameter="strategy", asset=b.asset(f["asset"]), new={k: str(v) for k, v in s.items()}, strategy_address=f["strategy"])
        elif n == "ReserveInitialized":
            meta = b.reserves.get(f["asset"])
            s = b.strategies.get(f["interestRateStrategyAddress"])
            if meta is None or s is None:
                raise ValueError(f"reserve {f['asset']} needs decimals and the constants of strategy {f['interestRateStrategyAddress']} from the address book")
            # collateral parameters start at zero; CollateralConfigurationChanged follows as param events
            ev("reserve_init", asset=b.asset(f["asset"]), decimals=int(meta["decimals"]), ltv=0, lt=0, bonus=0,
               reserve_factor=int(meta.get("reserve_factor", 0)), stable_borrowing_enabled=bool(meta.get("stable_borrowing_enabled", False)),
               strategy={k: str(v) for k, v in s.items()}, a_token=f["aToken"])
        else:
            res.skipped[f"aave event {n} (no replay effect modelled)"] += 1

    # ---- Compound v2 ----------------------------------------------------------------------------
    def _compound(self, r: RawLog, res: DecodeResult) -> None:
        b = self.book
        specs = [e for e in COMPOUND_V2_EVENTS if e.topic == r.topics[0]]
        if not specs:
            res.skipped[f"compound topic {r.topics[0]}"] += 1
            return
        spec = specs[0]
        f = decode_event(spec, r.topics, r.data)
        ev = lambda typ, **kw: res.events.append({**self._base(r, "compound_v2", typ), **kw})

        def sym(addr: str) -> str:
            s = b.ctokens.get(addr.lower())
            if s is None:
                raise ValueError(f"cToken {addr} is not in the address book")
            return s
        n = spec.name
        if r.address in b.comptrollers:
            if n == "MarketEntered":
                ev("enter_market", user=f["account"], symbol=sym(f["cToken"]))
            elif n == "MarketExited":
                ev("exit_market", user=f["account"], symbol=sym(f["cToken"]))
            elif n == "NewCollateralFactor":
                ev("param", parameter="collateral_factor", symbol=sym(f["cToken"]), new=str(f["newCollateralFactorMantissa"]),
                   old=str(f["oldCollateralFactorMantissa"]))
            elif n == "NewCloseFactor":
                ev("param", parameter="close_factor", new=str(f["newCloseFactorMantissa"]), old=str(f["oldCloseFactorMantissa"]))
            elif n == "NewLiquidationIncentive":
                ev("param", parameter="liquidation_incentive", new=str(f["newLiquidationIncentiveMantissa"]), old=str(f["oldLiquidationIncentiveMantissa"]))
            elif n == "NewBorrowCap":
                ev("param", parameter="borrow_cap", symbol=sym(f["cToken"]), new=str(f["newBorrowCap"]))
            elif n == "ActionPaused":
                if f["action"] == "Borrow":
                    ev("borrow_paused", symbol=sym(f["cToken"]), state=bool(f["pauseState"]))
                else:
                    res.skipped[f"compound pause of {f['action']} (not modelled)"] += 1
            elif n == "MarketListed":
                s = sym(f["cToken"])
                meta = b.markets.get(s)
                if meta is None:
                    raise ValueError(f"market {s} needs decimals, the initial exchange rate and its rate model from the address book")
                ev("market_init", symbol=s, **{k: (str(v) if isinstance(v, int) and not isinstance(v, bool) else v) for k, v in meta.items()})
            else:
                res.skipped[f"comptroller event {n}"] += 1
            return
        s = sym(r.address)
        if n == "Mint":
            ev("mint", user=f["minter"], symbol=s, amount=str(f["mintAmount"]), tokens=str(f["mintTokens"]))
        elif n == "Redeem":
            # the replayer redeems by tokens when `tokens` is nonzero; the underlying amount is kept for reference only
            ev("redeem", user=f["redeemer"], symbol=s, tokens=str(f["redeemTokens"]), amount_out=str(f["redeemAmount"]))
        elif n == "Borrow":
            ev("borrow", user=f["borrower"], symbol=s, amount=str(f["borrowAmount"]), account_borrows=str(f["accountBorrows"]))
        elif n == "RepayBorrow":
            ev("repay", user=f["payer"], symbol=s, amount=str(f["repayAmount"]), borrower=f["borrower"], account_borrows=str(f["accountBorrows"]))
        elif n == "LiquidateBorrow":
            ev("liquidate", liquidator=f["liquidator"], borrower=f["borrower"], borrowed=s, collateral=sym(f["cTokenCollateral"]),
               repay_amount=str(f["repayAmount"]), seize_tokens=str(f["seizeTokens"]))
        elif n == "AccrueInterest":
            ev("accrue", symbol=s, borrow_index=str(f["borrowIndex"]), total_borrows=str(f["totalBorrows"]))
        elif n == "ReservesAdded":
            ev("add_reserves", symbol=s, amount=str(f["addAmount"]))
        elif n == "ReservesReduced":
            ev("reduce_reserves", symbol=s, amount=str(f["reduceAmount"]))
        elif n == "NewReserveFactor":
            ev("param", parameter="reserve_factor", symbol=s, new=str(f["newReserveFactorMantissa"]), old=str(f["oldReserveFactorMantissa"]))
        elif n == "NewMarketInterestRateModel":
            m = b.rate_models.get(f["newInterestRateModel"])
            if m is None:
                raise ValueError(f"rate model {f['newInterestRateModel']} is not in the address book (its constants are not in any log)")
            ev("param", parameter="rate_model", symbol=s, new={k: (str(v) if isinstance(v, int) else v) for k, v in m.items()},
               model_address=f["newInterestRateModel"])
        else:
            res.skipped[f"ctoken event {n}"] += 1


def decode_jsonl(path_in: str, path_out: str, book: AddressBook) -> DecodeResult:
    """Decode a JSON-lines file of raw logs and write the replay stream as JSON lines."""
    import json
    with open(path_in, encoding="utf-8") as f:
        res = LogDecoder(book).decode(json.loads(line) for line in f if line.strip())
    with open(path_out, "w", encoding="utf-8") as f:
        for e in res.events:
            f.write(json.dumps(e) + "\n")
    return res
