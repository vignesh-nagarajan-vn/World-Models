"""Aave v2 on real mainnet logs: rebuild the market's state from the chain and
check the exact engine (`aave_v2.py`) against it.

`replay.Replayer` feeds user actions through the engine and lets the engine
evolve the state. On real history that stream is incomplete: aToken transfers,
rate-mode swaps, stable-rate rebalances and treasury mints move balances with
no LendingPool action event that the engine models. This module takes the
other route, which needs no modelled action at all:

  balances   from the token contracts' own events. Every aToken, variable
             debt token and stable debt token logs each balance change with
             the amount and the index (or, for stable debt, the balance and
             the rate), so each user's scaled balance is exact.
  indices    from `ReserveDataUpdated`, which carries both indices and the
             three rates after every pool action.
  flags      from `ReserveUsedAsCollateralEnabled/Disabled`. The pool emits
             one on every change of the flag, including the implicit ones.
  risk       from the LendingPoolConfigurator's events.
  parameters
  prices     from `AaveOracle`'s `AssetSourceUpdated`, the Chainlink
             aggregators' `AnswerUpdated`, and the aggregators' `AddedAccess`
             grants, which tie an aggregator to the feed proxy that reads it.

The state lives in an `AaveV2Pool`, so every number below is computed by the
engine's own code. Four checks run on it:

  liquidations   for each `LiquidationCall`, at the state just before the
                 call's first log: the user was liquidatable (health factor
                 below 1), the debt covered respects the close factor, and
                 `liquidatedCollateralAmount` equals the engine's value to the
                 wei.
  indices        each `ReserveDataUpdated` against the engine's projection of
                 both indices from the previous one (`linear_interest`,
                 `compounded_interest`, the flash-loan premium).
  stable debt    each stable-debt event's `currentBalance` against the
                 engine's compounded balance, and its `newTotalSupply` against
                 the engine's compounded total supply.
  balances       no burn or transfer exceeds the balance it draws on.

What it does not check: the engine's own state transitions for deposit,
withdraw, borrow and repay, and the rate strategy. Those need the strategy
constants, which no log carries.

Nothing here is a new claim. It is a validation harness for W1.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..data.abi import topic0
from .aave_v2 import (HEALTH_FACTOR_LIQUIDATION_THRESHOLD, LIQUIDATION_CLOSE_FACTOR_PERCENT, AaveV2Pool, RateStrategy, Reserve,
                      ReserveConfig, StableDebt)
from .fixedpoint import RAY, UINT256_MAX, compounded_interest, linear_interest, percent_mul, ray_div, ray_mul, wad_to_ray

WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
ASSIGNMENT_CAP = 256       # joint choices of aggregators tried per liquidation in one search
LIDO_LEGACY_ORACLE = "0x442af784a788a5bd6f42a01ebe9f287a871243fb"
STETH_DUST = 1000          # wei of internal aSTETH balance tolerated on a burn or transfer

# ---- event topics ------------------------------------------------------------------------------
T_RDU = topic0("ReserveDataUpdated(address,uint256,uint256,uint256,uint256,uint256)")
T_COLL_ON = topic0("ReserveUsedAsCollateralEnabled(address,address)")
T_COLL_OFF = topic0("ReserveUsedAsCollateralDisabled(address,address)")
T_LIQ = topic0("LiquidationCall(address,address,address,uint256,uint256,address,bool)")
T_DEPOSIT = topic0("Deposit(address,address,address,uint256,uint16)")
T_WITHDRAW = topic0("Withdraw(address,address,address,uint256)")
T_BORROW = topic0("Borrow(address,address,address,uint256,uint256,uint256,uint16)")
T_REPAY = topic0("Repay(address,address,address,uint256)")
T_SWAP = topic0("Swap(address,address,uint256)")
T_REBALANCE = topic0("RebalanceStableBorrowRate(address,address)")
T_FLASH = topic0("FlashLoan(address,address,address,uint256,uint256,uint16)")
POOL_ACTIONS = {T_DEPOSIT: "deposit", T_WITHDRAW: "withdraw", T_BORROW: "borrow", T_REPAY: "repay", T_SWAP: "swap",
                T_REBALANCE: "rebalance", T_FLASH: "flashloan", T_LIQ: "liquidation"}

T_INIT = topic0("ReserveInitialized(address,address,address,address,address)")
T_COLLCFG = topic0("CollateralConfigurationChanged(address,uint256,uint256,uint256)")
T_RF = topic0("ReserveFactorChanged(address,uint256)")
T_BORROW_ON = topic0("BorrowingEnabledOnReserve(address,bool)")
T_BORROW_OFF = topic0("BorrowingDisabledOnReserve(address)")
T_STABLE_ON = topic0("StableRateEnabledOnReserve(address)")
T_STABLE_OFF = topic0("StableRateDisabledOnReserve(address)")
T_FROZEN = topic0("ReserveFrozen(address)")
T_UNFROZEN = topic0("ReserveUnfrozen(address)")
T_ACTIVATED = topic0("ReserveActivated(address)")
T_DEACTIVATED = topic0("ReserveDeactivated(address)")

T_A_MINT = topic0("Mint(address,uint256,uint256)")
T_A_BURN = topic0("Burn(address,address,uint256,uint256)")
T_A_MOVE = topic0("BalanceTransfer(address,address,uint256,uint256)")
T_V_MINT = topic0("Mint(address,address,uint256,uint256)")
T_V_BURN = topic0("Burn(address,uint256,uint256)")
T_S_MINT = topic0("Mint(address,address,uint256,uint256,uint256,uint256,uint256,uint256)")
T_S_BURN = topic0("Burn(address,uint256,uint256,uint256,uint256,uint256)")
T_TRANSFER = topic0("Transfer(address,address,uint256)")
T_APPROVAL = topic0("Approval(address,address,uint256)")

T_SOURCE = topic0("AssetSourceUpdated(address,address)")
T_FALLBACK = topic0("FallbackOracleUpdated(address)")
T_FALLBACK_PRICE = topic0("AssetPriceUpdated(address,uint256,uint256)")
T_ANSWER = topic0("AnswerUpdated(int256,uint256,uint256)")
T_ADDED = topic0("AddedAccess(address)")
T_REMOVED = topic0("RemovedAccess(address)")
T_LIDO_LEGACY = topic0("PostTotalShares(uint256,uint256,uint256,uint256)")
T_LIDO_V2 = topic0("TokenRebased(uint256,uint256,uint256,uint256,uint256,uint256,uint256)")

ORACLE_TOPICS = (T_SOURCE, T_FALLBACK, T_FALLBACK_PRICE, T_ANSWER, T_ADDED, T_REMOVED, T_LIDO_LEGACY, T_LIDO_V2)

# row layout of aws_logs.iter_rows
BLOCK, TS, TXI, LI, TX, ADDR, T0, T1, T2, T3, DATA, WHY = range(12)


def _w(data: str, k: int) -> int:
    """k-th 32-byte word of a log's data."""
    return int(data[2 + 64 * k: 66 + 64 * k], 16)


def _a(topic: str) -> str:
    """Address held in a 32-byte topic or data word."""
    return "0x" + topic[-40:]


def _signed(topic: str) -> int:
    v = int(topic, 16)
    return v - (1 << 256) if v >> 255 else v


# ---- prices ------------------------------------------------------------------------------------
USD_KEY = "0x10f7fc1f91ba351f9c629c5947ad69bd03c05b96"      # the key AaveOracle uses for its ETH/USD feed
SUSHI = "0x6b3595068778dd592e39a122f4f5a5cf09c90fe2"
SUSHI_BAR = "0x8798249c2e607446efb7ad49ec89dd1865ff4272"

# Price sources of the Aave v2 main market that are adapter contracts, not Chainlink feed proxies. An adapter
# logs nothing and its formula is in no log. Each entry was identified on 2026-11-22 by exact value matching:
# the formula reproduces the amounts of every liquidation that needs the asset's price, to the wei, and no
# other formula of the family tried does (`experiments/w1_probe_price_sources.py` is the search, its saved
# output lists the counts, and the replay report repeats them). A feed proxy named here is the reader that the
# matching aggregators granted access to. Kinds, with e the ETH/USD feed's answer (8 decimals):
#   usd_fixed    usd x 1e18 // e                        a constant in US dollars
#   eth_fixed    1e18                                   one ETH
#   usd_feed     a x 1e18 // e                          a USD feed
#   eth_via_usd  (a x e // 1e18) x 1e18 // e            an ETH feed taken to USD with 8 decimals and back
#   product      a x b // scale                         two feeds chained
#   xsushi       a x SUSHI in the SushiBar // xSUSHI supply
MAINNET_PRICE_ADAPTERS = {
    # GUSD, both of its sources (the first until block 11,635,034): 1 USD
    "0x61322e7eb0853efdecdb0570f6d0870a41a689c5": {"kind": "usd_fixed", "usd": 10**8},
    "0xec6f4cd64d28ef32507e2dc399948aae9bbedd7e": {"kind": "usd_fixed", "usd": 10**8},
    # xSUSHI until block 16,704,132: the SUSHI/ETH feed times the bar's ratio
    "0x9b26214bec078e68a394aaebfbfff406ce14893f": {"kind": "xsushi", "proxy": "0xe572cef69f43c2e488b33924af04bdace19079cf"},
    # ENS: ENS/USD
    "0xd4641b75015e6536e8102d98479568d05d7123db": {"kind": "usd_feed", "proxy": "0x5c00128d4d1c2f4f652c267d7bcdd7ac99c16e16"},
    # LUSD from block 15,435,842 to 19,723,911: LUSD/USD. One liquidation prices LUSD in that time, so this entry
    # rests on one exact match.
    "0x60c0b047133f696334a2b7f68af0b49d2f3d4f72": {"kind": "usd_feed", "proxy": "0x3d7ae7e594f2f2091ad8798313450130d0aba3a0"},
    # WBTC from block 17,400,308: BTC/ETH (its earlier source) times WBTC/BTC
    "0xfd858c8bc5ac5e10f01018bc78471bb0dc392247": {"kind": "product", "scale": 10**8,
                                                   "proxies": ("0xdeb288f737066589598e9214e782fa5a8ed689e8", "0xfdfd9c85ad200c506cf9e21f1fd8dd01932fbb23")},
    # stETH from block 17,546,061: one ETH
    "0xade6cba6c45aa8e9d0337cac3d2619eabc39d901": {"kind": "eth_fixed"},
    # FEI from block 17,827,655: 0.95 USD
    "0xac3af0f4a52c577cc2c241df51a01fde3d06d93b": {"kind": "usd_fixed", "usd": 95 * 10**6},
    # The stablecoins and DPI, all re-pointed at block 19,723,911 (2024-04-24)
    "0xeff57b0c8987eea8c491bddd2f64c1c21297cf74": {"kind": "usd_feed", "proxy": "0x3e7d1eab13ad0104d2750b8863b489d65364e32d"},     # USDT
    "0x9f2817536cfd48bf59243d9d8802a5670f5be05d": {"kind": "usd_feed", "proxy": "0x8fffffd4afb6115b954bd326cbe7b4ba576818f6"},     # USDC
    "0xd486fe27aab0b3cad1462d767292dd7a84f06e58": {"kind": "usd_feed", "proxy": "0xaed0c38402a5d19df6e4c03f4e2dced6e29c1ee9"},     # DAI
    "0x776292e6eb3ed2d28c0cfa77bab9378a771424be": {"kind": "usd_feed", "proxy": "0x09023c0da49aaf8fc3fa3adf34c6a7016d38d5e3"},     # USDP
    "0x1f7e2ccd6702a5c587160390a52111af6020ac92": {"kind": "usd_feed", "proxy": "0xb9e1e3a9feff48998e45fa90847ed4d467e8bcfd"},     # FRAX
    "0x65f05c3bc078bf24edeacfd48d6312c103ac4a61": {"kind": "usd_feed", "proxy": "0xec746ecf986e2927abd291a2a1716c940100f8ba"},     # TUSD
    "0x378e959c0ecbba793217913ce1d8745f6d6b7ac7": {"kind": "usd_feed", "proxy": "0xfaa9147190c2c2cc5b8387b4f49016bdb3380572"},     # BUSD
    "0x2fe9ecf3024b5a63f50ec0efc53b8ff2c09f2e93": {"kind": "usd_feed", "proxy": "0xd2a593bf7594ace1fad597adb697b5645d5eddb2"},     # DPI
    "0x00753d870ceda60b38a9efeb47a724160bd8a749": {"kind": "eth_via_usd", "proxy": "0x8e0b7e6062272b5ef4524250bfff8e5bd3497757"},  # sUSD
    "0x51d08b4912d33d051b57d784c7cafc0cd42c0f45": {"kind": "eth_via_usd", "proxy": "0xa20623070413d42a5c01db2c8111640dd7a5a03a"},  # UST
}
# One source is left unpriced, an adapter with no liquidation to identify it: LUSD from block 19,723,911
# (0x3a1b874ec865c466046cf131516d26cc228df0b3). xSUSHI's source from block 16,704,132
# (0xf05d9b6c08757eacb1fbec18e36a1b7566a13deb) needs no entry: aggregators grant it access, so it reads as a feed.

Origin = Tuple[Tuple[str, str], ...]          # the (feed proxy, aggregator) pairs a price was read from


class AaveOracleFeed:
    """`AaveOracle.getAssetPrice` rebuilt from logs.

    The oracle returns 1 ether for WETH. For any other asset it calls
    `latestAnswer()` on the asset's source, and uses the fallback oracle when
    there is no source or the answer is not positive. A source is a Chainlink
    feed proxy, which forwards to its current aggregator, or an adapter
    contract that combines feeds (`adapters`).

    The proxy logs nothing when it switches aggregator, so the link is taken
    from the aggregators: each one logs `AddedAccess(proxy)` when the proxy
    is allowed to read it. During a migration two aggregators are live for one
    proxy. `candidates` returns the price under each live aggregator, and
    puts first the one the evidence `timeline` names for the current block.
    The timeline is learned from the chain itself: at a liquidation, the
    aggregator whose answer reproduces the seized amount to the wei is the
    one the proxy was reading (`AaveChainState.check_liquidation`).
    """

    def __init__(self, oracle: str, weth: str = WETH, timeline: Optional[Dict[str, List[Tuple[int, str]]]] = None,
                 fresh_blocks: int = 20_000, adapters: Optional[Dict[str, dict]] = None):
        self.oracle, self.weth = oracle.lower(), weth.lower()
        self.sources: Dict[str, str] = {}
        self.fallback: Optional[str] = None
        self.fallback_prices: Dict[str, int] = {}
        self.answers: Dict[str, Tuple[int, int]] = {}          # aggregator -> (answer, block)
        self.readers: Dict[str, List[str]] = {}                # reader (proxy) -> aggregators that granted it access
        self.source_changes: List[tuple] = []
        # which aggregator a migrating feed was read from, as exact liquidation amounts showed it: proxy -> [(block, aggregator)]
        self.timeline = {k: sorted(v) for k, v in (timeline or {}).items()}
        self.fresh_blocks = fresh_blocks
        self.adapters = {k.lower(): v for k, v in (MAINNET_PRICE_ADAPTERS if adapters is None else adapters).items()}
        self.bar_sushi = 0                                      # SUSHI held by the SushiBar
        self.bar_supply = 0                                     # xSUSHI supply
        self.block = 0

    def on_log(self, row) -> None:
        t0 = row[T0]
        self.block = row[BLOCK]
        if t0 == T_ANSWER:
            if row[T1] is not None:                              # a contract reusing the signature with no indexed answer is not a feed
                self.answers[row[ADDR]] = (_signed(row[T1]), row[BLOCK])
        elif t0 == T_ADDED:
            user = _a(row[DATA][2:66])
            lst = self.readers.setdefault(user, [])
            if row[ADDR] in lst:
                lst.remove(row[ADDR])
            lst.append(row[ADDR])
        elif t0 == T_REMOVED:
            user = _a(row[DATA][2:66])
            if row[ADDR] in self.readers.get(user, []):
                self.readers[user].remove(row[ADDR])
        elif t0 == T_TRANSFER:
            if row[ADDR] == SUSHI:
                v = _w(row[DATA], 0) if len(row[DATA]) >= 66 else 0
                if _a(row[T2]) == SUSHI_BAR:
                    self.bar_sushi += v
                if _a(row[T1]) == SUSHI_BAR:
                    self.bar_sushi -= v
            elif row[ADDR] == SUSHI_BAR:
                v = _w(row[DATA], 0) if len(row[DATA]) >= 66 else 0
                if int(row[T1], 16) == 0:
                    self.bar_supply += v
                if int(row[T2], 16) == 0:
                    self.bar_supply -= v
        elif row[ADDR] == self.oracle:
            if t0 == T_SOURCE:
                asset, src = _a(row[T1]), _a(row[T2])
                self.sources[asset] = src
                self.source_changes.append((row[BLOCK], asset, src))
            elif t0 == T_FALLBACK:
                self.fallback = _a(row[T1])
        elif t0 == T_FALLBACK_PRICE and row[ADDR] == self.fallback:
            self.fallback_prices[_a(row[DATA][2:66])] = _w(row[DATA], 1)

    # ---- feeds -------------------------------------------------------------------------------
    def feed(self, reader: str) -> List[Tuple[int, str]]:
        """Live answers of the feed behind `reader`, as (answer, aggregator),
        the timeline's aggregator first. `reader` is a feed proxy, or an
        aggregator used directly. Only aggregators that answered within
        `fresh_blocks` are admitted, which drops the dead aggregators of
        earlier phases; if none is that fresh, all are kept."""
        out: List[Tuple[int, str, int]] = []
        if reader in self.answers:
            out.append((self.answers[reader][0], reader, self.answers[reader][1]))
        for agg in reversed(self.readers.get(reader, [])):
            if agg in self.answers and agg != reader:
                out.append((self.answers[agg][0], agg, self.answers[agg][1]))
        out = [x for x in out if x[0] > 0]
        fresh = [x for x in out if self.block - x[2] <= self.fresh_blocks]
        out = fresh or out
        if len(out) > 1 and reader in self.timeline:
            first = self._active(reader)
            out.sort(key=lambda x: x[1] != first)                 # stable: the named aggregator first, the rest newest grant first
        return [(p, o) for p, o, _ in out]

    def _active(self, reader: str) -> Optional[str]:
        """The aggregator the timeline names for the current block: the one of
        the last evidence at or before it, else of the first evidence after."""
        import bisect
        tl = self.timeline[reader]
        i = bisect.bisect_right(tl, (self.block, "\uffff"))
        return tl[i - 1][1] if i else tl[0][1]

    def candidates(self, asset: str) -> List[Tuple[int, Origin]]:
        """Possible oracle prices of `asset` now, most likely first, as
        (price, origin). Empty when no log gives one."""
        if asset == self.weth:
            return [(10**18, ())]
        out: List[Tuple[int, Origin]] = []
        src = self.sources.get(asset)
        if src and src != "0x" + "0" * 40:
            ad = self.adapters.get(src)
            if ad is None:
                out = [(p, ((src, o),)) for p, o in self.feed(src)]
            else:
                kind = ad["kind"]
                usd = self.sources.get(USD_KEY)
                eth = self.feed(usd) if usd and kind in ("usd_fixed", "usd_feed", "eth_via_usd") else []
                if kind == "usd_fixed":
                    out = [(ad["usd"] * 10**18 // e, ((usd, oe),)) for e, oe in eth]
                elif kind == "eth_fixed":
                    out = [(ad.get("eth", 10**18), ())]
                elif kind == "usd_feed":
                    out = [(a * 10**18 // e, ((ad["proxy"], oa), (usd, oe))) for a, oa in self.feed(ad["proxy"]) for e, oe in eth]
                elif kind == "eth_via_usd":
                    out = [((a * e // 10**18) * 10**18 // e, ((ad["proxy"], oa), (usd, oe))) for a, oa in self.feed(ad["proxy"]) for e, oe in eth]
                elif kind == "product":
                    pa, pb = ad["proxies"]
                    out = [(a * b // ad["scale"], ((pa, oa), (pb, ob))) for a, oa in self.feed(pa) for b, ob in self.feed(pb)]
                elif kind == "xsushi" and self.bar_supply > 0:
                    out = [(a * self.bar_sushi // self.bar_supply, ((ad["proxy"], oa),)) for a, oa in self.feed(ad["proxy"])]
        out = [(p, o) for p, o in out if p > 0]
        if not out and asset in self.fallback_prices and self.fallback_prices[asset] > 0:
            out.append((self.fallback_prices[asset], (("fallback", "fallback"),)))
        return out

    def price(self, asset: str) -> Optional[int]:
        c = self.candidates(asset)
        return c[0][0] if c else None


# ---- results -----------------------------------------------------------------------------------
@dataclass
class LiquidationRecord:
    block: int
    timestamp: int
    tx: str
    log_index: int
    user: str
    collateral: str
    debt: str
    debt_to_cover: int
    collateral_amount: int
    liquidator: str
    receive_atoken: bool
    health_factor: Optional[float] = None
    eligible: Optional[bool] = None
    close_factor_ok: Optional[bool] = None
    amount_match: Optional[bool] = None
    expected_collateral: Optional[int] = None
    expected_debt: Optional[int] = None
    capped: Optional[bool] = None            # the user's whole collateral was taken
    status: str = "checked"                  # checked | no_price | unsupported
    note: str = ""
    price_origin: str = ""
    collaterals: tuple = ()                  # symbols the user had posted as collateral
    debts: tuple = ()                        # symbols the user owed
    eligible_under: str = ""                 # the oracle state the verdict holds under: "first choice", "liquidated pair", "other assets"
    first_choice_ok: Optional[bool] = None   # eligible and amounts equal under the reconstruction's own choice of aggregators, no search
    assignments: int = 0                     # joint aggregator choices tried on the feeds of the liquidated pair
    matching: int = 0                        # of those, the ones that reproduce both amounts
    eligibility_differs: bool = False        # the amount-reproducing choices disagree on whether the user was liquidatable
    adapter: str = ""                        # the liquidated assets priced through an adapter (`MAINNET_PRICE_ADAPTERS`)

    @property
    def ok(self) -> bool:
        return bool(self.eligible and self.close_factor_ok and self.amount_match)


@dataclass
class ChainReport:
    logs: int = 0
    by_kind: Counter = field(default_factory=Counter)
    liquidations: List[LiquidationRecord] = field(default_factory=list)
    feed_evidence: Dict[str, List[Tuple[int, str]]] = field(default_factory=dict)     # source -> [(block, aggregator)]
    index_checks: int = 0
    index_mismatches: List[dict] = field(default_factory=list)
    index_skipped: Counter = field(default_factory=Counter)
    stable_checks: int = 0
    stable_mismatches: List[dict] = field(default_factory=list)
    stable_supply_checks: int = 0
    stable_supply_mismatches: List[dict] = field(default_factory=list)
    balance_errors: List[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)        # every mismatch counted; the lists above keep the first `max_kept`
    balance_error_assets: Counter = field(default_factory=Counter)
    first_block: Optional[int] = None
    last_block: Optional[int] = None

    def summary(self) -> dict:
        L = self.liquidations
        chk = [l for l in L if l.status == "checked"]
        n = len(chk)
        return {"logs": self.logs, "first_block": self.first_block, "last_block": self.last_block,
                "liquidations": len(L), "checked": n, "no_price": sum(l.status == "no_price" for l in L),
                "unsupported": sum(l.status == "unsupported" for l in L),
                "eligible": sum(bool(l.eligible) for l in chk), "close_factor_ok": sum(bool(l.close_factor_ok) for l in chk),
                "amount_match": sum(bool(l.amount_match) for l in chk), "all_ok": sum(l.ok for l in chk),
                "match_rate": (sum(l.ok for l in chk) / n) if n else None,
                "first_choice_ok": sum(bool(l.first_choice_ok) for l in chk),
                "ok_under": dict(Counter(l.eligible_under for l in chk if l.ok)),
                "several_choices": sum(l.assignments > 1 for l in chk), "several_matching": sum(l.matching > 1 for l in chk),
                "eligibility_differs": sum(l.eligibility_differs for l in chk),
                "index_checks": self.index_checks, "index_mismatches": self.counts["index_mismatches"],
                "index_skipped": dict(self.index_skipped),
                "stable_checks": self.stable_checks, "stable_mismatches": self.counts["stable_mismatches"],
                "stable_supply_checks": self.stable_supply_checks, "stable_supply_mismatches": self.counts["stable_supply_mismatches"],
                "balance_errors": self.counts["balance_errors"], "by_kind": dict(self.by_kind)}


# ---- the state ---------------------------------------------------------------------------------
class AaveChainState:
    """The Aave v2 main market as the logs describe it, held in an `AaveV2Pool`.

    reserves   a list of objects with underlying, decimals, a_token, v_token,
               s_token and symbol (`d1_spec.AaveReserve`)
    Reserves named in `rebasing` (stETH) hold balances in the token's internal
    unit and are converted with the Lido share rate. Reserves named in
    `unsupported` (AMPL, whose aToken and debt tokens rebase with their own
    arithmetic) are tracked, and any liquidation touching them is reported as
    unsupported instead of checked.
    """

    def __init__(self, reserves: Iterable, pool: str, configurator: str, oracle: str, steth: Optional[str] = None,
                 unsupported: Iterable[str] = (), max_kept: int = 200, timeline: Optional[Dict[str, List[Tuple[int, str]]]] = None,
                 adapters: Optional[Dict[str, dict]] = None):
        self.pool = AaveV2Pool()
        self.pool_address, self.configurator = pool.lower(), configurator.lower()
        self.oracle = AaveOracleFeed(oracle, timeline=timeline, adapters=adapters)
        self.meta = {r.underlying.lower(): r for r in reserves}
        self.symbol = {r.underlying.lower(): r.symbol for r in reserves}
        self.token: Dict[str, Tuple[str, str]] = {}
        for r in reserves:
            a = r.underlying.lower()
            self.token[r.a_token.lower()] = (a, "a")
            self.token[r.v_token.lower()] = (a, "v")
            if r.s_token:
                self.token[r.s_token.lower()] = (a, "s")
        self.a_token = {r.underlying.lower(): r.a_token.lower() for r in reserves}
        self.steth = steth.lower() if steth else None
        self.steth_index: int = RAY                     # stETH per 1e27 shares, from the last Lido report
        self.steth_internal: Dict[str, int] = {}        # aSTETH balances in the token's internal unit
        self.unsupported = {u.lower() for u in unsupported}
        self.report = ChainReport()
        self.max_kept = max_kept
        # per reserve: totals kept incrementally, and the scaled variable supply seen at the last ReserveDataUpdated
        self.scaled_a_total: Dict[str, int] = {}
        self.scaled_v_total: Dict[str, int] = {}
        self.v_total_at_update: Dict[str, int] = {}
        self.seen_update: Dict[str, bool] = {}
        self._flash_claims: Dict[tuple, list] = {}
        self.configs: Dict[str, ReserveConfig] = {}
        self.now_block = 0
        self.action_hooks: List[Callable] = []          # called with (kind, row, state) on every pool action event

    # ---- helpers ---------------------------------------------------------------------------
    def _keep(self, lst: list, item: dict) -> None:
        if len(lst) < self.max_kept:
            lst.append(item)

    def _reserve(self, asset: str) -> Optional[Reserve]:
        return self.pool.reserves.get(asset)

    def set_prices_for(self, user: str) -> Tuple[bool, List[str]]:
        """Put the oracle's current price of every reserve the user holds or
        owes into the engine. Returns (all found, assets without a price)."""
        missing = []
        coll = self.pool.using_as_collateral.get(user, {})
        for asset, r in self.pool.reserves.items():
            has_debt = r.scaled_variable_debt.get(user, 0) > 0 or (user in r.stable_debt and r.stable_debt[user].principal > 0)
            if not (coll.get(asset) or has_debt):
                continue
            p = self.oracle.price(asset)
            if p is None:
                missing.append(asset)
            else:
                self.pool.prices[asset] = p
        return (not missing), missing

    def prepare_user(self, user: str) -> None:
        """Bring the engine's per-user views in line with the chain state:
        the borrowing flags (set wherever there is debt, which is what the
        contract's flag means for the health factor) and, for the rebasing
        reserve, the scaled balance at the current share rate."""
        b = self.pool.borrowing.setdefault(user, {})
        for asset, r in self.pool.reserves.items():
            b[asset] = r.scaled_variable_debt.get(user, 0) > 0 or (user in r.stable_debt and r.stable_debt[user].principal > 0)
        if self.steth and self.steth in self.pool.reserves:
            internal = self.steth_internal.get(user, 0)
            self.pool.reserves[self.steth].scaled_atoken[user] = internal * self.steth_index // RAY

    def health_factor(self, user: str, now: int) -> Optional[int]:
        """The engine's health factor for `user` at `now`, or None when a price is missing."""
        self.pool.now = now
        ok, _ = self.set_prices_for(user)
        if not ok:
            return None
        self.prepare_user(user)
        return self.pool.user_account_data(user).health_factor

    # ---- applying one log ------------------------------------------------------------------
    def apply(self, row) -> None:
        rep = self.report
        rep.logs += 1
        if rep.first_block is None:
            rep.first_block = row[BLOCK]
        rep.last_block = row[BLOCK]
        addr, t0 = row[ADDR], row[T0]
        self.oracle.block = row[BLOCK]                    # the freshness of an aggregator is judged at the current block
        if addr in self.token:
            self._token(row)
        elif addr == self.pool_address:
            self._pool(row)
        elif addr == self.configurator:
            self._configurator(row)
        elif t0 == T_TRANSFER:
            if addr == SUSHI or addr == SUSHI_BAR:
                self.oracle.on_log(row)
        elif t0 in ORACLE_TOPICS:
            if t0 == T_LIDO_LEGACY:
                if addr == LIDO_LEGACY_ORACLE:
                    post, shares = _w(row[DATA], 0), _w(row[DATA], 3)
                    if shares:
                        self.steth_index = RAY * post // shares
            elif t0 == T_LIDO_V2:
                if addr == self.steth:
                    shares, ether = _w(row[DATA], 3), _w(row[DATA], 4)
                    if shares:
                        self.steth_index = RAY * ether // shares
            else:
                self.oracle.on_log(row)

    # ---- token contracts -------------------------------------------------------------------
    def _token(self, row) -> None:
        asset, kind = self.token[row[ADDR]]
        r = self._reserve(asset)
        t0 = row[T0]
        if r is None:
            return
        d = row[DATA]
        if kind == "a":
            if t0 == T_A_MINT:
                self._a_move(r, asset, None, _a(row[T1]), _w(d, 0), _w(d, 1), row)
            elif t0 == T_A_BURN:
                self._a_move(r, asset, _a(row[T1]), None, _w(d, 0), _w(d, 1), row)
            elif t0 == T_A_MOVE:
                self._a_move(r, asset, _a(row[T1]), _a(row[T2]), _w(d, 0), _w(d, 1), row)
        elif kind == "v":
            if t0 == T_V_MINT:
                user, scaled = _a(row[T2]), ray_div(_w(d, 0), _w(d, 1))
                r.scaled_variable_debt[user] = r.scaled_variable_debt.get(user, 0) + scaled
                self.scaled_v_total[asset] = self.scaled_v_total.get(asset, 0) + scaled
                self.report.by_kind["variable mint"] += 1
            elif t0 == T_V_BURN:
                user, scaled = _a(row[T1]), ray_div(_w(d, 0), _w(d, 1))
                bal = r.scaled_variable_debt.get(user, 0)
                if scaled > bal:
                    self.report.counts["balance_errors"] += 1
                    self.report.balance_error_assets[self.symbol[asset]] += 1
                    self._keep(self.report.balance_errors, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset], "token": "variable debt",
                                                            "user": user, "balance": str(bal), "burn": str(scaled)})
                    scaled = bal
                r.scaled_variable_debt[user] = bal - scaled
                if r.scaled_variable_debt[user] == 0:
                    del r.scaled_variable_debt[user]
                self.scaled_v_total[asset] = self.scaled_v_total.get(asset, 0) - scaled
                self.report.by_kind["variable burn"] += 1
        else:
            if t0 == T_S_MINT:
                self._stable(r, asset, row, mint=True)
            elif t0 == T_S_BURN:
                self._stable(r, asset, row, mint=False)

    def _a_move(self, r: Reserve, asset: str, src: Optional[str], dst: Optional[str], value: int, index: int, row) -> None:
        if asset == self.steth:
            scaled = ray_div(value * RAY // self.steth_index, index)
            book = self.steth_internal
        else:
            scaled = ray_div(value, index)
            book = r.scaled_atoken
        if src is not None:
            bal = book.get(src, 0)
            if scaled > bal and asset == self.steth and scaled - bal <= STETH_DUST:
                # the share rate between two Lido reports is known to about 1e-27, so a full exit can read a few wei high
                self.report.by_kind["rebasing dust"] += 1
                scaled = bal
            if scaled > bal:
                self.report.counts["balance_errors"] += 1
                self.report.balance_error_assets[self.symbol[asset]] += 1
                self._keep(self.report.balance_errors, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset], "token": "aToken",
                                                        "user": src, "balance": str(bal), "burn": str(scaled)})
                scaled_out = bal
            else:
                scaled_out = scaled
            book[src] = bal - scaled_out
            if book[src] == 0:
                del book[src]
            if dst is None:
                self.scaled_a_total[asset] = self.scaled_a_total.get(asset, 0) - scaled_out
        if dst is not None:
            book[dst] = book.get(dst, 0) + scaled
            if src is None:
                self.scaled_a_total[asset] = self.scaled_a_total.get(asset, 0) + scaled
        self.report.by_kind["aToken " + ("mint" if src is None else "burn" if dst is None else "transfer")] += 1

    def _stable(self, r: Reserve, asset: str, row, mint: bool) -> None:
        d, now = row[DATA], row[TS]
        if mint:
            user = _a(row[T2])
            amount, current, increase, new_rate, avg_rate, new_supply = (_w(d, k) for k in range(6))
        else:
            user = _a(row[T1])
            amount, current, increase, avg_rate, new_supply = (_w(d, k) for k in range(5))
            new_rate = None
        # the event's currentBalance is the contract's balanceOf(user) before the change: check the engine's
        mine = r.stable_debt_balance(user, now)
        prev_principal = r.stable_debt[user].principal if user in r.stable_debt else 0
        self.report.stable_checks += 1
        if mine != current or current - prev_principal != increase:
            self.report.counts["stable_mismatches"] += 1
            self._keep(self.report.stable_mismatches, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset], "user": user,
                                                       "engine_balance": str(mine), "chain_balance": str(current),
                                                       "engine_principal": str(prev_principal), "chain_increase": str(increase)})
        prev_supply = r.stable_total_supply(now)
        sd = r.stable_debt.setdefault(user, StableDebt())
        # The same Mint event comes from two places. StableDebtToken.mint (a borrow, or the mint half of a swap
        # or rebalance) logs newTotalSupply = previousSupply + amount. StableDebtToken.burn logs a Mint when the
        # interest accrued exceeds the amount repaid, and then newTotalSupply = previousSupply - repaid.
        regular = mint and new_supply == prev_supply + amount
        repaid = (increase - amount) if mint else (amount + increase)
        if not regular:
            self.report.stable_supply_checks += 1
            if new_supply != (prev_supply - repaid if prev_supply > repaid else 0):
                self.report.counts["stable_supply_mismatches"] += 1
                self._keep(self.report.stable_supply_mismatches, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset], "user": user,
                                                                  "kind": "mint" if mint else "burn", "engine_previous_supply": str(prev_supply),
                                                                  "repaid": str(repaid), "chain_new_supply": str(new_supply)})
                regular = mint and new_supply > prev_supply      # fall back to the direction of the supply change
        else:
            self.report.stable_supply_checks += 1
        if regular:
            sd.principal, sd.rate, sd.timestamp = current + amount, new_rate, now
            self.report.by_kind["stable mint"] += 1
        elif mint:
            sd.principal, sd.timestamp = current - increase + amount, now
            self.report.by_kind["stable mint (burn path)"] += 1
        else:
            sd.principal = current - increase - amount
            if sd.principal < 0:
                self.report.counts["balance_errors"] += 1
                self.report.balance_error_assets[self.symbol[asset]] += 1
                self._keep(self.report.balance_errors, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset], "token": "stable debt",
                                                        "user": user, "balance": str(current - increase), "burn": str(amount)})
                sd.principal = 0
            if sd.principal == 0:
                sd.rate, sd.timestamp = 0, 0
            else:
                sd.timestamp = now
            self.report.by_kind["stable burn"] += 1
        if sd.principal == 0:
            r.stable_debt.pop(user, None)
        r.stable_principal_supply, r.stable_avg_rate, r.stable_total_supply_timestamp = new_supply, avg_rate, now
        if not regular and avg_rate == 0:
            # StableDebtToken.burn has a rounding guard: when the user's rate times the amount is at least the
            # average rate times the supply, it stores _totalSupply = 0 and _avgStableRate = 0, yet logs the
            # supply it had computed before the guard. The stored value is what the next event builds on.
            r.stable_principal_supply = 0

    # ---- the pool ---------------------------------------------------------------------------
    def _pool(self, row) -> None:
        t0 = row[T0]
        if t0 == T_RDU:
            self._reserve_data_updated(row)
        elif t0 == T_COLL_ON or t0 == T_COLL_OFF:
            asset, user = _a(row[T1]), _a(row[T2])
            self.pool.using_as_collateral.setdefault(user, {})[asset] = t0 == T_COLL_ON
        elif t0 in POOL_ACTIONS:
            kind = POOL_ACTIONS[t0]
            self.report.by_kind[kind] += 1
            for hook in self.action_hooks:
                hook(kind, row, self)

    def _reserve_data_updated(self, row) -> None:
        asset = _a(row[T1])
        r = self._reserve(asset)
        if r is None:
            return
        d, now = row[DATA], row[TS]
        liq_rate, stable_rate, var_rate, liq_index, var_index = (_w(d, k) for k in range(5))
        rep = self.report
        if not self.seen_update.get(asset):
            rep.index_skipped["reserve older than the stream"] += 1
        elif asset in self.unsupported:
            rep.index_skipped["unsupported reserve"] += 1
        else:
            # ReserveLogic._updateIndexes from the previous state, then the flash-loan premium if one is pending
            exp_liq, exp_var = r.liquidity_index, r.variable_borrow_index
            if r.current_liquidity_rate > 0:
                exp_liq = ray_mul(linear_interest(r.current_liquidity_rate, r.last_update_timestamp, now), r.liquidity_index)
                if self.v_total_at_update.get(asset, 0) != 0:
                    exp_var = ray_mul(compounded_interest(r.current_variable_borrow_rate, r.last_update_timestamp, now), r.variable_borrow_index)
            rep.index_checks += 1
            if exp_var != var_index or exp_liq != liq_index:
                flash_ok = False
                if exp_var == var_index and liq_index > exp_liq:
                    # LendingPool.flashLoan: cumulateToLiquidityIndex(totalSupply, premium) between updateState and this event.
                    # The premium is in the FlashLoan event, which comes after this log, so solve for it and keep the
                    # claim for `_flash_check`, which compares it with the event.
                    total = ray_mul(self._a_total(asset), exp_liq)
                    self._flash_claims.setdefault((row[BLOCK], row[TXI]), []).append((asset, exp_liq, liq_index, total, row))
                    flash_ok = True
                if not flash_ok:
                    rep.counts["index_mismatches"] += 1
                    self._keep(rep.index_mismatches, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset],
                                                      "liquidity_index": (str(exp_liq), str(liq_index)),
                                                      "variable_index": (str(exp_var), str(var_index)),
                                                      "seconds": now - r.last_update_timestamp})
                    rep.by_kind["index mismatch"] += 1
        r.current_liquidity_rate, r.current_stable_borrow_rate, r.current_variable_borrow_rate = liq_rate, stable_rate, var_rate
        r.liquidity_index, r.variable_borrow_index, r.last_update_timestamp = liq_index, var_index, now
        self.v_total_at_update[asset] = self.scaled_v_total.get(asset, 0)
        self.seen_update[asset] = True

    def _a_total(self, asset: str) -> int:
        if asset == self.steth:
            return sum(self.steth_internal.values()) * self.steth_index // RAY
        return self.scaled_a_total.get(asset, 0)

    def check_flash_claims(self, tx_rows: List[tuple]) -> None:
        """Settle the liquidity-index jumps of one transaction against its
        FlashLoan events: the jump must equal the premium's cumulation,
        index x (1 + premium / total liquidity), to the ray."""
        key = (tx_rows[0][BLOCK], tx_rows[0][TXI]) if tx_rows else None
        claims = self._flash_claims.pop(key, None) if key else None
        if not claims:
            return
        premiums: Dict[str, List[int]] = {}
        for row in tx_rows:
            if row[ADDR] == self.pool_address and row[T0] == T_FLASH:
                premiums.setdefault(_a(row[T3]), []).append(_w(row[DATA], 1))
        for asset, exp_liq, liq_index, total, row in claims:
            ok = False
            for i, prem in enumerate(premiums.get(asset, [])):
                if total > 0 and ray_mul(ray_div(wad_to_ray(prem), wad_to_ray(total)) + RAY, exp_liq) == liq_index:
                    premiums[asset].pop(i)
                    ok = True
                    break
            if ok:
                self.report.by_kind["flash-loan index step"] += 1
            elif asset == self.steth and any(p for p in premiums.get(asset, [])):
                # the rebasing aToken's total supply depends on the stETH share rate at this block, which the
                # logs give only at Lido's daily reports; the step is there, its size cannot be checked to the ray
                self.report.index_skipped["flash-loan step on the rebasing reserve"] += 1
            else:
                self.report.counts["index_mismatches"] += 1
                self._keep(self.report.index_mismatches, {"block": row[BLOCK], "tx": row[TX], "asset": self.symbol[asset],
                                                          "liquidity_index": (str(exp_liq), str(liq_index)), "variable_index": None,
                                                          "note": "liquidity index above its projection with no matching flash-loan premium"})
                self.report.by_kind["index mismatch"] += 1

    # ---- the configurator -------------------------------------------------------------------
    def _config(self, asset: Optional[str]) -> Optional[ReserveConfig]:
        """The reserve's configuration. The pool keeps it apart from the
        reserve's data, and on mainnet twelve of the first twenty reserves were
        configured (block 11,362,828) before they were initialised, so it is
        created on the first event that names the asset."""
        if asset is None or asset not in self.meta:
            return None
        c = self.configs.get(asset)
        if c is None:
            c = self.configs[asset] = ReserveConfig(int(self.meta[asset].decimals), 0, 0, 0, 0, borrowing_enabled=False, stable_borrowing_enabled=False)
        return c

    def _configurator(self, row) -> None:
        t0 = row[T0]
        asset = _a(row[T1]) if row[T1] else None
        c = self._config(asset)
        if c is None:
            return
        if t0 == T_INIT:
            if asset not in self.pool.reserves:
                self.pool.init_reserve(asset, c, RateStrategy(0, 0, 0, 0, 0, 0), now=0)
                self.seen_update[asset] = True          # born inside the stream: its indices start at one ray
            return
        d = row[DATA]
        if t0 == T_COLLCFG:
            c.ltv_bps, c.liquidation_threshold_bps, c.liquidation_bonus_bps = _w(d, 0), _w(d, 1), _w(d, 2)
        elif t0 == T_RF:
            c.reserve_factor_bps = _w(d, 0)
        elif t0 == T_BORROW_ON:
            c.borrowing_enabled, c.stable_borrowing_enabled = True, bool(_w(d, 0))
        elif t0 == T_BORROW_OFF:
            c.borrowing_enabled = False
        elif t0 == T_STABLE_ON:
            c.stable_borrowing_enabled = True
        elif t0 == T_STABLE_OFF:
            c.stable_borrowing_enabled = False
        elif t0 == T_FROZEN:
            c.frozen = True
        elif t0 == T_UNFROZEN:
            c.frozen = False
        elif t0 == T_ACTIVATED:
            c.active = True
        elif t0 == T_DEACTIVATED:
            c.active = False

    # ---- liquidations -------------------------------------------------------------------------
    def liquidation_boundary(self, tx_rows: List[tuple], j: int) -> int:
        """Index in `tx_rows` of the first log that the liquidation ending at
        `tx_rows[j]` produced. The state before that log is the state
        `liquidationCall` validated against.

        A liquidation's logs form one run just before its `LiquidationCall`
        event: the debt and collateral reserves' token events, their
        `ReserveDataUpdated`, the collateral flag changes, the two underlying
        transfers and, for a token that logs its allowance on `transferFrom`,
        the `Approval` towards the pool. The run ends at any other log, in
        particular at the event that closes the previous pool action."""
        row = tx_rows[j]
        coll, debt = _a(row[T1]), _a(row[T2])
        tokens = {a for a, (asset, _) in self.token.items() if asset in (coll, debt)}
        a_tokens = {"0x" + self.a_token[x][2:].rjust(64, "0") for x in (coll, debt) if x in self.a_token}
        pool_topic = "0x" + self.pool_address[2:].rjust(64, "0")
        i = j
        while i > 0:
            g = tx_rows[i - 1]
            if g[ADDR] in tokens:
                pass
            elif g[ADDR] == self.pool_address and (
                    (g[T0] == T_RDU and _a(g[T1]) in (coll, debt)) or (g[T0] in (T_COLL_ON, T_COLL_OFF) and _a(g[T1]) == coll)):
                pass
            elif g[T0] == T_TRANSFER and (g[T1] in a_tokens or g[T2] in a_tokens) and g[ADDR] not in self.token and g[ADDR] != self.pool_address:
                pass
            elif g[T0] == T_APPROVAL and g[ADDR] in (coll, debt) and g[T2] == pool_topic:
                pass
            else:
                break
            i -= 1
        return i

    def position_assets(self, user: str, first: Tuple[str, ...] = ()) -> List[str]:
        """`first`, then every other reserve the user posts as collateral or owes: the assets whose prices the
        contract reads for this user."""
        p = self.pool
        flags = p.using_as_collateral.get(user, {})
        out = [a for a in first]
        for asset, r in p.reserves.items():
            if asset in out:
                continue
            if (flags.get(asset) and r.scaled_atoken.get(user, 0) > 0) or r.scaled_variable_debt.get(user, 0) > 0 \
                    or (user in r.stable_debt and r.stable_debt[user].principal > 0):
                out.append(asset)
        return out

    def check_liquidation(self, row) -> LiquidationRecord:
        """Check one `LiquidationCall` against the engine. Call it at the state
        before the liquidation's own logs (see `liquidation_boundary`).

        The oracle read one aggregator per feed, and for a feed with several
        live aggregators the logs do not say which. A choice of one aggregator
        per feed is a possible oracle state; every asset is priced under the
        same choice, so two assets that share a feed (ETH/USD under every
        dollar adapter) never disagree about it. The record holds two verdicts:

          first_choice_ok   under the choice the reconstruction makes on its
                            own (the timeline's aggregator, else the newest
                            grant), with no search. This is the strict check.
          ok                under some choice. The feeds of the liquidated
                            pair are searched first, with the other assets as
                            first chosen; if the engine then still finds the
                            user healthy, the feeds of the user's other assets
                            are set to the aggregators least favourable to
                            the user and, within rounding of a health factor
                            of one, tried in every combination.
                            `eligible_under` says which.
        Under any choice the whole of `validate_liquidation` must pass and
        both amounts must equal the event's."""
        d = row[DATA]
        coll, debt, user = _a(row[T1]), _a(row[T2]), _a(row[T3])
        cover, seized, liquidator, receive = _w(d, 0), _w(d, 1), _a(d[2 + 128: 2 + 192]), bool(_w(d, 3))
        rec = LiquidationRecord(row[BLOCK], row[TS], row[TX], row[LI], user, self.symbol.get(coll, coll), self.symbol.get(debt, debt),
                                cover, seized, liquidator, receive)
        p = self.pool
        if coll not in p.reserves or debt not in p.reserves:
            rec.status, rec.note = "unsupported", "reserve not initialised"
            return rec
        flags = p.using_as_collateral.get(user, {})
        # An unsupported reserve's balances are tracked with arithmetic that is not its own, so a tracked zero proves
        # nothing. The collateral flag is the contract's own word that the user still holds it.
        held = [a for a, r in p.reserves.items() if a in self.unsupported and (
            flags.get(a) or r.scaled_atoken.get(user, 0) > 0 or r.scaled_variable_debt.get(user, 0) > 0 or user in r.stable_debt)]
        if coll in self.unsupported or debt in self.unsupported or held:
            rec.status, rec.note = "unsupported", "rebasing reserve with its own token arithmetic: " + ", ".join(
                sorted({self.symbol[a] for a in held + [x for x in (coll, debt) if x in self.unsupported]}))
            return rec
        p.now = row[TS]
        self.oracle.block = row[BLOCK]
        self.prepare_user(user)
        rec.collaterals = tuple(sorted(self.symbol[a] for a, r in p.reserves.items() if flags.get(a) and r.scaled_atoken.get(user, 0) > 0))
        rec.debts = tuple(sorted(self.symbol[a] for a, on in p.borrowing.get(user, {}).items() if on))
        assets = self.position_assets(user, first=(coll, debt) if coll != debt else (coll,))
        cands = {a: self.oracle.candidates(a) for a in assets}
        missing = [a for a in assets if not cands[a]]
        if missing:
            rec.status, rec.note = "no_price", "no oracle price in the logs for " + ", ".join(sorted(self.symbol[a] for a in missing))
            return rec
        # A reserve flagged as collateral with nothing in it: the contract reads its price and multiplies it by a
        # zero balance, so any number serves. It stays out of the search.
        for a in p.reserves:
            if flags.get(a) and a not in cands:
                idle = self.oracle.candidates(a)
                p.prices[a] = idle[0][0] if idle else 0
        # the live aggregators of every feed these prices are read from, the reconstruction's own choice first
        options: Dict[str, List[str]] = {}
        pair_readers: List[str] = []
        for a in assets:
            for _, origin in cands[a]:
                for reader, agg in origin:
                    lst = options.setdefault(reader, [])
                    if agg not in lst:
                        lst.append(agg)
                    if a in (coll, debt) and reader not in pair_readers:
                        pair_readers.append(reader)
        other_readers = [r for r in options if r not in pair_readers]

        def judge(choice: Dict[str, str]) -> dict:
            for a in assets:
                p.prices[a] = next(pr for pr, origin in cands[a] if all(choice[r] == g for r, g in origin))
            return dict(self._preview(coll, debt, user, cover, seized), choice=choice)

        import itertools
        first = {r: opts[0] for r, opts in options.items()}
        res0 = judge(first)
        rec.first_choice_ok = bool(res0["eligible"] and res0["amount_match"])
        # 1. every joint choice on the feeds of the liquidated pair, the other assets as first chosen
        matching: List[dict] = []
        tried = 0
        for combo in itertools.islice(itertools.product(*[options[r] for r in pair_readers]), ASSIGNMENT_CAP):
            choice = dict(first, **dict(zip(pair_readers, combo)))
            res = res0 if choice == first else judge(choice)
            tried += 1
            if res["amount_match"]:
                matching.append(res)
        rec.assignments, rec.matching = tried, len(matching)
        rec.eligibility_differs = len({m["eligible"] for m in matching}) > 1
        # a feed with several live aggregators: if every choice that reproduces the amounts reads it from the same one,
        # that one was in use
        for r in pair_readers:
            if len(options[r]) > 1 and matching:
                used = {m["choice"][r] for m in matching}
                if len(used) == 1:
                    self.report.feed_evidence.setdefault(r, []).append((row[BLOCK], next(iter(used))))
        # 2. the verdict
        full = [m for m in matching if m["eligible"]]
        best, under = res0, ""
        if rec.first_choice_ok:
            under = "first choice"
        elif full:
            best, under = full[0], "liquidated pair"
        elif matching:
            best = matching[0]
            # 3. the engine reproduces the amounts and finds the user healthy: the feeds of the user's other assets.
            #    The amounts do not depend on them, only the health factor does, and it falls with a collateral
            #    price and rises with a debt price. So a feed that prices one other asset, held in one role, is first
            #    set to the aggregator least favourable to the user. Feeds that several assets share are tried in
            #    every combination.
            #    The contract truncates the user's average liquidation threshold to a whole basis point, so near a
            #    health factor of one a slightly higher collateral price can give a slightly lower health factor.
            #    The least favourable choice therefore settles the question only when it leaves the health factor
            #    above one by more than that truncation can move it. Below that margin every combination is tried.
            if any(len(options[r]) > 1 for r in other_readers):
                free = set(other_readers)
                borrows = p.borrowing.get(user, {})
                readers_of = {a: {r for _, origin in cands[a] for r, _ in origin} & free for a in assets if a not in (coll, debt)}
                shared = Counter(r for rs in readers_of.values() for r in rs)
                lone = {}                                            # asset -> True for a collateral, False for a debt
                for a, rs in readers_of.items():
                    is_coll = bool(flags.get(a) and p.reserves[a].scaled_atoken.get(user, 0) > 0)
                    if rs and all(shared[r] == 1 for r in rs) and is_coll != bool(borrows.get(a)):
                        lone[a] = is_coll
                rest = [r for r in other_readers if len(options[r]) > 1 and not any(r in readers_of[a] for a in lone)]
                budget = ASSIGNMENT_CAP
                lowest = None
                for m in matching:
                    for combo in itertools.product(*[options[r] for r in rest]):
                        if budget == 0 or under:
                            break
                        budget -= 1
                        choice = dict(m["choice"], **dict(zip(rest, combo)))
                        for a, is_coll in lone.items():
                            fits = [(pr, origin) for pr, origin in cands[a] if all(choice[r] == g for r, g in origin if r not in readers_of[a])]
                            _, origin = (min if is_coll else max)(fits, key=lambda c: c[0])
                            choice.update((r, g) for r, g in origin if r in readers_of[a])
                        res = judge(choice)
                        lowest = res["hf"] if lowest is None else min(lowest, res["hf"])
                        if res["eligible"] and res["amount_match"]:
                            best, under = res, "other assets"
                thresholds = [p.reserves[a].config.liquidation_threshold_bps for a in assets
                              if flags.get(a) and p.reserves[a].config.liquidation_threshold_bps > 0]
                margin = HEALTH_FACTOR_LIQUIDATION_THRESHOLD * 2 // min(thresholds) if thresholds else 0
                if not under and lone and lowest is not None and lowest < HEALTH_FACTOR_LIQUIDATION_THRESHOLD + margin:
                    several = [r for r in other_readers if len(options[r]) > 1]
                    for m in matching:
                        for combo in itertools.product(*[options[r] for r in several]):
                            if budget == 0 or under:
                                break
                            budget -= 1
                            res = judge(dict(m["choice"], **dict(zip(several, combo))))
                            if res["eligible"] and res["amount_match"]:
                                best, under = res, "other assets"
                if not under and budget == 0:
                    rec.note = "the search over the other assets' aggregators stopped at its cap; "
        judge(best["choice"])                                    # leave the engine's prices at the choice reported
        rec.health_factor = best["hf"] / 10**18 if best["hf"] != UINT256_MAX else float("inf")
        rec.eligible, rec.close_factor_ok, rec.amount_match = best["eligible"], best["close_factor_ok"], best["amount_match"]
        rec.expected_collateral, rec.expected_debt, rec.capped = best["max_coll"], best["actual"], best["capped"]
        rec.note += best["err"] or ""
        rec.eligible_under = under
        chosen = best["choice"]
        rec.price_origin = "/".join(
            ",".join(g for r, g in next(o for _, o in cands[a] if all(chosen[r] == g for r, g in o))) or "fixed" for a in (coll, debt))
        rec.adapter = ",".join(self.symbol[a] for a in dict.fromkeys((coll, debt)) if self.oracle.sources.get(a) in self.oracle.adapters)
        return rec

    def _preview(self, coll: str, debt: str, user: str, cover: int, seized: int) -> dict:
        """The engine's verdict on one liquidation at the current prices. The
        amounts are computed whether or not the engine finds the user
        liquidatable, so a failed check says which of the two went wrong."""
        p = self.pool
        err, hf, stable, variable = p.validate_liquidation(coll, debt, user)
        owed = stable + variable
        user_coll = p.reserves[coll].atoken_balance(user, p.now)
        max_debt = percent_mul(owed, LIQUIDATION_CLOSE_FACTOR_PERCENT)
        actual = max_coll = None
        # The event carries the debt after the contract's adjustments, so the caller may have asked for more. The
        # engine is run on the event's amount and on "as much as allowed"; the first is reported unless only
        # the second reproduces the event.
        for cand in (cover, UINT256_MAX):
            act = max_debt if cand > max_debt else cand
            coll_out, needed = p.available_collateral_to_liquidate(coll, debt, act, user_coll)
            if needed < act:
                act = needed
            if actual is None or (act == cover and coll_out == seized):
                actual, max_coll = act, coll_out
            if actual == cover and max_coll == seized:
                break
        return {"err": err, "hf": hf, "actual": actual, "max_coll": max_coll,
                "eligible": hf < HEALTH_FACTOR_LIQUIDATION_THRESHOLD and err is None,
                "close_factor_ok": cover <= max_debt,
                "amount_match": max_coll == seized and actual == cover,
                "capped": max_coll == user_coll}


def replay(rows: Iterable[tuple], state: AaveChainState, on_block_time: Optional[Callable[[int, AaveChainState], None]] = None) -> ChainReport:
    """Feed logs (tuples of `aws_logs.iter_rows`, in chain order) through
    `state`, checking each liquidation at the state before its own logs.
    `on_block_time(timestamp, state)` is called before the first log of each
    new block, which is where daily snapshots hook in."""
    tx: List[tuple] = []
    key = None
    last_block = None

    def flush() -> None:
        if not tx:
            return
        liqs = [j for j, g in enumerate(tx) if g[ADDR] == state.pool_address and g[T0] == T_LIQ]
        at: Dict[int, List[int]] = {}
        for j in liqs:
            at.setdefault(state.liquidation_boundary(tx, j), []).append(j)
        for i, g in enumerate(tx):
            for j in at.get(i, ()):
                state.report.liquidations.append(state.check_liquidation(tx[j]))
            state.apply(g)
        state.check_flash_claims(tx)

    for row in rows:
        k = (row[BLOCK], row[TXI])
        if k != key:
            flush()
            tx = []
            key = k
            if on_block_time is not None and row[BLOCK] != last_block:
                on_block_time(row[TS], state)
            last_block = row[BLOCK]
        tx.append(row)
    flush()
    return state.report
