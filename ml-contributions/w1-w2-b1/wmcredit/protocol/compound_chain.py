"""Compound v2 on real mainnet logs: rebuild every market's state from the
chain and check the exact engine (`compound_v2.py`) against it.

Like `aave_chain.py`, this does not feed actions through the engine. Each
market's state is taken from what the cToken and the Comptroller log:

  balances        cToken `Transfer` events (mint, redeem, transfer and seize
                  all emit one), so each account's cTokens are exact
  borrows         `Borrow` and `RepayBorrow` carry the account's new borrow
                  balance; with the borrow index of that block this is the
                  account's snapshot
  totals          `AccrueInterest` (borrow index, total borrows and, for
                  cTokens deployed after 2019-10, cash), `Mint`, `Redeem`,
                  `ReservesAdded`, `ReservesReduced`, `NewReserveFactor`
  membership and  the Comptroller's `MarketEntered`, `MarketExited`,
  risk parameters `NewCollateralFactor`, `NewCloseFactor`,
                  `NewLiquidationIncentive`
  rate models     `NewMarketInterestRateModel` for the address, and the
                  model's own `NewInterestParams` for its per-block constants

The state lives in a `CompoundV2`, so the engine's own code computes every
number. The checks:

  accrual       every `AccrueInterest`: total borrows grow by the interest
                accumulated, and the interest and the new borrow index come
                from one integer rate per block. Where the market's rate
                model is known, the engine's model must give that rate.
  exchange rate every `Mint` and `Redeem`: the tokens follow from the amount
                at the engine's stored exchange rate, to the unit
  borrow        every `Borrow` and `RepayBorrow`: the account's new balance
  balance       equals the engine's stored balance plus or minus the amount
  liquidations  every `LiquidateBorrow`: the repay respects the close factor,
                the seized tokens equal `liquidateCalculateSeizeTokens`, and
                the borrower had a shortfall. These three need oracle
                prices; a liquidation whose prices are not in the logs is
                reported as such and still checked for its token split.

Nothing here is a new claim. It is a validation harness for W1.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..data.abi import topic0
from .compound_v2 import BorrowSnapshot, CompoundV2, CToken, FixedRateModel, JumpRateModel, WhitePaperModel, WhitePaperModel2019
from .fixedpoint import EXP_SCALE, div_uint_by_exp, exp_mul, mul_scalar_truncate, mul_scalar_truncate_add

T_ACCRUE4 = topic0("AccrueInterest(uint256,uint256,uint256,uint256)")
T_ACCRUE3 = topic0("AccrueInterest(uint256,uint256,uint256)")
T_MINT = topic0("Mint(address,uint256,uint256)")
T_REDEEM = topic0("Redeem(address,uint256,uint256)")
T_BORROW = topic0("Borrow(address,uint256,uint256,uint256)")
T_REPAY = topic0("RepayBorrow(address,address,uint256,uint256,uint256)")
T_LIQ = topic0("LiquidateBorrow(address,address,uint256,address,uint256)")
T_TRANSFER = topic0("Transfer(address,address,uint256)")
T_RES_ADD = topic0("ReservesAdded(address,uint256,uint256)")
T_RES_RED = topic0("ReservesReduced(address,uint256,uint256)")
T_NEW_RF = topic0("NewReserveFactor(uint256,uint256)")
T_NEW_IRM = topic0("NewMarketInterestRateModel(address,address)")
T_NEW_IMPL = topic0("NewImplementation(address,address)")
T_LISTED = topic0("MarketListed(address)")
T_ENTER = topic0("MarketEntered(address,address)")
T_EXIT = topic0("MarketExited(address,address)")
T_CF = topic0("NewCollateralFactor(address,uint256,uint256)")
T_CLOSE = topic0("NewCloseFactor(uint256,uint256)")
T_INCENTIVE = topic0("NewLiquidationIncentive(uint256,uint256)")
T_ORACLE = topic0("NewPriceOracle(address,address)")
T_PAUSED = topic0("ActionPaused(address,string,bool)")
T_PARAMS4 = topic0("NewInterestParams(uint256,uint256,uint256,uint256)")
T_PARAMS2 = topic0("NewInterestParams(uint256,uint256)")

BLOCK, TS, TXI, LI, TX, ADDR, T0, T1, T2, T3, DATA, WHY = range(12)
PROTOCOL_SEIZE_SHARE = 28 * 10**15         # 2.8%, the share of a seizure that newer cTokens add to reserves


def _w(data: str, k: int) -> int:
    return int(data[2 + 64 * k: 66 + 64 * k], 16)


def _a(word: str) -> str:
    return "0x" + word[-40:]


def _wa(data: str, k: int) -> str:
    return "0x" + data[2 + 64 * k + 24: 66 + 64 * k]


class _JumpEither:
    """A jump-rate model whose `NewInterestParams` has two possible readings.
    Both are kept until an accrual separates them; from then on only the
    confirmed one is used, and the check is as strict as for any model."""

    def __init__(self, readings: Dict[str, JumpRateModel]):
        self.readings = dict(readings)
        self.layout: Optional[str] = None

    def borrow_rate(self, cash: int, borrows: int, reserves: int) -> int:
        return next(iter(self.readings.values())).borrow_rate(cash, borrows, reserves)

    def settle(self, cash: int, borrows: int, reserves: int, chain_rate: int) -> int:
        """The model's rate, dropping any reading the chain's rate rules out."""
        rates = {k: m.borrow_rate(cash, borrows, reserves) for k, m in self.readings.items()}
        right = [k for k, r in rates.items() if r == chain_rate]
        if len(self.readings) > 1 and len(right) == 1:
            self.readings = {right[0]: self.readings[right[0]]}
            self.layout = right[0]
        return rates[right[0]] if right else next(iter(rates.values()))


@dataclass
class CompoundLiquidation:
    block: int
    timestamp: int
    tx: str
    log_index: int
    borrower: str
    liquidator: str
    borrowed: str
    collateral: str
    repay_amount: int
    seize_tokens: int
    close_factor_ok: Optional[bool] = None
    seize_match: Optional[bool] = None
    eligible: Optional[bool] = None
    expected_seize: Optional[int] = None
    shortfall: Optional[int] = None
    protocol_share: Optional[int] = None         # mantissa implied by the two seize transfers, 0 when there is one
    rounding: str = ""                            # Comptroller arithmetic that fits the seizure and shows a shortfall: "truncate", "half-up" or both
    eligible_by: str = ""                         # "shortfall", or "deprecated market" when only that rule allows the liquidation
    close_factor_rule: str = ""                   # "close factor", or "deprecated market" when the repayment is only within the whole balance
    status: str = "checked"                       # checked | no_price
    note: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.eligible and self.close_factor_ok and self.seize_match)


@dataclass
class CompoundReport:
    logs: int = 0
    by_kind: Counter = field(default_factory=Counter)
    accrual_checks: int = 0
    accrual_mismatch_count: int = 0
    accrual_mismatches: List[dict] = field(default_factory=list)
    model_checks: Counter = field(default_factory=Counter)             # per model address: checked
    model_mismatch_count: Counter = field(default_factory=Counter)
    model_mismatches: List[dict] = field(default_factory=list)
    model_unknown: Counter = field(default_factory=Counter)
    exchange_checks: int = 0
    exchange_mismatches: List[dict] = field(default_factory=list)
    exchange_mismatch_count: int = 0
    borrow_checks: int = 0
    borrow_mismatches: List[dict] = field(default_factory=list)
    borrow_mismatch_count: int = 0
    balance_errors: List[dict] = field(default_factory=list)
    balance_error_count: int = 0
    direct_transfers: Counter = field(default_factory=Counter)        # market -> underlying sent to the cToken outside any action
    cash_resyncs: Counter = field(default_factory=Counter)            # market -> accruals whose logged cash differs from the tracked one
    initial_rate_corrections: Dict[str, Tuple[str, str]] = field(default_factory=dict)   # market -> (address book, chain)
    liquidations: List[CompoundLiquidation] = field(default_factory=list)
    first_block: Optional[int] = None
    last_block: Optional[int] = None

    def summary(self) -> dict:
        L = self.liquidations
        chk = [l for l in L if l.status == "checked"]
        n = len(chk)
        return {"logs": self.logs, "first_block": self.first_block, "last_block": self.last_block,
                "accrual_checks": self.accrual_checks, "accrual_mismatches": self.accrual_mismatch_count,
                "model_checks": int(sum(self.model_checks.values())), "model_mismatches": int(sum(self.model_mismatch_count.values())),
                "accruals_without_known_model": int(sum(self.model_unknown.values())),
                "exchange_checks": self.exchange_checks, "exchange_mismatches": self.exchange_mismatch_count,
                "borrow_checks": self.borrow_checks, "borrow_mismatches": self.borrow_mismatch_count,
                "balance_errors": self.balance_error_count, "direct_transfers": int(sum(self.direct_transfers.values())),
                "liquidations": len(L), "checked": n, "no_price": sum(l.status == "no_price" for l in L),
                "eligible": sum(bool(l.eligible) for l in chk), "close_factor_ok": sum(bool(l.close_factor_ok) for l in chk),
                "eligible_by": dict(Counter(l.eligible_by for l in chk if l.eligible)),
                "close_factor_rule": dict(Counter(l.close_factor_rule for l in chk if l.close_factor_ok)),
                "cash_resyncs": int(sum(self.cash_resyncs.values())),
                "seize_match": sum(bool(l.seize_match) for l in chk), "all_ok": sum(l.ok for l in chk),
                "match_rate": (sum(l.ok for l in chk) / n) if n else None, "by_kind": dict(self.by_kind)}


class CompoundChainState:
    """Compound v2 as the logs describe it, held in a `CompoundV2`.

    ctokens   symbol -> {address, decimals, initial_exchange_rate}
    models    rate-model address -> engine model, for models whose constants
              are known without an event (the 2019 white-paper models, from
              the address book). Models that log `NewInterestParams` are
              added as their events arrive.
    oracle    an object with `on_log(row)` and `price(symbol)` returning the
              `getUnderlyingPrice` mantissa or None; None disables the price
              checks
    """

    def __init__(self, ctokens: Dict[str, dict], comptroller: str, models: Optional[Dict[str, object]] = None, oracle=None,
                 max_kept: int = 200):
        self.comp = CompoundV2()
        self.comptroller = comptroller.lower()
        self.meta = {c["address"].lower(): dict(c, symbol=s) for s, c in ctokens.items()}
        self.symbol = {a: m["symbol"] for a, m in self.meta.items()}
        self.models: Dict[str, object] = {k.lower(): v for k, v in (models or {}).items()}
        self.model_of: Dict[str, Optional[str]] = {}            # symbol -> rate-model address in use
        self.oracle = oracle
        self.oracle_address: Optional[str] = None
        self.report = CompoundReport()
        self.max_kept = max_kept
        self.has_cash: Dict[str, bool] = {}                     # symbol -> the cToken logs cashPrior
        self.implementation: Dict[str, str] = {}
        self.comptroller_impl: Optional[str] = None
        # per collateral market: seizures with and without a protocol share, and the blocks that bracket the switch
        self.seize_share: Dict[str, dict] = {}
        self.implementation_history: Dict[str, List[Tuple[int, str]]] = {}
        self.model_history: Dict[str, List[Tuple[int, str]]] = {}
        self.model_params: Dict[str, List[Tuple[int, tuple]]] = {}   # rate model -> every NewInterestParams it logged
        self.action_hooks: List[Callable] = []
        self._pending_protocol_seize = None
        self.underlying = {a: (m.get("underlying") or "").lower() for a, m in self.meta.items()}
        self.model_layout: Dict[str, str] = {}                  # rate model -> which reading of NewInterestParams the chain confirmed
        # underlying already moved by a Transfer log and not yet named by the action event that follows it
        self._in: Dict[str, int] = {}
        self._out: Dict[str, int] = {}
        self._cash_known: Dict[str, bool] = {}
        self._accrued: Dict[str, bool] = {}                     # markets whose first AccrueInterest has been seen

    # ---- helpers ---------------------------------------------------------------------------
    def _keep(self, lst: list, item: dict) -> None:
        if len(lst) < self.max_kept:
            lst.append(item)

    def market(self, address: str) -> Optional[CToken]:
        sym = self.symbol.get(address)
        if sym is None:
            return None
        m = self.comp.markets.get(sym)
        if m is None:
            meta = self.meta[address]
            m = CToken(sym, int(meta["decimals"]), None, int(meta["initial_exchange_rate"]), 0, 0)
            m.listed = False
            self.comp.markets[sym] = m
        return m

    # ---- applying one log ------------------------------------------------------------------
    def apply(self, row) -> None:
        rep = self.report
        rep.logs += 1
        if rep.first_block is None:
            rep.first_block = row[BLOCK]
        rep.last_block = row[BLOCK]
        addr, t0 = row[ADDR], row[T0]
        if addr in self.symbol:
            self._ctoken(row)
        elif addr == self.comptroller:
            self._comptroller(row)
        elif t0 == T_PARAMS4:
            d = row[DATA]
            w = [_w(d, k) for k in range(4)]
            self.model_params.setdefault(addr, []).append((row[BLOCK], tuple(w)))
            # Two contracts log four words under this signature. JumpRateModel from 2020 on logs (base, multiplier,
            # jump multiplier, kink), all per block. The first JumpRateModel (2019-11) logs (base, multiplier, kink,
            # jump), where jump is a plain multiple of the multiplier. The event cannot tell them apart, so both
            # readings are kept until an accrual does (`_check_accrual`).
            self.models[addr] = _JumpEither({"per-block jump multiplier": JumpRateModel(w[0], w[1], w[2], w[3]),
                                             "jump as a multiple (2019)": JumpRateModel(w[0], w[1], w[1] * w[3], w[2])})
        elif t0 == T_PARAMS2:
            d = row[DATA]
            self.models[addr] = WhitePaperModel(_w(d, 0), _w(d, 1))
            self.model_params.setdefault(addr, []).append((row[BLOCK], (_w(d, 0), _w(d, 1))))
        elif t0 == T_TRANSFER and row[T2] is not None and len(row[DATA]) >= 66:
            # the underlying token moving in or out of a cToken: this is the cash, donations included
            # A cToken that logs `cashPrior` in AccrueInterest is not tracked this way: the event is exact, and
            # cDAI kept its cash in Maker's savings contract for a time, so its token balance was not its cash.
            src, dst = _a(row[T1]), _a(row[T2])
            if self.underlying.get(dst) == addr and not self.has_cash.get(self.symbol[dst]):
                m = self.market(dst)
                v = _w(row[DATA], 0)
                m.cash += v
                self._in[m.symbol] = self._in.get(m.symbol, 0) + v
            if self.underlying.get(src) == addr and not self.has_cash.get(self.symbol[src]):
                m = self.market(src)
                v = _w(row[DATA], 0)
                m.cash -= v
                self._out[m.symbol] = self._out.get(m.symbol, 0) + v
        if self.oracle is not None:
            self.oracle.on_log(row)

    def _cash_in(self, m: CToken, amount: int) -> bool:
        """Account for `amount` of underlying entering with an action. True
        when its Transfer log was already applied, so `m.cash` holds it."""
        if self._in.get(m.symbol, 0) >= amount and amount:
            self._in[m.symbol] -= amount
            return True
        m.cash += amount
        return False

    def _cash_out(self, m: CToken, amount: int) -> bool:
        if self._out.get(m.symbol, 0) >= amount and amount:
            self._out[m.symbol] -= amount
            return True
        m.cash -= amount
        return False

    def end_of_transaction(self) -> None:
        """Underlying that reached a cToken with no action event is a direct
        transfer. It is cash all the same, and already counted."""
        for sym, v in self._in.items():
            if v:
                self.report.direct_transfers[sym] += 1
        for sym, v in self._out.items():
            if v:
                self.report.by_kind["underlying left a cToken with no action event"] += 1
        self._in, self._out = {}, {}

    def _comptroller(self, row) -> None:
        c, t0, d = self.comp, row[T0], row[DATA]
        if t0 == T_ENTER:
            sym, user = self.symbol.get(_wa(d, 0)), _wa(d, 1)
            if sym:
                lst = c.account_assets.setdefault(user, [])
                if sym not in lst:
                    lst.append(sym)
        elif t0 == T_EXIT:
            sym, user = self.symbol.get(_wa(d, 0)), _wa(d, 1)
            if sym and sym in c.account_assets.get(user, []):
                c.account_assets[user].remove(sym)
        elif t0 == T_LISTED:
            m = self.market(_wa(d, 0))
            if m is not None:
                m.listed = True
        elif t0 == T_CF:
            m = self.market(_wa(d, 0))
            if m is not None:
                m.collateral_factor = _w(d, 2)
        elif t0 == T_CLOSE:
            c.close_factor = _w(d, 1)
        elif t0 == T_INCENTIVE:
            c.liquidation_incentive = _w(d, 1)
        elif t0 == T_ORACLE:
            self.oracle_address = _wa(d, 1)
            if self.oracle is not None and hasattr(self.oracle, "set_oracle"):
                self.oracle.set_oracle(self.oracle_address, row[BLOCK])
        elif t0 == T_NEW_IMPL:
            self.comptroller_impl = _wa(d, 1)
        elif t0 == T_PAUSED:
            # ActionPaused(address cToken, string action, bool pauseState): the borrow pause enters isDeprecated
            try:
                off = _w(d, 1)
                ln = int(d[2 + 2 * off: 2 + 2 * off + 64], 16)
                action = bytes.fromhex(d[2 + 2 * off + 64: 2 + 2 * off + 64 + 2 * ln]).decode()
                m = self.market(_wa(d, 0))
                if m is not None and action == "Borrow":
                    m.borrow_guardian_paused = bool(_w(d, 2))
            except (ValueError, UnicodeDecodeError):
                pass

    def _ctoken(self, row) -> None:
        m = self.market(row[ADDR])
        sym, t0, d, rep = m.symbol, row[T0], row[DATA], self.report
        blk = row[BLOCK]
        if t0 == T_ACCRUE4 or t0 == T_ACCRUE3:
            if t0 == T_ACCRUE4:
                cash, interest, index, borrows = (_w(d, k) for k in range(4))
                self.has_cash[sym] = True
            else:
                interest, index, borrows = (_w(d, k) for k in range(3))
                cash = m.cash
            self._check_accrual(m, row, cash, interest, index, borrows)
            m.total_reserves = mul_scalar_truncate_add(m.reserve_factor, interest, m.total_reserves)
            m.borrow_index, m.total_borrows, m.accrual_block = index, borrows, blk
            if t0 == T_ACCRUE4:
                # The logged cash is taken as it is. Where it differs from the cash carried forward from the last
                # accrual by this market's own events, the difference is counted: it is cash that moved with no
                # cToken event (interest cDAI earned in Maker's savings contract, or a direct transfer).
                if self._cash_known.get(sym) and m.cash != cash:
                    rep.cash_resyncs[sym] += 1
                m.cash = cash
                self._cash_known[sym] = True
            rep.by_kind["accrue"] += 1
        elif t0 == T_MINT:
            amount, tokens = _w(d, 1), _w(d, 2)
            self._cash_in(m, amount)
            m.cash -= amount                                  # the exchange rate is the one before the cash arrived
            self._check_exchange(m, row, "mint", amount, tokens)
            m.cash += amount
            m.total_supply += tokens
            rep.by_kind["mint"] += 1
            for hook in self.action_hooks:
                hook("mint", row, self)
        elif t0 == T_REDEEM:
            amount, tokens = _w(d, 1), _w(d, 2)
            self._cash_out(m, amount)
            m.cash += amount                                  # the exchange rate is the one before the cash left
            self._check_exchange(m, row, "redeem", amount, tokens)
            m.cash -= amount
            m.total_supply -= tokens
            rep.by_kind["redeem"] += 1
            for hook in self.action_hooks:
                hook("redeem", row, self)
        elif t0 == T_BORROW:
            user, amount, account, total = _wa(d, 0), _w(d, 1), _w(d, 2), _w(d, 3)
            self._check_borrow(m, row, user, account, m.borrow_balance_stored(user) + amount, total, m.total_borrows + amount)
            m.account_borrows[user] = BorrowSnapshot(account, m.borrow_index)
            m.total_borrows = total
            self._cash_out(m, amount)
            rep.by_kind["borrow"] += 1
            for hook in self.action_hooks:
                hook("borrow", row, self)
        elif t0 == T_REPAY:
            user, amount, account, total = _wa(d, 1), _w(d, 2), _w(d, 3), _w(d, 4)
            self._check_borrow(m, row, user, account, m.borrow_balance_stored(user) - amount, total, m.total_borrows - amount)
            if account == 0:
                m.account_borrows.pop(user, None)
            else:
                m.account_borrows[user] = BorrowSnapshot(account, m.borrow_index)
            m.total_borrows = total
            self._cash_in(m, amount)
            rep.by_kind["repay"] += 1
            for hook in self.action_hooks:
                hook("repay", row, self)
        elif t0 == T_TRANSFER:
            src, dst, amount = _a(row[T1]), _a(row[T2]), _w(d, 0)
            me = row[ADDR]
            if src != me:
                bal = m.account_tokens.get(src, 0)
                if amount > bal:
                    self._keep(rep.balance_errors, {"block": blk, "tx": row[TX], "market": sym, "account": src, "balance": str(bal), "moved": str(amount)})
                    rep.balance_error_count += 1
                    amount_out = bal
                else:
                    amount_out = amount
                if bal - amount_out:
                    m.account_tokens[src] = bal - amount_out
                else:
                    m.account_tokens.pop(src, None)
            if dst != me:
                m.account_tokens[dst] = m.account_tokens.get(dst, 0) + amount
            rep.by_kind["transfer"] += 1
        elif t0 == T_RES_ADD:
            benefactor, amount, new_total = _wa(d, 0), _w(d, 1), _w(d, 2)
            if benefactor == row[ADDR]:
                # the protocol's share of a seizure: tokens leave the supply and their value joins the reserves
                self._pending_protocol_seize = (sym, amount, new_total)
            else:
                self._cash_in(m, amount)
            m.total_reserves = new_total
            rep.by_kind["reserves added"] += 1
        elif t0 == T_RES_RED:
            self._cash_out(m, _w(d, 1))
            m.total_reserves = _w(d, 2)
            rep.by_kind["reserves reduced"] += 1
        elif t0 == T_NEW_RF:
            m.reserve_factor = _w(d, 1)
        elif t0 == T_NEW_IRM:
            self.model_of[sym] = _wa(d, 1)
            m.model = self.models.get(self.model_of[sym])
            self.model_history.setdefault(sym, []).append((blk, self.model_of[sym]))
        elif t0 == T_NEW_IMPL:
            self.implementation[sym] = _wa(d, 1)
            self.implementation_history.setdefault(sym, []).append((blk, _wa(d, 1)))
        elif t0 == T_LIQ:
            rep.by_kind["liquidation"] += 1
            for hook in self.action_hooks:
                hook("liquidation", row, self)

    # ---- checks ------------------------------------------------------------------------------
    def _check_accrual(self, m: CToken, row, cash: int, interest: int, index: int, borrows: int) -> None:
        rep = self.report
        blk = row[BLOCK]
        if not self._accrued.get(m.symbol):
            # The market's first logged accrual: the block of the accrual before it (the deployment) is in no log,
            # so there is nothing to project from. A market borrowed from in its first block reaches here with debt.
            self._accrued[m.symbol] = True
            return
        delta = blk - m.accrual_block
        rep.accrual_checks += 1
        if delta == 0:
            # the 2019 cTokens log an accrual on every call; within one block it must change nothing
            if interest or index != m.borrow_index or borrows != m.total_borrows:
                rep.accrual_mismatch_count += 1
                self._keep(rep.accrual_mismatches, {"block": blk, "tx": row[TX], "market": m.symbol, "blocks": 0,
                                                    "previous": (str(m.total_borrows), str(m.borrow_index)),
                                                    "event": (str(interest), str(index), str(borrows))})
            else:
                rep.by_kind["accrual within the block"] += 1
            return
        ok = borrows == m.total_borrows + interest and delta > 0
        if ok:
            # interest = sif x borrows / 1e18 and index = sif x index / 1e18 + index, with sif = rate x blocks:
            # the index step brackets sif, and one integer rate must satisfy both
            step = index - m.borrow_index
            lo = -(-step * EXP_SCALE // m.borrow_index)       # smallest sif with floor(sif x index / 1e18) >= step
            hi = ((step + 1) * EXP_SCALE - 1) // m.borrow_index
            ok = False
            r = -(-lo // delta)
            while r * delta <= hi:
                sif = r * delta
                if mul_scalar_truncate(sif, m.total_borrows) == interest and mul_scalar_truncate(sif, m.borrow_index) == step:
                    ok = True
                    break
                r += 1
            rate = r if ok else None
        else:
            rate = None
        if not ok:
            self._keep(rep.accrual_mismatches, {"block": blk, "tx": row[TX], "market": m.symbol, "blocks": delta,
                                                "previous": (str(m.total_borrows), str(m.borrow_index)),
                                                "event": (str(interest), str(index), str(borrows))})
            rep.accrual_mismatch_count += 1
            return
        addr = self.model_of.get(m.symbol)
        model = self.models.get(addr) if addr else m.model
        if model is None:
            rep.model_unknown[addr or "unknown model address"] += 1
            return
        if isinstance(model, _JumpEither):
            mine = model.settle(cash, m.total_borrows, m.total_reserves, rate)
            if model.layout and addr not in self.model_layout:
                self.model_layout[addr] = model.layout
        else:
            mine = model.borrow_rate(cash, m.total_borrows, m.total_reserves)
        rep.model_checks[addr] += 1
        if mine != rate:
            rep.model_mismatch_count[addr] += 1
            self._keep(rep.model_mismatches, {"block": blk, "tx": row[TX], "market": m.symbol, "model": addr, "engine_rate": str(mine),
                                              "chain_rate": str(rate), "cash": str(cash), "borrows": str(m.total_borrows),
                                              "reserves": str(m.total_reserves)})

    def _check_exchange(self, m: CToken, row, kind: str, amount: int, tokens: int) -> None:
        rep = self.report
        rep.exchange_checks += 1
        if m.total_supply == 0 and kind == "mint":
            # An empty market mints at its initial rate, 0.02 underlying per cToken: 2 x 10^(underlying decimals + 8).
            # The saved address book lists 2e16 for eight 18-decimal markets where the chain used 2e26.
            canonical = 2 * 10 ** (m.underlying_decimals + 8)
            if m.initial_exchange_rate != canonical and div_uint_by_exp(amount, canonical) == tokens \
                    and div_uint_by_exp(amount, m.initial_exchange_rate) != tokens:
                rep.initial_rate_corrections[m.symbol] = (str(m.initial_exchange_rate), str(canonical))
                m.initial_exchange_rate = canonical
        xr = m.exchange_rate_stored()
        if kind == "mint":
            ok = div_uint_by_exp(amount, xr) == tokens
        else:
            # redeem(tokens) gives amount = xr x tokens; redeemUnderlying(amount) gives tokens = amount / xr
            ok = mul_scalar_truncate(xr, tokens) == amount or div_uint_by_exp(amount, xr) == tokens
        if not ok:
            rep.exchange_mismatch_count += 1
            self._keep(rep.exchange_mismatches, {"block": row[BLOCK], "tx": row[TX], "market": m.symbol, "kind": kind, "amount": str(amount),
                                                 "tokens": str(tokens), "engine_rate": str(xr),
                                                 "state": {"cash": str(m.cash), "borrows": str(m.total_borrows), "reserves": str(m.total_reserves),
                                                           "supply": str(m.total_supply)}})

    def _check_borrow(self, m: CToken, row, user: str, account: int, expected: int, total: int, expected_total: int) -> None:
        rep = self.report
        rep.borrow_checks += 1
        if account != expected or total != expected_total:
            rep.borrow_mismatch_count += 1
            self._keep(rep.borrow_mismatches, {"block": row[BLOCK], "tx": row[TX], "market": m.symbol, "account": user,
                                               "account_borrows": (str(expected), str(account)), "total_borrows": (str(expected_total), str(total))})

    # ---- liquidations -------------------------------------------------------------------------
    def liquidation_boundary(self, tx_rows: List[tuple], j: int) -> int:
        """Index of this liquidation's `RepayBorrow` log: the state before it,
        with both markets' accruals already applied, is the state
        `liquidateBorrowFresh` validated against."""
        row = tx_rows[j]
        borrower, repay = _wa(row[DATA], 1), _w(row[DATA], 2)
        for i in range(j - 1, -1, -1):
            g = tx_rows[i]
            if g[ADDR] == row[ADDR] and g[T0] == T_REPAY and _wa(g[DATA], 1) == borrower and _w(g[DATA], 2) == repay:
                return i
            if g[ADDR] == row[ADDR] and g[T0] == T_LIQ:
                break
        return j

    def check_liquidation(self, tx_rows: List[tuple], j: int) -> CompoundLiquidation:
        row = tx_rows[j]
        d = row[DATA]
        liquidator, borrower, repay, coll_addr, seize = _wa(d, 0), _wa(d, 1), _w(d, 2), _wa(d, 3), _w(d, 4)
        mb = self.market(row[ADDR])
        mc = self.market(coll_addr)
        rec = CompoundLiquidation(row[BLOCK], row[TS], row[TX], row[LI], borrower, liquidator, mb.symbol,
                                  mc.symbol if mc else coll_addr, repay, seize)
        c = self.comp
        if mc is None:
            rec.status, rec.note = "no_price", "collateral is not a listed cToken"
            return rec
        # the split between liquidator and protocol, from the seize transfers of this liquidation
        to_liq = to_proto = 0
        for g in tx_rows[self.liquidation_boundary(tx_rows, j): j]:
            if g[ADDR] == coll_addr and g[T0] == T_TRANSFER and _a(g[T1]) == borrower:
                if _a(g[T2]) == coll_addr:
                    to_proto += _w(g[DATA], 0)
                elif _a(g[T2]) == liquidator:
                    to_liq += _w(g[DATA], 0)
        if to_liq + to_proto == seize and seize:
            rec.protocol_share = to_proto * EXP_SCALE // seize
            sh = self.seize_share.setdefault(mc.symbol, {"without": 0, "with": 0, "with_exact_2_8_percent": 0, "last_block_without": None,
                                                         "first_block_with": None})
            if to_proto:
                # the contract computes protocolSeizeTokens = seizeTokens x share, truncated
                sh["with"] += 1
                sh["with_exact_2_8_percent"] += exp_mul(seize, PROTOCOL_SEIZE_SHARE) == to_proto
                if sh["first_block_with"] is None:
                    sh["first_block_with"] = row[BLOCK]
            elif exp_mul(seize, PROTOCOL_SEIZE_SHARE) > 0:
                # a seizure large enough that a 2.8% share would have shown
                sh["without"] += 1
                sh["last_block_without"] = row[BLOCK]
        # Underlying whose Transfer log came before its action event (this liquidation's repayment) is not
        # yet part of what the contract read as cash when it validated the call.
        held = {}
        for sym, v in list(self._in.items()) + [(k, -x) for k, x in self._out.items()]:
            if v:
                held[sym] = held.get(sym, 0) + v
                c.markets[sym].cash -= v
        try:
            self._judge(rec, mb, mc, borrower, repay, seize)
        finally:
            for sym, v in held.items():
                c.markets[sym].cash += v
        return rec

    def _judge(self, rec: CompoundLiquidation, mb: CToken, mc: CToken, borrower: str, repay: int, seize: int) -> None:
        c = self.comp
        borrow_balance = mb.borrow_balance_stored(borrower)
        # A deprecated market (no collateral factor, borrowing paused, reserve factor of one) may be liquidated
        # with no shortfall and up to the whole balance. Each record says whether it needed that rule.
        rec.close_factor_ok = repay <= mul_scalar_truncate(c.close_factor, borrow_balance)
        rec.close_factor_rule = "close factor"
        if not rec.close_factor_ok and c.is_deprecated(mb) and repay <= borrow_balance:
            rec.close_factor_ok, rec.close_factor_rule = True, "deprecated market"
        pb = self.oracle.price(mb.symbol) if self.oracle is not None else None
        pc = self.oracle.price(mc.symbol) if self.oracle is not None else None
        if not pb or not pc:
            rec.status = "no_price"
            rec.note = "no oracle price in the logs for " + ", ".join(sorted({s for s, p in ((mb.symbol, pb), (mc.symbol, pc)) if not p}))
            return
        c.prices[mb.symbol], c.prices[mc.symbol] = pb, pc
        # The Comptroller's fixed-point product rounded half-up until its code moved to ExponentialNoError, which
        # truncates. No log names the arithmetic, so both are computed and the record says which one fits.
        fits = []
        for rounding, flag in (("truncate", False), ("half-up", True)):
            c.exp_rounding = flag
            exp = c.seize_tokens_for(mb.symbol, mc.symbol, repay)
            if rec.expected_seize is None:
                rec.expected_seize = exp
            if exp == seize:
                fits.append(rounding)
                rec.expected_seize = exp
        rec.seize_match = bool(fits)
        missing = []
        for sym in c.account_assets.get(borrower, []):
            p = self.oracle.price(sym)
            if not p:
                missing.append(sym)
            else:
                c.prices[sym] = p
        if missing:
            rec.note = "shortfall not computed: no oracle price for " + ", ".join(sorted(missing))
            rec.status = "no_price"
            c.exp_rounding = False
            return
        short = {}
        for rounding, flag in (("truncate", False), ("half-up", True)):
            c.exp_rounding = flag
            short[rounding] = c.account_liquidity(borrower).shortfall
        c.exp_rounding = False
        both = [r for r in (fits or ["truncate", "half-up"]) if short[r] > 0]
        rec.rounding = "/".join(both) if both else "/".join(fits)
        rec.shortfall = max(short[r] for r in (fits or short))
        if both:
            rec.eligible, rec.eligible_by = True, "shortfall"
        elif c.is_deprecated(mb):
            rec.eligible, rec.eligible_by = True, "deprecated market"
        else:
            rec.eligible = False


def replay(rows: Iterable[tuple], state: CompoundChainState, on_block_time: Optional[Callable[[int, CompoundChainState], None]] = None) -> CompoundReport:
    """Feed logs (tuples of `aws_logs.iter_rows`, in chain order) through
    `state`, checking each liquidation at the state before its repay."""
    tx: List[tuple] = []
    key = None
    last_block = None

    def flush() -> None:
        if not tx:
            return
        at: Dict[int, List[int]] = {}
        for j, g in enumerate(tx):
            if g[T0] == T_LIQ and g[ADDR] in state.symbol:
                at.setdefault(state.liquidation_boundary(tx, j), []).append(j)
        for i, g in enumerate(tx):
            for j in at.get(i, ()):
                state.report.liquidations.append(state.check_liquidation(tx, j))
            state.apply(g)
            p = state._pending_protocol_seize
            if p is not None:
                # the Transfer(borrower -> cToken) just before this ReservesAdded took the tokens out of the supply
                sym = p[0]
                for back in range(i - 1, -1, -1):
                    h = tx[back]
                    if h[ADDR] == g[ADDR] and h[T0] == T_TRANSFER and _a(h[T2]) == g[ADDR]:
                        state.comp.markets[sym].total_supply -= _w(h[DATA], 0)
                        break
                state._pending_protocol_seize = None
        state.end_of_transaction()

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


# ---- prices -----------------------------------------------------------------------------------
T_PRICE_STR = topic0("PriceUpdated(string,uint256)")
T_PRICE_HASH = topic0("PriceUpdated(bytes32,uint256)")
T_PRICE_POSTED = topic0("PricePosted(address,uint256,uint256,uint256)")


def _note(signature: str) -> str:
    """First topic of DSNote's anonymous LogNote for a call: its selector, left-aligned."""
    from ..data.abi import keccak256
    return "0x" + keccak256(signature.encode()).hex()[:8] + "0" * 56


N_FEED_POST, N_FEED_POKE, N_FEED_VOID = _note("post(uint128,uint32,address)"), _note("poke(uint128,uint32)"), _note("void()")
N_MEDIAN_POKE = (_note("poke()"), _note("poke(bytes32)"))
ORACLE_TOPICS = (T_PRICE_STR, T_PRICE_HASH, T_PRICE_POSTED, N_FEED_POST, N_FEED_POKE, N_FEED_VOID, T_PARAMS4, T_PARAMS2)

V1_KEY_USDC = "0x" + "0" * 39 + "1"        # the keys the v1 price oracle posts the USDC and DAI prices under
V1_KEY_DAI = "0x" + "0" * 39 + "2"
SAI_FROZEN_PRICE = 5285551943761727          # ETH per SAI (1e18): the price the last PriceOracleProxy froze SAI at after its shutdown
MAKER_MEDIANIZER = "0x729d19f657bd0614b4985cf1d82531c67569197b"    # Maker's ETH/USD medianizer, read by the v1 oracle for SAI


class MakerMedianizer:
    """Maker's ETH/USD medianizer rebuilt from logs.

    Each price feeder holds a value and an expiry, set by `post` or `poke`
    and cleared by `void`. The medianizer's own `poke` stores the median of
    the feeders that have not expired (the mean of the middle two, rounded
    half up, for an even count). Both contracts log through DSNote, which
    writes the log before the call's body runs and puts the call's first
    two arguments in the topics, so a feeder's new value and expiry are in
    its log, and the medianizer's log marks when the median is taken.

    The medianizer's member list was set before the logs read here start, so
    a feeder counts as a member once it has called the medianizer's `poke`,
    which `post` does. `has` is false until a median exists.
    """

    def __init__(self, address: str = MAKER_MEDIANIZER):
        self.address = address.lower()
        self.feeders: Dict[str, Tuple[int, int]] = {}       # feeder -> (value, expiry timestamp)
        self.members: set = set()
        self.value = 0                                      # USD per ETH, 18 decimals
        self.has = False
        self.pokes = 0

    def on_log(self, row) -> None:
        t0, addr = row[T0], row[ADDR]
        if addr == self.address:
            if t0 in N_MEDIAN_POKE:
                self.members.add(_a(row[T1]))
                self.pokes += 1
                live = sorted(v for f, (v, expiry) in self.feeders.items() if f in self.members and row[TS] < expiry)
                n = len(live)
                if n:
                    self.value = (live[n // 2 - 1] + live[n // 2] + 1) // 2 if n % 2 == 0 else live[n // 2]
                self.has = bool(n)
        elif t0 == N_FEED_POST or t0 == N_FEED_POKE:
            self.feeders[addr] = (int(row[T2], 16), int(row[T3], 16))
        elif t0 == N_FEED_VOID and addr in self.feeders:
            self.feeders[addr] = (self.feeders[addr][0], 0)

# The Comptroller's oracle from 2019-05 to 2020-08 was a PriceOracleProxy in front of the v1 price oracle.
# Five proxies were used. Each returns 1e18 for cETH and the v1 price of the underlying for any market not
# listed here. The rules for the stablecoin markets differ per proxy and are in no log; each one below was
# identified by exact seize amounts (the replay report gives the count per proxy and market).
#   ("key", k)        the v1 price posted under key k
#   ("maker",)        1e36 // medianizer value: one US dollar in ETH, the v1 oracle's reader for SAI
#   ("maker_usdc",)   the same for a 6-decimal token: x 1e12
#   ("maker_ratio",)  the Maker dollar price x the posted DAI/USDC ratio, held within 0.95 and 1.05
#   ("key_until_fixed", k, p)   the v1 price under key k until the proxy's guardian froze the price at p. The
#                     freezing call logs nothing; `fixed_from` holds the block from which p applies.
V1_PROXY_RULES: Dict[str, Dict[str, tuple]] = {
    "0xe7664229833ae4abf4e269b8f23a86b657e2338d": {"cUSDC": ("key", V1_KEY_USDC), "cSAI": ("maker",)},
    "0x2c9e6bdaa0ef0284eecef0e0cc102dcdeae4887e": {"cUSDC": ("maker_usdc",), "cSAI": ("maker_ratio",)},
    "0x1d8aedc9e924730dd3f9641cdb4d1b92b848b4bd": {"cUSDC": ("maker_usdc",), "cSAI": ("maker_ratio",), "cDAI": ("maker_ratio",)},
    "0xda17fbeda95222f331cb1d252401f4b44f49f7a0": {"cUSDC": ("key", V1_KEY_USDC), "cUSDT": ("key", V1_KEY_USDC), "cDAI": ("key", V1_KEY_DAI),
                                                   "cSAI": ("key", V1_KEY_DAI)},
    "0xddc46a3b076aec7ab3fc37420a8edd2959764ec4": {"cUSDC": ("key", V1_KEY_USDC), "cUSDT": ("key", V1_KEY_USDC), "cDAI": ("key", V1_KEY_DAI),
                                                   "cSAI": ("key_until_fixed", V1_KEY_DAI, SAI_FROZEN_PRICE)},
}

# Where a frozen price starts to apply. The DAI key reproduces the eight SAI liquidations of blocks 10,020,809
# to 10,032,234, the frozen price the 132 from block 10,110,761 on; the freezing call lies between, and no
# liquidation depends on where.
V1_FIXED_FROM: Dict[str, int] = {"0xddc46a3b076aec7ab3fc37420a8edd2959764ec4": 10_110_761}

# The Open Price Feed views (UniswapAnchoredView and its successors) price a market from a reported USD
# price with 6 decimals, or from a fixed price in their token configuration. The configurations are
# constructor arguments and in no log. A reported price, where the view logged one, takes precedence.
UAV_SYMBOLS = {"cETH": ("ETH",), "cWBTC": ("BTC", "WBTC"), "cWBTC2": ("BTC", "WBTC")}
UAV_FIXED_USD = {"cUSDC": 10**6, "cUSDT": 10**6, "cTUSD": 10**6, "cUSDP": 10**6}
UAV_FIXED_ETH = {"cSAI": 5285 * 10**12}                  # the views carry the frozen SAI price rounded to 0.005285 ETH


class CompoundOracleFeed:
    """`PriceOracle.getUnderlyingPrice` rebuilt from logs, for the oracle the
    Comptroller pointed at when each liquidation happened.

    Two generations log their prices:
      - the v1 price oracle behind a PriceOracleProxy posts
        `PricePosted(asset, previous, requested, new)` in ETH terms, and reads
        SAI from Maker's ETH/USD medianizer (`MakerMedianizer`);
      - the Open Price Feed views post `PriceUpdated(symbol, price)` in USD
        with 6 decimals, first with the symbol as a string and later as its
        hash. Each view keeps its own prices, so they are stored per emitter,
        and the view returns price x 1e30 / 10**decimals.
    A market the current oracle has logged no price for, and that has no known
    rule, returns None.
    """

    def __init__(self, ctokens: Dict[str, dict], v1_oracle: Optional[str] = None, medianizer: str = MAKER_MEDIANIZER,
                 proxy_rules: Optional[Dict[str, Dict[str, tuple]]] = None):
        from ..data.abi import keccak256
        self.decimals = {s: int(c["decimals"]) for s, c in ctokens.items()}
        self.underlying = {s: (c.get("underlying") or "").lower() for s, c in ctokens.items()}
        self.names = {s: UAV_SYMBOLS.get(s, (s[1:],)) for s in ctokens}
        self.hashes = {s: tuple("0x" + keccak256(n.encode()).hex() for n in self.names[s]) for s in ctokens}
        self.current: Optional[str] = None
        self.history: List[Tuple[int, str]] = []
        self.by_view_str: Dict[str, Dict[str, int]] = {}
        self.by_view_hash: Dict[str, Dict[str, int]] = {}
        self.v1_oracle = v1_oracle.lower() if v1_oracle else None
        self.v1: Dict[str, int] = {}
        self.maker = MakerMedianizer(medianizer)
        self.proxy_rules = V1_PROXY_RULES if proxy_rules is None else proxy_rules
        self.fixed_from = dict(V1_FIXED_FROM)
        self.block = 0

    def set_oracle(self, address: str, block: int) -> None:
        self.current = address.lower()
        self.history.append((block, self.current))

    def on_log(self, row) -> None:
        t0 = row[T0]
        self.block = row[BLOCK]
        if t0 == T_PRICE_HASH:
            self.by_view_hash.setdefault(row[ADDR], {})[row[T1]] = _w(row[DATA], 0)
        elif t0 == T_PRICE_STR:
            d = row[DATA]
            try:
                off = _w(d, 0)
                ln = int(d[2 + 2 * off: 2 + 2 * off + 64], 16)
                sym = bytes.fromhex(d[2 + 2 * off + 64: 2 + 2 * off + 64 + 2 * ln]).decode()
            except (ValueError, UnicodeDecodeError):
                return
            self.by_view_str.setdefault(row[ADDR], {})[sym] = _w(d, 1)
        elif t0 == T_PRICE_POSTED and row[ADDR] == self.v1_oracle:
            self.v1[_wa(row[DATA], 0)] = _w(row[DATA], 3)
        elif row[ADDR] == self.maker.address or t0 in (N_FEED_POST, N_FEED_POKE, N_FEED_VOID):
            self.maker.on_log(row)

    def kind(self) -> str:
        if self.current in self.by_view_hash:
            return "view (hashed symbols)"
        if self.current in self.by_view_str:
            return "view (string symbols)"
        if self.current in self.proxy_rules or self.current == self.v1_oracle:
            return "v1 oracle"
        return "unknown"

    # ---- the v1 generation ---------------------------------------------------------------------
    def _maker_usd(self) -> int:
        """One US dollar in ETH as the v1 oracle derives it from the medianizer:
        getExp(1e18, value) = 1e36 // value."""
        return 10**36 // self.maker.value if self.maker.has and self.maker.value else 0

    def _v1_price(self, symbol: str) -> Optional[int]:
        if symbol == "cETH":
            return 10**18
        rule = self.proxy_rules.get(self.current, {}).get(symbol)
        if rule is None:
            p = self.v1.get(self.underlying[symbol])
        elif rule[0] == "key":
            p = self.v1.get(rule[1])
        elif rule[0] == "key_until_fixed":
            p = rule[2] if self.block >= self.fixed_from.get(self.current, 1 << 62) else self.v1.get(rule[1])
        elif rule[0] == "maker":
            p = self._maker_usd()
        elif rule[0] == "maker_usdc":
            p = self._maker_usd() * 10**12
        elif rule[0] == "maker_ratio":
            usd, usdc, dai = self._maker_usd(), self.v1.get(V1_KEY_USDC), self.v1.get(V1_KEY_DAI)
            if not (usd and usdc and dai):
                return None
            ratio = dai * 10**30 // usdc                       # DAI per USDC, 18 decimals (the USDC price carries 1e12)
            ratio = min(max(ratio, 95 * 10**16), 105 * 10**16)
            p = usd * ratio // 10**18
        else:
            p = None
        return p or None

    # ---- the views -----------------------------------------------------------------------------
    def usd6(self, symbol: str) -> Optional[int]:
        """The view's internal USD price with 6 decimals."""
        view = self.current
        p = None
        if view in self.by_view_hash:
            for h in self.hashes[symbol]:
                p = p or self.by_view_hash[view].get(h)
        if p is None and view in self.by_view_str:
            for n in self.names[symbol]:
                p = p or self.by_view_str[view].get(n)
        if p:
            return p
        if symbol in UAV_FIXED_USD:
            return UAV_FIXED_USD[symbol]
        if symbol in UAV_FIXED_ETH:
            eth = self.usd6("cETH")
            return eth * UAV_FIXED_ETH[symbol] // 10**18 if eth else None
        return None

    def price(self, symbol: str) -> Optional[int]:
        if self.current in self.by_view_hash or self.current in self.by_view_str:
            p = self.usd6(symbol)
            return 10**30 * p // 10 ** self.decimals[symbol] if p else None
        if self.current in self.proxy_rules or self.current == self.v1_oracle:
            return self._v1_price(symbol)
        return None
