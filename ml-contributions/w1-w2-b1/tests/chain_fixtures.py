"""Test helpers: engines that write the logs the mainnet contracts would emit.

`LoggedAave` drives an `AaveV2Pool` and `LoggedCompound` a `CompoundV2`. Every
action runs on the engine and appends, in the contracts' order, the events the
real pool, tokens, configurator, comptroller and oracles log for it, as row
tuples in the layout of `aws_logs.ROW_FIELDS`. Feeding those rows to
`aave_chain.AaveChainState` or `compound_chain.CompoundChainState` must rebuild
the engine's state exactly and pass every check, and a row changed by hand must
make the matching check fail. That is what the chain tests assert.

The event layouts here are written from the contracts' interfaces, not from
the chain modules, so a decoding mistake in a chain module shows up as a
failed reconstruction.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional

from wmcredit.data.abi import topic0
from wmcredit.protocol.aave_v2 import (RATE_MODE_STABLE, RATE_MODE_VARIABLE, AaveV2Pool, RateStrategy, Reserve, ReserveConfig)
from wmcredit.protocol.compound_v2 import CompoundV2, CToken, JumpRateModel
from wmcredit.protocol.fixedpoint import RAY, ray_div, ray_mul

UINT = 2**256 - 1


def addr(n: int) -> str:
    return "0x" + format(n, "040x")


def pad(a: str) -> str:
    return "0x" + a[2:].rjust(64, "0")


def words(*xs) -> str:
    return "0x" + "".join(format(int(x) & UINT, "064x") for x in xs)


def aword(a: str) -> int:
    return int(a, 16)


class Chain:
    """A block clock and the list of logs written so far."""

    def __init__(self, block: int = 11_400_000, ts: int = 1_607_000_000):
        self.block, self.ts = block, ts
        self.txi = self.li = self.n = 0
        self.hash = "0x" + "0" * 64
        self.rows: List[tuple] = []

    def tx(self) -> None:
        self.txi += 1
        self.n += 1
        self.hash = "0x" + format(self.n, "064x")

    def mine(self, seconds: int = 13) -> None:
        self.block += max(1, seconds // 13)
        self.ts += seconds
        self.txi = self.li = 0

    def log(self, address: str, t0: str, t1: Optional[str] = None, t2: Optional[str] = None, t3: Optional[str] = None, data: str = "0x") -> None:
        self.rows.append((self.block, self.ts, self.txi, self.li, self.hash, address, t0, t1, t2, t3, data, 1))
        self.li += 1


# ---- Aave v2 ---------------------------------------------------------------------------------------
E = {name: topic0(sig) for name, sig in {
    "rdu": "ReserveDataUpdated(address,uint256,uint256,uint256,uint256,uint256)",
    "coll_on": "ReserveUsedAsCollateralEnabled(address,address)", "coll_off": "ReserveUsedAsCollateralDisabled(address,address)",
    "liq": "LiquidationCall(address,address,address,uint256,uint256,address,bool)",
    "deposit": "Deposit(address,address,address,uint256,uint16)", "withdraw": "Withdraw(address,address,address,uint256)",
    "borrow": "Borrow(address,address,address,uint256,uint256,uint256,uint16)", "repay": "Repay(address,address,address,uint256)",
    "flash": "FlashLoan(address,address,address,uint256,uint256,uint16)",
    "init": "ReserveInitialized(address,address,address,address,address)",
    "collcfg": "CollateralConfigurationChanged(address,uint256,uint256,uint256)", "rf": "ReserveFactorChanged(address,uint256)",
    "borrow_on": "BorrowingEnabledOnReserve(address,bool)",
    "a_mint": "Mint(address,uint256,uint256)", "a_burn": "Burn(address,address,uint256,uint256)",
    "a_move": "BalanceTransfer(address,address,uint256,uint256)",
    "v_mint": "Mint(address,address,uint256,uint256)", "v_burn": "Burn(address,uint256,uint256)",
    "s_mint": "Mint(address,address,uint256,uint256,uint256,uint256,uint256,uint256)",
    "s_burn": "Burn(address,uint256,uint256,uint256,uint256,uint256)",
    "transfer": "Transfer(address,address,uint256)", "approval": "Approval(address,address,uint256)",
    "source": "AssetSourceUpdated(address,address)", "answer": "AnswerUpdated(int256,uint256,uint256)", "added": "AddedAccess(address)",
}.items()}

ZERO = addr(0)
POOL, CONFIGURATOR, ORACLE, COLLECTOR = addr(0xA001), addr(0xA002), addr(0xA003), addr(0xA004)
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"


class LoggedReserve(Reserve):
    """A `Reserve` whose token bookkeeping also writes the token contracts' events."""

    chain: Chain
    tokens: Dict[str, str]
    receiver: Optional[str] = None           # who the next aToken burn pays out to
    log_underlying: bool = False

    def _value(self, scaled: int, index: int) -> int:
        """An amount whose scaled form at `index` is exactly `scaled`."""
        v = ray_mul(scaled, index)
        for dv in (0, 1, -1, 2, -2):
            if v + dv > 0 and ray_div(v + dv, index) == scaled:
                return v + dv
        raise AssertionError("no amount maps onto this scaled balance")

    def _mint_to_treasury(self, scaled_var, prev_var_index, new_liq_index, new_var_index, last, now) -> None:
        before = self.scaled_atoken.get("treasury", 0)
        super()._mint_to_treasury(scaled_var, prev_var_index, new_liq_index, new_var_index, last, now)
        delta = self.scaled_atoken.get("treasury", 0) - before
        if delta:
            v = self._value(delta, new_liq_index)
            self.chain.log(self.tokens["a"], E["transfer"], pad(ZERO), pad(COLLECTOR), data=words(v))
            self.chain.log(self.tokens["a"], E["a_mint"], pad(COLLECTOR), data=words(v, new_liq_index))

    def update_interest_rates(self, now: int, liquidity_added: int, liquidity_taken: int) -> None:
        super().update_interest_rates(now, liquidity_added, liquidity_taken)
        self.chain.log(POOL, E["rdu"], pad(self.asset), data=words(self.current_liquidity_rate, self.current_stable_borrow_rate,
                                                                  self.current_variable_borrow_rate, self.liquidity_index, self.variable_borrow_index))

    def atoken_mint(self, user: str, amount: int, index: int) -> bool:
        first = super().atoken_mint(user, amount, index)
        self.chain.log(self.tokens["a"], E["transfer"], pad(ZERO), pad(user), data=words(amount))
        self.chain.log(self.tokens["a"], E["a_mint"], pad(user), data=words(amount, index))
        return first

    def atoken_burn(self, user: str, amount: int, index: int) -> None:
        super().atoken_burn(user, amount, index)
        to = self.receiver or user
        if self.log_underlying:
            self.chain.log(self.asset, E["transfer"], pad(self.tokens["a"]), pad(to), data=words(amount))
        self.chain.log(self.tokens["a"], E["transfer"], pad(user), pad(ZERO), data=words(amount))
        self.chain.log(self.tokens["a"], E["a_burn"], pad(user), pad(to), data=words(amount, index))

    def atoken_transfer(self, src: str, dst: str, amount: int, index: int) -> None:
        super().atoken_transfer(src, dst, amount, index)
        self.chain.log(self.tokens["a"], E["transfer"], pad(src), pad(dst), data=words(amount))
        self.chain.log(self.tokens["a"], E["a_move"], pad(src), pad(dst), data=words(amount, index))

    def variable_mint(self, user: str, amount: int, index: int) -> bool:
        first = super().variable_mint(user, amount, index)
        self.chain.log(self.tokens["v"], E["transfer"], pad(ZERO), pad(user), data=words(amount))
        self.chain.log(self.tokens["v"], E["v_mint"], pad(user), pad(user), data=words(amount, index))
        return first

    def variable_burn(self, user: str, amount: int, index: int) -> None:
        super().variable_burn(user, amount, index)
        self.chain.log(self.tokens["v"], E["transfer"], pad(user), pad(ZERO), data=words(amount))
        self.chain.log(self.tokens["v"], E["v_burn"], pad(user), data=words(amount, index))

    def stable_mint(self, user: str, amount: int, rate: int, now: int) -> bool:
        _, current, increase = self._stable_balance_increase(user, now)
        first = super().stable_mint(user, amount, rate, now)
        self.chain.log(self.tokens["s"], E["transfer"], pad(ZERO), pad(user), data=words(amount))
        self.chain.log(self.tokens["s"], E["s_mint"], pad(user), pad(user),
                       data=words(amount, current, increase, self.stable_debt[user].rate, self.stable_avg_rate, self.stable_principal_supply))
        return first

    def stable_burn(self, user: str, amount: int, now: int) -> None:
        _, current, increase = self._stable_balance_increase(user, now)
        previous_supply = self.stable_total_supply(now)
        user_rate = self.stable_debt[user].rate if user in self.stable_debt else 0
        super().stable_burn(user, amount, now)
        # StableDebtToken.burn logs the supply it computed before its rounding guard zeroes the stored one
        logged_supply = 0 if previous_supply <= amount else previous_supply - amount
        if increase > amount:
            self.chain.log(self.tokens["s"], E["s_mint"], pad(user), pad(user),
                           data=words(increase - amount, current, increase, user_rate, self.stable_avg_rate, logged_supply))
        else:
            self.chain.log(self.tokens["s"], E["s_burn"], pad(user), data=words(amount - increase, current, increase, self.stable_avg_rate, logged_supply))


class LoggedAave:
    """An Aave v2 market that logs like mainnet. Reserve ids are addresses."""

    def __init__(self, log_underlying: bool = False):
        self.chain = Chain()
        self.pool = AaveV2Pool()
        self.pool.now = self.chain.ts
        self.reserves: List[SimpleNamespace] = []
        self.by_symbol: Dict[str, SimpleNamespace] = {}
        self.aggregator: Dict[str, List[str]] = {}
        self.proxy: Dict[str, str] = {}
        self.round = 0
        self.log_underlying = log_underlying
        self._flags: Dict[tuple, bool] = {}
        self._next = 0xB000

    def _new(self) -> str:
        self._next += 1
        return addr(self._next)

    @property
    def rows(self) -> List[tuple]:
        return self.chain.rows

    def a(self, symbol: str) -> str:
        return self.by_symbol[symbol].underlying

    # ---- set-up ----------------------------------------------------------------------------
    def list_reserve(self, symbol: str, decimals: int, ltv: int, lt: int, bonus: int, reserve_factor: int = 1000, borrowing: bool = True,
                     stable: bool = False, strategy: Optional[RateStrategy] = None, underlying: Optional[str] = None) -> SimpleNamespace:
        m = SimpleNamespace(symbol=symbol, underlying=underlying or self._new(), decimals=decimals, a_token=self._new(), v_token=self._new(),
                            s_token=self._new())
        self.reserves.append(m)
        self.by_symbol[symbol] = m
        cfg = ReserveConfig(decimals, ltv, lt, bonus, reserve_factor, borrowing_enabled=borrowing, stable_borrowing_enabled=stable)
        strategy = strategy or RateStrategy(8 * RAY // 10, 0, 4 * RAY // 100, 75 * RAY // 100, 2 * RAY // 100, 75 * RAY // 100)
        r = self.pool.init_reserve(m.underlying, cfg, strategy, now=self.chain.ts)
        r.__class__ = LoggedReserve
        r.chain, r.tokens, r.log_underlying = self.chain, {"a": m.a_token, "v": m.v_token, "s": m.s_token}, self.log_underlying
        c = self.chain
        c.tx()
        c.log(CONFIGURATOR, E["init"], pad(m.underlying), pad(m.a_token), data=words(aword(m.s_token), aword(m.v_token), aword(self._new())))
        c.log(CONFIGURATOR, E["collcfg"], pad(m.underlying), data=words(ltv, lt, bonus))
        if borrowing:
            c.log(CONFIGURATOR, E["borrow_on"], pad(m.underlying), data=words(int(stable)))
        c.log(CONFIGURATOR, E["rf"], pad(m.underlying), data=words(reserve_factor))
        return m

    def new_aggregator(self, symbol: str) -> str:
        """Give the asset's feed proxy one more aggregator (a Chainlink phase change)."""
        asset = self.a(symbol)
        agg = self._new()
        if asset not in self.proxy:
            self.proxy[asset] = self._new()
            self.chain.tx()
            self.chain.log(ORACLE, E["source"], pad(asset), pad(self.proxy[asset]))
        self.aggregator.setdefault(asset, []).append(agg)
        self.chain.tx()
        self.chain.log(agg, E["added"], data=words(aword(self.proxy[asset])))
        return agg

    def set_price(self, symbol: str, price: int, aggregator: Optional[str] = None) -> None:
        """Post a price for the asset. The engine reads it at once, as the proxy does from its current aggregator."""
        asset = self.a(symbol)
        if asset != WETH:
            if asset not in self.aggregator:
                self.new_aggregator(symbol)
            agg = aggregator or self.aggregator[asset][-1]
            self.round += 1
            self.chain.tx()
            self.chain.log(agg, E["answer"], words(price), words(self.round), data=words(self.chain.ts))
        self.pool.set_price(asset, price)

    # ---- feeds that no reserve points at directly, and adapter-priced reserves ----------------
    def post(self, name: str, value: int, aggregator: Optional[str] = None) -> str:
        """Post an answer on the stand-alone feed `name` (created on first use), from its newest aggregator or
        the one named. Returns the feed's proxy."""
        if name not in self.proxy:
            self.proxy[name] = self._new()
            self.aggregator[name] = [self._new()]
            self.chain.tx()
            self.chain.log(self.aggregator[name][0], E["added"], data=words(aword(self.proxy[name])))
        self.round += 1
        self.chain.tx()
        self.chain.log(aggregator or self.aggregator[name][-1], E["answer"], words(value), words(self.round), data=words(self.chain.ts))
        return self.proxy[name]

    def second_aggregator(self, name: str) -> str:
        """One more aggregator for the stand-alone feed `name`: granted access, answering beside the first."""
        agg = self._new()
        self.aggregator[name].append(agg)
        self.chain.tx()
        self.chain.log(agg, E["added"], data=words(aword(self.proxy[name])))
        return agg

    def set_eth_usd(self, value: int) -> None:
        """The ETH/USD feed the oracle keeps under its dollar key."""
        new = "ETH/USD" not in self.proxy
        proxy = self.post("ETH/USD", value)
        if new:
            self.chain.tx()
            self.chain.log(ORACLE, E["source"], pad("0x10f7fc1f91ba351f9c629c5947ad69bd03c05b96"), pad(proxy))

    def set_adapter_price(self, symbol: str, adapter: str, price: int) -> None:
        """Price a reserve through an adapter contract: the oracle logs the source once and nothing else; the
        engine is handed the adapter's output."""
        asset = self.a(symbol)
        if self.proxy.get(asset) != adapter:
            self.proxy[asset] = adapter
            self.chain.tx()
            self.chain.log(ORACLE, E["source"], pad(asset), pad(adapter))
        self.pool.set_price(asset, price)

    # ---- actions -----------------------------------------------------------------------------
    def _begin(self) -> None:
        self.chain.tx()
        self.pool.now = self.chain.ts

    def _flag_logs(self) -> None:
        for user, flags in self.pool.using_as_collateral.items():
            for asset, on in flags.items():
                if self._flags.get((user, asset), False) != on:
                    self._flags[(user, asset)] = on
                    self.chain.log(POOL, E["coll_on"] if on else E["coll_off"], pad(asset), pad(user))

    def deposit(self, user: str, symbol: str, amount: int) -> None:
        self._begin()
        asset = self.a(symbol)
        self.pool.deposit(user, asset, amount)
        self._flag_logs()
        self.chain.log(POOL, E["deposit"], pad(asset), pad(user), words(0), data=words(aword(user), amount))

    def withdraw(self, user: str, symbol: str, amount: Optional[int]) -> int:
        self._begin()
        asset = self.a(symbol)
        got = self.pool.withdraw(user, asset, amount)
        self._flag_logs()
        self.chain.log(POOL, E["withdraw"], pad(asset), pad(user), pad(user), data=words(got))
        return got

    def borrow(self, user: str, symbol: str, amount: int, stable: bool = False) -> None:
        self._begin()
        asset = self.a(symbol)
        mode = RATE_MODE_STABLE if stable else RATE_MODE_VARIABLE
        self.pool.borrow(user, asset, amount, mode)
        r = self.pool.reserves[asset]
        self.chain.log(POOL, E["borrow"], pad(asset), pad(user), words(0),
                       data=words(aword(user), amount, mode, r.current_stable_borrow_rate if stable else r.current_variable_borrow_rate))

    def repay(self, user: str, symbol: str, amount: Optional[int], stable: bool = False) -> int:
        self._begin()
        asset = self.a(symbol)
        paid = self.pool.repay(user, asset, amount, RATE_MODE_STABLE if stable else RATE_MODE_VARIABLE)
        self.chain.log(POOL, E["repay"], pad(asset), pad(user), pad(user), data=words(paid))
        return paid

    def use_as_collateral(self, user: str, symbol: str, use: bool) -> None:
        self._begin()
        self.pool.set_user_use_reserve_as_collateral(user, self.a(symbol), use)
        self._flag_logs()

    def transfer_atoken(self, src: str, dst: str, symbol: str, amount: int, new_tx: bool = True) -> None:
        """An ERC-20 transfer of aTokens. The pool logs no action event for it, only the collateral flags it
        flips. No health-factor validation: the tests use it to put another reserve's token logs in front of a
        liquidation."""
        if new_tx:
            self._begin()
        asset = self.a(symbol)
        r = self.pool.reserves[asset]
        had = r.scaled_atoken.get(dst, 0)
        r.atoken_transfer(src, dst, amount, r.normalized_income(self.pool.now))
        if r.scaled_atoken.get(src, 0) == 0:
            self.pool.using_as_collateral.setdefault(src, {})[asset] = False
        if had == 0 and amount:
            self.pool.using_as_collateral.setdefault(dst, {})[asset] = True
        self._flag_logs()

    def set_flag(self, user: str, symbol: str, on: bool, new_tx: bool = True) -> None:
        """Flip a collateral flag and log it, with no validation and no other event, as
        `setUserUseReserveAsCollateral` logs it."""
        if new_tx:
            self._begin()
        self.pool.using_as_collateral.setdefault(user, {})[self.a(symbol)] = on
        self._flag_logs()

    def configure(self, symbol: str, event: str, *data) -> None:
        """Log a configurator event for the reserve: any of the E names, with its data words."""
        self.chain.tx()
        self.chain.log(CONFIGURATOR, topic0(event), pad(self.a(symbol)), data=words(*data) if data else "0x")

    def flashloan(self, user: str, symbol: str, amount: int, premium: int) -> None:
        self._begin()
        asset = self.a(symbol)
        m = self.by_symbol[symbol]
        if self.log_underlying:
            self.chain.log(asset, E["transfer"], pad(m.a_token), pad(user), data=words(amount))
        self.pool.flashloan_premium(asset, premium)
        if self.log_underlying:
            self.chain.log(asset, E["transfer"], pad(user), pad(m.a_token), data=words(amount + premium))
        self.chain.log(POOL, E["flash"], pad(user), pad(user), pad(asset), data=words(amount, premium, 0))

    def liquidate(self, liquidator: str, collateral: str, debt: str, user: str, debt_to_cover: int, receive_atoken: bool = False,
                  new_tx: bool = True, approval: bool = False):
        """One liquidationCall. `new_tx=False` puts it in the current transaction, after whatever was logged there."""
        if new_tx:
            self._begin()
        ca, da = self.a(collateral), self.a(debt)
        cr = self.pool.reserves[ca]
        cr.receiver = liquidator
        try:
            res = self.pool.liquidation_call(liquidator, ca, da, user, debt_to_cover, receive_atoken)
        finally:
            cr.receiver = None
        self._flag_logs()
        if self.log_underlying:
            self.chain.log(da, E["transfer"], pad(liquidator), pad(self.by_symbol[debt].a_token), data=words(res.debt_to_liquidate))
            if approval:
                self.chain.log(da, E["approval"], pad(liquidator), pad(POOL), data=words(0))
        self.chain.log(POOL, E["liq"], pad(ca), pad(da), pad(user),
                       data=words(res.debt_to_liquidate, res.collateral_to_liquidate, aword(liquidator), int(receive_atoken)))
        return res

    def mine(self, seconds: int) -> None:
        self.chain.mine(seconds)
        self.pool.now = self.chain.ts


# ---- Compound v2 -----------------------------------------------------------------------------------
K = {name: topic0(sig) for name, sig in {
    "accrue": "AccrueInterest(uint256,uint256,uint256,uint256)", "accrue3": "AccrueInterest(uint256,uint256,uint256)",
    "mint": "Mint(address,uint256,uint256)", "redeem": "Redeem(address,uint256,uint256)",
    "borrow": "Borrow(address,uint256,uint256,uint256)", "repay": "RepayBorrow(address,address,uint256,uint256,uint256)",
    "liq": "LiquidateBorrow(address,address,uint256,address,uint256)", "transfer": "Transfer(address,address,uint256)",
    "res_add": "ReservesAdded(address,uint256,uint256)", "res_red": "ReservesReduced(address,uint256,uint256)",
    "paused": "ActionPaused(address,string,bool)", "new_rf": "NewReserveFactor(uint256,uint256)",
    "new_irm": "NewMarketInterestRateModel(address,address)", "listed": "MarketListed(address)", "enter": "MarketEntered(address,address)",
    "exit": "MarketExited(address,address)", "cf": "NewCollateralFactor(address,uint256,uint256)", "close": "NewCloseFactor(uint256,uint256)",
    "incentive": "NewLiquidationIncentive(uint256,uint256)", "oracle": "NewPriceOracle(address,address)",
    "params4": "NewInterestParams(uint256,uint256,uint256,uint256)", "price_hash": "PriceUpdated(bytes32,uint256)",
}.items()}
UNITROLLER, VIEW = addr(0xC001), addr(0xC002)


class LoggedCompound:
    """A Compound v2 deployment that logs like mainnet. Markets are known by symbol in the engine and by address in the logs."""

    def __init__(self, close_factor: int = 5 * 10**17, incentive: int = 108 * 10**16):
        from wmcredit.data.abi import keccak256
        self._keccak = keccak256
        self.chain = Chain(block=12_900_000, ts=1_627_000_000)
        self.comp = CompoundV2(close_factor, incentive)
        self.comp.block = self.chain.block
        self.ctokens: Dict[str, dict] = {}
        self.usd6: Dict[str, int] = {}
        self._next = 0xD000
        c = self.chain
        c.tx()
        c.log(UNITROLLER, K["oracle"], data=words(0, aword(VIEW)))
        c.log(UNITROLLER, K["close"], data=words(0, close_factor))
        c.log(UNITROLLER, K["incentive"], data=words(0, incentive))

    def _new(self) -> str:
        self._next += 1
        return addr(self._next)

    @property
    def rows(self) -> List[tuple]:
        return self.chain.rows

    def list_market(self, symbol: str, decimals: int, collateral_factor: int, reserve_factor: int = 10**17,
                    model: Optional[JumpRateModel] = None, protocol_seize_share: int = 28 * 10**15, legacy: bool = False,
                    jump_2019: Optional[int] = None) -> dict:
        """`legacy` markets log like the 2019 cTokens: an AccrueInterest without the cash on every call, and no
        protocol share. Their cash is then only visible as Transfers of the underlying, which the fixture writes.
        `jump_2019` gives the market the first JumpRateModel, which logs (base, multiplier, kink, jump) with the
        jump as a plain multiple of the multiplier."""
        meta = {"address": self._new(), "underlying": self._new(), "decimals": decimals, "initial_exchange_rate": 2 * 10 ** (decimals + 8),
                "legacy": legacy}
        if legacy:
            protocol_seize_share = 0
        if jump_2019 is not None:
            base, mult, kink = 9_512_937_595, 10_569_930_661, 9 * 10**17
            model = JumpRateModel(base, mult, mult * jump_2019, kink)
        self.ctokens[symbol] = meta
        model = model or JumpRateModel(9512937595, 23782343987, 518455098934, 8 * 10**17)
        model_addr = self._new()
        t = CToken(symbol, decimals, model, meta["initial_exchange_rate"], reserve_factor, protocol_seize_share)
        self.comp.block = self.chain.block
        self.comp.list_market(t)
        t.collateral_factor = collateral_factor
        c = self.chain
        c.tx()
        if jump_2019 is not None:
            c.log(model_addr, K["params4"], data=words(model.base_rate_per_block, model.multiplier_per_block, model.kink, jump_2019))
        else:
            c.log(model_addr, K["params4"], data=words(model.base_rate_per_block, model.multiplier_per_block, model.jump_multiplier_per_block, model.kink))
        c.log(meta["address"], K["new_irm"], data=words(0, aword(model_addr)))
        c.log(meta["address"], K["new_rf"], data=words(0, reserve_factor))
        c.log(UNITROLLER, K["listed"], data=words(aword(meta["address"])))
        c.log(UNITROLLER, K["cf"], data=words(aword(meta["address"]), 0, collateral_factor))
        return meta

    def set_price(self, symbol: str, usd6: int) -> None:
        """Post a USD price with 6 decimals under the market's underlying symbol, as the Open Price Feed views do."""
        self.usd6[symbol] = usd6
        name = {"cETH": "ETH", "cWBTC": "BTC"}.get(symbol, symbol[1:])
        self.chain.tx()
        self.chain.log(VIEW, K["price_hash"], "0x" + self._keccak(name.encode()).hex(), data=words(usd6))
        self.comp.set_price(symbol, 10**30 * usd6 // 10 ** self.ctokens[symbol]["decimals"])

    # ---- actions -----------------------------------------------------------------------------
    def _begin(self) -> None:
        self.chain.tx()
        self.comp.block = self.chain.block

    def _accrue(self, symbol: str) -> None:
        m = self.comp.markets[symbol]
        out = m.accrue_interest(self.chain.block)
        me = self.ctokens[symbol]
        if me["legacy"]:
            self.chain.log(me["address"], K["accrue3"], data=words(out.get("interest_accumulated", 0), m.borrow_index, m.total_borrows))
        elif out:
            self.chain.log(me["address"], K["accrue"], data=words(out["cash_prior"], out["interest_accumulated"], out["borrow_index"], out["total_borrows"]))

    def _cash(self, symbol: str, src: str, dst: str, amount: int) -> None:
        """The underlying moving in or out of a legacy cToken."""
        me = self.ctokens[symbol]
        if me["legacy"]:
            self.chain.log(me["underlying"], K["transfer"], pad(src), pad(dst), data=words(amount))

    def donate(self, sender: str, symbol: str, amount: int) -> None:
        """Underlying sent straight to the cToken: cash with no event of the cToken's."""
        self._begin()
        self.comp.markets[symbol].cash += amount
        self.chain.log(self.ctokens[symbol]["underlying"], K["transfer"], pad(sender), pad(self.ctokens[symbol]["address"]), data=words(amount))

    def enter(self, user: str, symbol: str) -> None:
        self._begin()
        self.comp.enter_market(user, symbol)
        self.chain.log(UNITROLLER, K["enter"], data=words(aword(self.ctokens[symbol]["address"]), aword(user)))

    def exit(self, user: str, symbol: str) -> None:
        self._begin()
        self.comp.exit_market(user, symbol)
        self.chain.log(UNITROLLER, K["exit"], data=words(aword(self.ctokens[symbol]["address"]), aword(user)))

    def redeem_underlying(self, user: str, symbol: str, amount: int) -> int:
        """`redeemUnderlying`: the caller names the amount, and the cTokens burned follow from it."""
        self._begin()
        self._accrue(symbol)
        me = self.ctokens[symbol]["address"]
        tokens, got = self.comp.redeem(user, symbol, redeem_amount=amount)
        self._cash(symbol, me, user, got)
        self.chain.log(me, K["transfer"], pad(user), pad(me), data=words(tokens))
        self.chain.log(me, K["redeem"], data=words(aword(user), got, tokens))
        return tokens

    def add_reserves(self, sender: str, symbol: str, amount: int) -> None:
        self._begin()
        self._accrue(symbol)
        me = self.ctokens[symbol]["address"]
        self.comp.add_reserves(symbol, amount)
        self._cash(symbol, sender, me, amount)
        self.chain.log(me, K["res_add"], data=words(aword(sender), amount, self.comp.markets[symbol].total_reserves))

    def reduce_reserves(self, admin: str, symbol: str, amount: int) -> None:
        self._begin()
        self._accrue(symbol)
        me = self.ctokens[symbol]["address"]
        self.comp.reduce_reserves(symbol, amount)
        self._cash(symbol, me, admin, amount)
        self.chain.log(me, K["res_red"], data=words(aword(admin), amount, self.comp.markets[symbol].total_reserves))

    def pause(self, symbol: str, action: str, state: bool) -> None:
        """The pause guardian's `ActionPaused(cToken, action, state)`; only the Borrow pause changes the engine."""
        self.chain.tx()
        if action == "Borrow":
            self.comp.set_borrow_paused(symbol, state)
        body = action.encode().hex().ljust(64, "0")
        self.chain.log(UNITROLLER, K["paused"], data="0x" + format(aword(self.ctokens[symbol]["address"]), "064x") + format(96, "064x")
                       + format(int(state), "064x") + format(len(action), "064x") + body)

    def set_collateral_factor(self, symbol: str, factor: int) -> None:
        self.chain.tx()
        old = self.comp.markets[symbol].collateral_factor
        self.comp.markets[symbol].collateral_factor = factor
        self.chain.log(UNITROLLER, K["cf"], data=words(aword(self.ctokens[symbol]["address"]), old, factor))

    def set_reserve_factor(self, symbol: str, factor: int) -> None:
        self._begin()
        self._accrue(symbol)
        old = self.comp.markets[symbol].reserve_factor
        self.comp.set_reserve_factor(symbol, factor)
        self.chain.log(self.ctokens[symbol]["address"], K["new_rf"], data=words(old, factor))

    def mint(self, user: str, symbol: str, amount: int) -> int:
        self._begin()
        self._accrue(symbol)
        me = self.ctokens[symbol]["address"]
        tokens = self.comp.mint(user, symbol, amount)
        self._cash(symbol, user, me, amount)
        self.chain.log(me, K["mint"], data=words(aword(user), amount, tokens))
        self.chain.log(me, K["transfer"], pad(me), pad(user), data=words(tokens))
        return tokens

    def redeem(self, user: str, symbol: str, tokens: int) -> int:
        self._begin()
        self._accrue(symbol)
        me = self.ctokens[symbol]["address"]
        got_tokens, amount = self.comp.redeem(user, symbol, redeem_tokens=tokens)
        self._cash(symbol, me, user, amount)
        self.chain.log(me, K["transfer"], pad(user), pad(me), data=words(got_tokens))
        self.chain.log(me, K["redeem"], data=words(aword(user), amount, got_tokens))
        return amount

    def borrow(self, user: str, symbol: str, amount: int) -> None:
        self._begin()
        self._accrue(symbol)
        m = self.comp.markets[symbol]
        member = symbol in self.comp.account_assets.get(user, [])
        self.comp.borrow(user, symbol, amount)
        if not member:                                                # borrowAllowed enters the market for the borrower
            self.chain.log(UNITROLLER, K["enter"], data=words(aword(self.ctokens[symbol]["address"]), aword(user)))
        self._cash(symbol, self.ctokens[symbol]["address"], user, amount)
        self.chain.log(self.ctokens[symbol]["address"], K["borrow"], data=words(aword(user), amount, m.borrow_balance_stored(user), m.total_borrows))

    def repay(self, user: str, symbol: str, amount: Optional[int]) -> int:
        self._begin()
        self._accrue(symbol)
        m = self.comp.markets[symbol]
        paid = self.comp.repay(user, symbol, amount)
        self._cash(symbol, user, self.ctokens[symbol]["address"], paid)
        self.chain.log(self.ctokens[symbol]["address"], K["repay"], data=words(aword(user), aword(user), paid, m.borrow_balance_stored(user), m.total_borrows))
        return paid

    def liquidate(self, liquidator: str, borrower: str, borrowed: str, collateral: str, repay_amount: int):
        self._begin()
        self._accrue(borrowed)
        if collateral != borrowed:
            self._accrue(collateral)
        mb, mc = self.comp.markets[borrowed], self.comp.markets[collateral]
        b_addr, c_addr = self.ctokens[borrowed]["address"], self.ctokens[collateral]["address"]
        reserves_before, borrower_tokens = mc.total_reserves, mc.account_tokens.get(borrower, 0)
        liq_before = mc.account_tokens.get(liquidator, 0)
        repaid, seized = self.comp.liquidate(liquidator, borrower, borrowed, collateral, repay_amount)
        self._cash(borrowed, liquidator, b_addr, repaid)
        self.chain.log(b_addr, K["repay"], data=words(aword(liquidator), aword(borrower), repaid, mb.borrow_balance_stored(borrower), mb.total_borrows))
        to_liquidator = mc.account_tokens.get(liquidator, 0) - liq_before
        to_protocol = seized - to_liquidator
        assert borrower_tokens - mc.account_tokens.get(borrower, 0) == seized
        self.chain.log(c_addr, K["transfer"], pad(borrower), pad(liquidator), data=words(to_liquidator))
        if to_protocol:
            self.chain.log(c_addr, K["transfer"], pad(borrower), pad(c_addr), data=words(to_protocol))
            self.chain.log(c_addr, K["res_add"], data=words(aword(c_addr), mc.total_reserves - reserves_before, mc.total_reserves))
        self.chain.log(b_addr, K["liq"], data=words(aword(liquidator), aword(borrower), repaid, aword(c_addr), seized))
        return repaid, seized

    def mine(self, blocks: int) -> None:
        self.chain.mine(13 * blocks)
        self.comp.block = self.chain.block


def aave_scenario(log_underlying: bool = False) -> LoggedAave:
    """A small market with every event kind the chain module reads: deposits,
    variable and stable borrows, repayments, a flash loan, time passing, a
    feed migration, price drops and seven liquidations (plain, capped by the
    collateral, paid in aTokens, stable debt, two in one transaction)."""
    w = LoggedAave(log_underlying=log_underlying)
    u = [addr(0x1000 + i) for i in range(8)]
    eth = 10**18
    w.list_reserve("WETH", 18, 8000, 8250, 10500, underlying=WETH)
    w.list_reserve("USDC", 6, 8000, 8500, 10500, stable=True)
    w.list_reserve("DAI", 18, 7500, 8000, 10500, stable=True)
    w.list_reserve("LINK", 18, 7000, 7500, 11000)
    w.set_price("WETH", eth)
    w.set_price("USDC", 5 * 10**14)                      # 2,000 USD per ETH
    w.set_price("DAI", 5 * 10**14)
    w.set_price("LINK", 10**16)
    w.mine(60)
    w.deposit(u[0], "USDC", 3_000_000 * 10**6)
    w.deposit(u[0], "DAI", 2_000_000 * eth)
    w.deposit(u[0], "WETH", 500 * eth)
    w.deposit(u[1], "WETH", 100 * eth)
    w.deposit(u[2], "LINK", 20_000 * eth)
    w.deposit(u[3], "WETH", 50 * eth)
    w.deposit(u[4], "LINK", 5_000 * eth)
    w.deposit(u[5], "WETH", 30 * eth)
    w.deposit(u[5], "LINK", 1_000 * eth)
    w.mine(600)
    w.borrow(u[1], "USDC", 150_000 * 10**6)
    w.borrow(u[2], "DAI", 250_000 * eth)
    w.borrow(u[3], "USDC", 40_000 * 10**6, stable=True)
    w.borrow(u[3], "DAI", 35_000 * eth)
    w.borrow(u[4], "USDC", 60_000 * 10**6)
    w.borrow(u[5], "DAI", 50_000 * eth, stable=True)
    w.mine(86_400 * 20)
    w.repay(u[1], "USDC", 5_000 * 10**6)
    w.borrow(u[1], "USDC", 2_000 * 10**6)
    w.flashloan(u[6], "USDC", 500_000 * 10**6, 450 * 10**6)
    w.mine(86_400 * 15)
    w.repay(u[3], "USDC", 1_000 * 10**6, stable=True)
    w.repay(u[5], "DAI", 10**15, stable=True)                                     # less than the interest accrued: the debt token logs a Mint
    w.deposit(u[6], "DAI", 10_000 * eth)
    w.withdraw(u[6], "DAI", 4_000 * eth)
    w.mine(86_400 * 30)
    # the LINK feed moves to a new aggregator; for a while both answer
    old = w.aggregator[w.a("LINK")][0]
    new = w.new_aggregator("LINK")
    w.mine(3_600)
    w.set_price("LINK", 99 * 10**14, aggregator=old)
    w.set_price("LINK", 6 * 10**15, aggregator=new)       # the proxy now reads the new aggregator
    w.mine(120)
    w.liquidate(u[7], "LINK", "DAI", u[2], 50_000 * eth)                         # plain
    w.liquidate(u[7], "LINK", "USDC", u[4], UINT)                                 # capped by the close factor
    w.mine(300)
    w.set_price("USDC", 9 * 10**14)                      # ETH falls to about 1,111 USD
    w.set_price("DAI", 9 * 10**14)
    w.mine(60)
    w.liquidate(u[7], "WETH", "USDC", u[1], 20_000 * 10**6, receive_atoken=True)  # paid in aTokens
    w.liquidate(u[7], "WETH", "USDC", u[3], UINT, approval=True)                  # stable debt
    w.liquidate(u[7], "WETH", "DAI", u[3], UINT, new_tx=False)                    # second call in the same transaction
    w.liquidate(u[7], "LINK", "DAI", u[5], UINT)                                  # takes the whole LINK collateral
    w.mine(86_400)
    w.liquidate(u[7], "WETH", "DAI", u[5], 1_000 * eth)
    w.repay(u[2], "DAI", None)
    w.withdraw(u[0], "WETH", 10 * eth)
    return w


def compound_scenario(protocol_seize_share: int = 28 * 10**15, legacy: tuple = ()) -> LoggedCompound:
    """Four markets, supplies, borrows, accruals over time, a price fall and
    five liquidations, one of them inside a single market. Markets named in
    `legacy` log like the 2019 cTokens."""
    w = LoggedCompound()
    u = [addr(0x2000 + i) for i in range(8)]
    e = 10**18
    for sym, dec, cf in (("cETH", 18, 75 * 10**16), ("cUSDC", 6, 80 * 10**16), ("cDAI", 18, 75 * 10**16), ("cWBTC", 8, 65 * 10**16)):
        w.list_market(sym, dec, cf, protocol_seize_share=protocol_seize_share, legacy=sym in legacy)
    w.set_price("cETH", 2_000 * 10**6)
    w.set_price("cUSDC", 10**6)
    w.set_price("cDAI", 1_001_000)
    w.set_price("cWBTC", 30_000 * 10**6)
    w.mine(10)
    w.mint(u[0], "cUSDC", 5_000_000 * 10**6)
    w.mint(u[0], "cDAI", 5_000_000 * e)
    w.mint(u[0], "cETH", 1_000 * e)
    w.mint(u[1], "cETH", 100 * e)
    w.mint(u[2], "cWBTC", 10 * 10**8)
    w.mint(u[3], "cETH", 50 * e)
    w.mint(u[4], "cDAI", 200_000 * e)
    for user, syms in ((u[1], ("cETH", "cUSDC")), (u[2], ("cWBTC", "cDAI")), (u[3], ("cETH", "cDAI", "cUSDC")), (u[4], ("cDAI",)), (u[0], ("cUSDC",))):
        for s in syms:
            w.enter(user, s)
    w.mine(100)
    w.borrow(u[1], "cUSDC", 140_000 * 10**6)
    w.borrow(u[2], "cDAI", 180_000 * e)
    w.borrow(u[3], "cDAI", 40_000 * e)
    w.borrow(u[3], "cUSDC", 30_000 * 10**6)
    w.borrow(u[4], "cDAI", 149_800 * e)
    w.mine(200_000)
    w.repay(u[1], "cUSDC", 3_000 * 10**6)
    w.redeem(u[0], "cDAI", 10**12)
    w.redeem_underlying(u[0], "cUSDC", 1_234_567_891)                             # the amount is named, the cTokens follow
    w.enter(u[5], "cWBTC")
    w.exit(u[5], "cWBTC")                                                        # entered and left again: not a member any more
    w.add_reserves(u[6], "cDAI", 777 * e)
    w.reduce_reserves(u[6], "cDAI", 500 * e)
    if "cUSDC" in legacy:
        w.donate(u[6], "cUSDC", 9_991_544)                                        # a stray transfer, as cUSDC received in 2019
    w.mint(u[5], "cUSDC", 1_000 * 10**6)
    w.mine(300_000)
    w.set_price("cETH", 1_500 * 10**6)
    w.set_price("cWBTC", 22_000 * 10**6)
    w.mine(5)
    w.liquidate(u[7], u[1], "cUSDC", "cETH", 30_000 * 10**6)
    w.liquidate(u[7], u[2], "cDAI", "cWBTC", 50_000 * e)
    w.liquidate(u[7], u[3], "cDAI", "cETH", 10_000 * e)
    w.mine(400_000)
    w.liquidate(u[7], u[4], "cDAI", "cDAI", 20_000 * e)                           # borrowed and seized in one market
    w.liquidate(u[7], u[3], "cUSDC", "cETH", 5_000 * 10**6)
    w.repay(u[2], "cDAI", 1_000 * e)
    return w
