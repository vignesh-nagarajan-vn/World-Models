"""History replay harness for the exact protocol layer (W1 validation).

Feeds a timestamped event stream through the exact engine and checks every
on-chain liquidation against what the rules say must have happened:

  Aave v2 `LiquidationCall`:  the user was liquidatable (HF < 1), the debt
      covered is at most the close factor times the user's debt in that asset,
      and `liquidatedCollateralAmount` equals the contract formula to the wei.
  Compound v2 `LiquidateBorrow`: the borrower had a shortfall, `repayAmount`
      is at most closeFactor * borrowBalance, and `seizeTokens` equals
      liquidateCalculateSeizeTokens to the unit.
  Compound v2 `AccrueInterest` (optional): borrowIndex and totalBorrows after
      accrual match the engine, which checks the interest-rate model.

Event schema: a list (or JSON lines) of dicts with at least
  {"protocol": "aave_v2" | "compound_v2", "block": int, "timestamp": int, "type": str, ...}
ordered by (block, log_index). Types and fields:

  aave_v2:   reserve_init(asset, decimals, ltv, lt, bonus, reserve_factor, strategy{...})
             price(asset, price)            oracle quote, wei of ETH per 10**decimals
             param(parameter, asset, new)   ltv | liquidation_threshold | liquidation_bonus | reserve_factor |
                                            collateral_configuration (new = {ltv, liquidation_threshold,
                                            liquidation_bonus}, applied together as the contract does)
             deposit(user, asset, amount)   withdraw(user, asset, amount|null)
             borrow(user, asset, amount, rate_mode)   repay(user, asset, amount|null, rate_mode)
             set_collateral(user, asset, use)   flashloan(asset, premium)
             liquidation_call(user, collateral_asset, debt_asset, debt_to_cover,
                              liquidated_collateral_amount, liquidator, receive_atoken)
  compound_v2: market_init(symbol, decimals, initial_exchange_rate, reserve_factor,
                           collateral_factor, model{...}, protocol_seize_share)
             price(symbol, price)           getUnderlyingPrice mantissa
             param(parameter, symbol, new)  collateral_factor | reserve_factor | borrow_cap |
                                            close_factor | liquidation_incentive | rate_per_block
             mint(user, symbol, amount)     redeem(user, symbol, tokens|amount)
             borrow(user, symbol, amount)   repay(user, symbol, amount|null, borrower)
             enter_market(user, symbol)     exit_market(user, symbol)
             accrue(symbol, borrow_index, total_borrows)      consistency check
             add_reserves / reduce_reserves(symbol, amount)   borrow_paused(symbol, state)
             exp_rounding(state)   CarefulMath-era Comptroller rounding (True before the ExponentialNoError upgrade)
             liquidate(liquidator, borrower, borrowed, collateral, repay_amount, seize_tokens)

Where the chain data comes from is a D1 decision (archive node, Dune, The
Graph, BigQuery). `docs/W1_protocol_layer.md` lists the exact fields each
source must provide. In this session no chain host was reachable, so the
harness is validated on engine-generated histories (`tests/test_replay.py`)
and the real replay remains to be run once data access exists.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from .aave_v2 import AaveV2Pool, ReserveConfig, RateStrategy, AaveError, RATE_MODE_VARIABLE
from .compound_v2 import CompoundV2, CToken, JumpRateModel, WhitePaperModel, WhitePaperModel2019, FixedRateModel, CompoundError
from .fixedpoint import EXP_SCALE


@dataclass
class LiquidationCheck:
    block: int
    protocol: str
    user: str
    eligible: bool
    close_factor_ok: bool
    amount_match: bool
    expected_amount: int
    observed_amount: int
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.eligible and self.close_factor_ok and self.amount_match


@dataclass
class ReplayReport:
    events: int = 0
    liquidations: List[LiquidationCheck] = field(default_factory=list)
    accrual_checks: int = 0
    accrual_mismatches: List[dict] = field(default_factory=list)
    errors: List[dict] = field(default_factory=list)

    def summary(self) -> dict:
        n = len(self.liquidations)
        return {"events": self.events, "liquidations": n,
                "eligible": sum(l.eligible for l in self.liquidations),
                "close_factor_ok": sum(l.close_factor_ok for l in self.liquidations),
                "amount_match": sum(l.amount_match for l in self.liquidations),
                "all_ok": sum(l.ok for l in self.liquidations),
                "match_rate": (sum(l.ok for l in self.liquidations) / n) if n else None,
                "accrual_checks": self.accrual_checks, "accrual_mismatches": len(self.accrual_mismatches),
                "errors": len(self.errors)}


def _strategy(d: dict) -> RateStrategy:
    return RateStrategy(int(d["optimal_utilization"]), int(d["base_variable_rate"]), int(d["variable_slope1"]),
                        int(d["variable_slope2"]), int(d.get("stable_slope1", 0)), int(d.get("stable_slope2", 0)),
                        int(d.get("market_borrow_rate", 0)))


def _model(d: dict):
    kind = d.get("kind", "jump_v2")
    if kind == "whitepaper":
        return WhitePaperModel(int(d["base_rate_per_block"]), int(d["multiplier_per_block"]))
    if kind == "whitepaper_2019":
        return WhitePaperModel2019(int(d["base_rate_per_year"]), int(d["multiplier_per_year"]), int(d.get("blocks_per_year", 2_102_400)))
    if kind == "fixed":
        return FixedRateModel(int(d["rate_per_block"]))
    return JumpRateModel(int(d["base_rate_per_block"]), int(d["multiplier_per_block"]),
                         int(d["jump_multiplier_per_block"]), int(d["kink"]))


class Replayer:
    def __init__(self, aave: Optional[AaveV2Pool] = None, compound: Optional[CompoundV2] = None,
                 stop_on_error: bool = False):
        self.aave = aave or AaveV2Pool()
        self.comp = compound or CompoundV2()
        self.stop_on_error = stop_on_error
        self.report = ReplayReport()

    def run(self, events: Iterable[dict]) -> ReplayReport:
        for ev in events:
            self.report.events += 1
            try:
                if ev["protocol"] == "aave_v2":
                    self._aave(ev)
                elif ev["protocol"] == "compound_v2":
                    self._compound(ev)
                else:
                    raise ValueError(f"unknown protocol {ev['protocol']}")
            except (AaveError, CompoundError, KeyError, ValueError, ArithmeticError) as e:
                self.report.errors.append({"event": ev, "error": repr(e)})
                if self.stop_on_error:
                    raise
        return self.report

    @classmethod
    def from_jsonl(cls, path: str, **kw) -> "ReplayReport":
        r = cls(**kw)
        with open(path) as f:
            return r.run(json.loads(line) for line in f if line.strip())

    # ---- Aave v2 ------------------------------------------------------------
    def _aave(self, ev: dict) -> None:
        p = self.aave
        p.now = int(ev["timestamp"])
        t = ev["type"]
        if t == "reserve_init":
            cfg = ReserveConfig(int(ev["decimals"]), int(ev["ltv"]), int(ev["lt"]), int(ev["bonus"]), int(ev.get("reserve_factor", 0)),
                                bool(ev.get("borrowing_enabled", True)), bool(ev.get("stable_borrowing_enabled", False)))
            p.init_reserve(ev["asset"], cfg, _strategy(ev["strategy"]))
        elif t == "price":
            p.set_price(ev["asset"], int(ev["price"]))
        elif t == "param":
            c = p.reserves[ev["asset"]].config
            new = int(ev["new"]) if not isinstance(ev["new"], dict) else None
            if ev["parameter"] == "ltv":
                p.configure_collateral(ev["asset"], new, c.liquidation_threshold_bps, c.liquidation_bonus_bps)
            elif ev["parameter"] == "liquidation_threshold":
                p.configure_collateral(ev["asset"], c.ltv_bps, new, c.liquidation_bonus_bps)
            elif ev["parameter"] == "liquidation_bonus":
                p.configure_collateral(ev["asset"], c.ltv_bps, c.liquidation_threshold_bps, new)
            elif ev["parameter"] == "reserve_factor":
                p.set_reserve_factor(ev["asset"], new)
            elif ev["parameter"] == "collateral_configuration":
                # one CollateralConfigurationChanged log: the three values change
                # together, and the contract validates them only as a set
                n = ev["new"]
                p.configure_collateral(ev["asset"], int(n["ltv"]), int(n["liquidation_threshold"]), int(n["liquidation_bonus"]))
            elif ev["parameter"] == "strategy":
                p.set_strategy(ev["asset"], _strategy(ev["new"]))
            else:
                raise ValueError(f"unknown parameter {ev['parameter']}")
        elif t == "deposit":
            p.deposit(ev["user"], ev["asset"], int(ev["amount"]), ev.get("on_behalf_of"))
        elif t == "withdraw":
            p.withdraw(ev["user"], ev["asset"], None if ev.get("amount") is None else int(ev["amount"]))
        elif t == "borrow":
            p.borrow(ev["user"], ev["asset"], int(ev["amount"]), int(ev.get("rate_mode", RATE_MODE_VARIABLE)))
        elif t == "repay":
            p.repay(ev["user"], ev["asset"], None if ev.get("amount") is None else int(ev["amount"]),
                    int(ev.get("rate_mode", RATE_MODE_VARIABLE)), ev.get("on_behalf_of"))
        elif t == "set_collateral":
            p.set_user_use_reserve_as_collateral(ev["user"], ev["asset"], bool(ev["use"]))
        elif t == "flashloan":
            p.flashloan_premium(ev["asset"], int(ev["premium"]))
        elif t == "liquidation_call":
            self._check_aave_liquidation(ev)
        else:
            raise ValueError(f"unknown aave event {t}")

    def _check_aave_liquidation(self, ev: dict) -> None:
        p = self.aave
        user, ca, da = ev["user"], ev["collateral_asset"], ev["debt_asset"]
        cover = int(ev["debt_to_cover"])
        observed = int(ev["liquidated_collateral_amount"])
        # The event's debtToCover is the contract's *adjusted* amount. When the
        # collateral cap bound, the caller's input was larger and the seized
        # collateral is the user's whole balance; replaying the adjusted amount
        # would undershoot by rounding. So try the recorded amount first, then
        # the caller's input if recorded (`debt_to_cover_input`), then "all".
        candidates = [cover]
        if ev.get("debt_to_cover_input") is not None:
            candidates.append(int(ev["debt_to_cover_input"]))
        candidates.append(2**256 - 1)
        err = actual = max_coll = hf = None
        for cand in candidates:
            err, actual, max_coll, hf = p.preview_liquidation(ca, da, user, cand)
            cover_used = cand
            if err is not None or (actual == cover and max_coll == observed):
                break
        eligible = err is None
        dr = p.reserves[da]
        debt = dr.stable_debt_balance(user, p.now) + dr.variable_debt_balance(user, p.now)
        # on-chain debtToCover is the *actual* amount in the event, so it must
        # not exceed the close factor cap
        from .fixedpoint import percent_mul
        from .aave_v2 import LIQUIDATION_CLOSE_FACTOR_PERCENT
        cf_ok = cover <= percent_mul(debt, LIQUIDATION_CLOSE_FACTOR_PERCENT) + 1
        chk = LiquidationCheck(int(ev["block"]), "aave_v2", user, eligible, cf_ok, (err is None and max_coll == observed and actual == cover),
                               max_coll, observed, err or "")
        self.report.liquidations.append(chk)
        if err is None:
            p.liquidation_call(ev.get("liquidator", "liquidator"), ca, da, user, cover_used, bool(ev.get("receive_atoken", False)))
        else:
            self.report.errors.append({"event": ev, "error": err})

    # ---- Compound v2 ----------------------------------------------------------
    def _compound(self, ev: dict) -> None:
        c = self.comp
        c.block = int(ev["block"])
        t = ev["type"]
        if t == "market_init":
            tok = CToken(ev["symbol"], int(ev["decimals"]), _model(ev["model"]), int(ev["initial_exchange_rate"]),
                         int(ev.get("reserve_factor", 0)), int(ev.get("protocol_seize_share", 28 * 10**15)))
            c.list_market(tok)
            if "collateral_factor" in ev and "price" in ev:
                c.set_price(ev["symbol"], int(ev["price"]))
                c.set_collateral_factor(ev["symbol"], int(ev["collateral_factor"]))
        elif t == "price":
            c.set_price(ev["symbol"], int(ev["price"]))
        elif t == "param":
            prm = ev["parameter"]
            if prm == "collateral_factor":
                c.set_collateral_factor(ev["symbol"], int(ev["new"]))
            elif prm == "reserve_factor":
                c.set_reserve_factor(ev["symbol"], int(ev["new"]))
            elif prm == "borrow_cap":
                c.set_borrow_cap(ev["symbol"], int(ev["new"]))
            elif prm == "close_factor":
                c.set_close_factor(int(ev["new"]))
            elif prm == "liquidation_incentive":
                c.set_liquidation_incentive(int(ev["new"]))
            elif prm == "rate_model":
                c.set_interest_rate_model(ev["symbol"], _model(ev["new"]))
            elif prm == "rate_per_block":
                c.set_interest_rate_model(ev["symbol"], FixedRateModel(int(ev["new"])))
            else:
                raise ValueError(f"unknown parameter {prm}")
        elif t == "mint":
            c.mint(ev["user"], ev["symbol"], int(ev["amount"]))
        elif t == "redeem":
            c.redeem(ev["user"], ev["symbol"], int(ev.get("tokens", 0)), int(ev.get("amount", 0)))
        elif t == "borrow":
            c.borrow(ev["user"], ev["symbol"], int(ev["amount"]))
        elif t == "repay":
            c.repay(ev["user"], ev["symbol"], None if ev.get("amount") is None else int(ev["amount"]), ev.get("borrower"))
        elif t == "enter_market":
            c.enter_market(ev["user"], ev["symbol"])
        elif t == "add_reserves":
            c.add_reserves(ev["symbol"], int(ev["amount"]))
        elif t == "reduce_reserves":
            c.reduce_reserves(ev["symbol"], int(ev["amount"]))
        elif t == "borrow_paused":
            c.set_borrow_paused(ev["symbol"], bool(ev["state"]))
        elif t == "exp_rounding":
            c.exp_rounding = bool(ev["state"])
        elif t == "exit_market":
            c.exit_market(ev["user"], ev["symbol"])
        elif t == "accrue":
            m = c.markets[ev["symbol"]]
            m.accrue_interest(c.block)
            self.report.accrual_checks += 1
            if m.borrow_index != int(ev["borrow_index"]) or m.total_borrows != int(ev["total_borrows"]):
                self.report.accrual_mismatches.append({"block": c.block, "symbol": ev["symbol"],
                                                       "engine": (m.borrow_index, m.total_borrows),
                                                       "chain": (int(ev["borrow_index"]), int(ev["total_borrows"]))})
        elif t == "liquidate":
            self._check_compound_liquidation(ev)
        else:
            raise ValueError(f"unknown compound event {t}")

    def _check_compound_liquidation(self, ev: dict) -> None:
        c = self.comp
        borrower, borrowed, coll = ev["borrower"], ev["borrowed"], ev["collateral"]
        repay, observed = int(ev["repay_amount"]), int(ev["seize_tokens"])
        err, actual, seize, shortfall = c.preview_liquidation(borrower, borrowed, coll, repay)
        eligible = err != "INSUFFICIENT_SHORTFALL" and shortfall > 0
        cf_ok = err != "TOO_MUCH_REPAY"
        chk = LiquidationCheck(int(ev["block"]), "compound_v2", borrower, eligible, cf_ok,
                               err is None and seize == observed, seize, observed, err or "")
        self.report.liquidations.append(chk)
        if err is None:
            c.liquidate(ev.get("liquidator", "liquidator"), borrower, borrowed, coll, repay)
        else:
            self.report.errors.append({"event": ev, "error": err})
