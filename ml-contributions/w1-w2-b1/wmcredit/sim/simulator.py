"""The composed world: exact-rule protocol layer (float fast path) + agent
policies + exogenous inputs, stepped forward in time. The same simulator runs
the synthetic ground truth (hand-set policies), the learned world model
(fitted policies and gate), the hand-coded ABM baseline (rule policies) and the
single-aggregate-borrower ablation (one position). Policies are objects with
the interfaces documented in `wmcredit/agents/`.

Step order (one step = `dt` years, default one hour):
  1. exogenous inputs x_t are read; USDC oracle price = 1 + peg
  2. interest accrues on debt at the current variable rate
  3. borrowers act (top up, repay, borrow, withdraw, nothing) on z_t and gated x_t
  4. CEX price moves: exogenous innovation (vol from the price process) plus
     the permanent impact of the previous step's arbitrage flow
  5. oracle (Chainlink-like) = CEX price; eligibility is recomputed
  6. liquidators act on eligible positions; seized collateral is sold on the DEX
  7. the arbitrageur trades the DEX toward the CEX price; its CEX leg becomes
     next step's permanent impact
  8. rates update from utilization; aggregates and events are logged

Logged outputs: per-address observations and actions (training data for W2),
liquidation events (for Hawkes, cascades), and aggregate series (for the
aggregate baselines).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..protocol import fast
from ..agents.features import position_features, Z_DIM
from ..agents.flow_sizes import apply_flows
from .amm import ConstantProductPool

ETH, USDC = 0, 1
ACTIONS = ["nothing", "top_up", "repay", "borrow", "withdraw"]
N_ACTIONS = len(ACTIONS)


@dataclass
class WorldConfig:
    dt: float = 1.0 / 8760.0            # one hour in years
    lp_supply_usdc: float = 0.0         # liquidity supplied by non-borrowers (set from the book)
    dex_eth_reserve: float = 20_000.0   # DEX depth
    max_steps_history: int = 100_000


@dataclass
class WorldState:
    collateral: np.ndarray             # [n, 2]
    debt: np.ndarray                   # [n, 2]
    price: np.ndarray                  # oracle prices, [2]
    cex_price: float
    dex: ConstantProductPool
    params: fast.MarketParams
    lp_supply: float
    t: int = 0
    pending_cex_flow: float = 0.0      # ETH sold at the CEX by arbitrage last step
    last_ret: float = 0.0
    bad_debt: float = 0.0

    def copy(self) -> "WorldState":
        return WorldState(self.collateral.copy(), self.debt.copy(), self.price.copy(), self.cex_price,
                          ConstantProductPool(self.dex.x, self.dex.y, self.dex.fee), self.params.copy(),
                          self.lp_supply, self.t, self.pending_cex_flow, self.last_ret, self.bad_debt)

    @property
    def n(self) -> int:
        return self.collateral.shape[0]

    def utilization(self) -> float:
        borrowed = self.debt[:, USDC].sum()
        return fast.utilization(np.array([borrowed]), np.array([max(self.lp_supply - borrowed, 0.0)]))[0]


@dataclass
class StepLog:
    t: int
    z: np.ndarray                      # [n, Z_DIM] before borrower actions
    x: np.ndarray                      # exogenous inputs [6]
    action: np.ndarray                 # [n] int
    frac: np.ndarray                   # [n] amount fraction
    eligible: np.ndarray               # [n] bool after the price move
    liquidated: np.ndarray             # [n] bool
    liq_inputs: np.ndarray             # [n, 2] (gross bonus value net of slippage, USD gas cost per gas unit) for eligible positions
    arb_flow_in: float                 # ETH sold at the CEX by last step's arbitrage, per unit DEX reserve
    liq_volume: float                  # USD value of debt repaid by liquidation
    liq_collateral: float              # ETH sold
    n_liq: int
    ret: float
    cex_price: float
    dex_gap: float
    arb_trade: float
    dex_log_move: float                # log DEX price move caused by the arbitrage leg
    utilization: float
    borrow_rate: float
    total_debt: float
    total_collateral_value: float
    bad_debt: float
    hf_quantiles: np.ndarray
    # raw protocol inputs and outputs at the eligibility check, kept so a
    # learned protocol layer can be fitted from observed rule behaviour
    # (protocol/learned.py). Optional: older logs do not carry them.
    lev: Optional[np.ndarray] = None       # [n] debt value / collateral value when eligibility was decided (nan without debt)
    liq_frac: Optional[np.ndarray] = None  # [n] share of the position's debt repaid by its liquidation (nan if not liquidated)


class Simulator:
    def __init__(self, cfg: WorldConfig, borrower, liquidator, arbitrageur, price_process, gate=None):
        self.cfg = cfg
        self.borrower = borrower
        self.liquidator = liquidator
        self.arbitrageur = arbitrageur
        self.price_process = price_process
        self.gate = gate                 # maps x[6] -> per-consumer gated x; None = no inputs

    # ---- helpers ------------------------------------------------------------
    def rates(self, state: WorldState):
        u = state.utilization()
        var, liq = fast.aave_rates(np.array([u]), state.params)
        return float(u), float(var[0]), float(liq[0])

    def features(self, state: WorldState) -> np.ndarray:
        u, br, sr = self.rates(state)
        return position_features(state.collateral, state.debt, state.price, state.params, br, sr, u, state.last_ret)

    def gated(self, x: np.ndarray, consumer: str) -> np.ndarray:
        if self.gate is None:
            return np.zeros(0)
        return self.gate.apply(x, consumer)

    # ---- one step -----------------------------------------------------------
    def step(self, state: WorldState, x: np.ndarray, rng: np.random.Generator, record: bool = True) -> Optional[StepLog]:
        cfg, p = self.cfg, state.params
        n = state.n
        # 1. exogenous: USDC oracle price from the peg
        state.price[USDC] = 1.0 + float(x[1])
        # 2. interest accrual: accrued interest is owed to suppliers (Aave mints
        #    the reserve-factor share to the treasury as aTokens), so total supply
        #    grows with it and pool cash is unchanged
        u, br, sr = self.rates(state)
        interest = float(state.debt[:, USDC].sum() * br * cfg.dt)
        state.debt[:, USDC] *= (1.0 + br * cfg.dt)
        state.lp_supply += interest
        # 3. borrowers
        z = self.features(state)
        xb = self.gated(x, "borrower")
        action, frac = self.borrower.act(z, xb, rng)
        sizes = getattr(self.borrower, "sizes", None)
        if sizes is None:
            self._apply_borrower_actions(state, action, frac)
        else:                                                # real data: net daily flows (agents/flow_sizes.py)
            apply_flows(state, action, sizes, rng)
        # 4. CEX price move: exogenous innovation plus the permanent impact of
        #    last step's arbitrage flow (both inside the price process)
        xp = self.gated(x, "price")
        flow = state.pending_cex_flow / cfg.dex_eth_reserve
        ret = float(self.price_process.sample(xp, flow, rng))
        state.cex_price *= np.exp(ret)
        state.last_ret = ret
        state.pending_cex_flow = 0.0
        # 5. oracle = CEX
        state.price[ETH] = state.cex_price
        hf = fast.health_factor(state.collateral, state.debt, state.price, p.lt)
        eligible = (hf < 1.0) & ((state.debt[:, USDC] > 0) | (state.debt[:, ETH] > 0))
        cv_e = fast.collateral_value(state.collateral, state.price)
        dv_e = fast.debt_value(state.debt, state.price)
        with np.errstate(divide="ignore", invalid="ignore"):
            lev = np.where((dv_e > 0) & (cv_e > 0), dv_e / np.where(cv_e > 0, cv_e, 1.0), np.nan)
        liq_frac = np.full(n, np.nan)
        # 6. liquidators
        xl = self.gated(x, "liquidator")
        gas_price_gwei = float(np.exp(x[0]))
        gas_usd_per_unit = gas_price_gwei * 1e-9 * state.cex_price     # USD per unit of gas
        liquidated = np.zeros(n, bool)
        liq_inputs = np.full((n, 2), np.nan)
        liq_volume = liq_coll = 0.0
        if eligible.any():
            idx = np.flatnonzero(eligible)
            # liquidations land one at a time; each sale moves the DEX and the
            # next liquidator sees the new slippage (capacity limited by DEX depth)
            for i in idx:
                if state.debt[i, USDC] <= 0 < state.debt[i, ETH]:
                    # ETH debt against ETH collateral (the real-data collapse's volatile loops): repaid in kind, the
                    # liquidator keeps the bonus in ETH and sells nothing into the pool
                    d_eth = min(p.close_factor * state.debt[i, ETH], state.collateral[i, ETH] / (1.0 + p.bonus[ETH]))
                    net = d_eth * p.bonus[ETH] * state.price[ETH]
                    liq_inputs[i] = (net, gas_usd_per_unit)
                    if d_eth <= 0 or not self.liquidator.decide(net, gas_usd_per_unit, xl, rng):
                        continue
                    debt_before = float(state.debt[i, ETH])
                    state.debt[i, ETH] -= d_eth
                    state.collateral[i, ETH] -= d_eth * (1.0 + p.bonus[ETH])
                    liq_volume += float(d_eth * state.price[ETH])
                    liquidated[i] = True
                    liq_frac[i] = d_eth / debt_before if debt_before > 0 else np.nan
                    continue
                net, d = self.liquidator.profit_inputs(i, state, gas_usd_per_unit)
                liq_inputs[i] = (net, gas_usd_per_unit)
                if d <= 0:
                    continue
                if self.liquidator.decide(net, gas_usd_per_unit, xl, rng):
                    debt_before = float(state.debt[i, USDC])
                    repaid, seized = fast.apply_liquidation(state.collateral, state.debt, state.price, p.bonus,
                                                            np.array([i]), USDC, ETH, np.array([d]))
                    state.dex.sell(float(seized[0]))      # forced sale on the DEX
                    liq_volume += float(repaid[0] * state.price[USDC])
                    liq_coll += float(seized[0])
                    liquidated[i] = True
                    liq_frac[i] = float(repaid[0]) / debt_before if debt_before > 0 else np.nan
        # bad debt: positions whose collateral no longer covers debt
        cv = fast.collateral_value(state.collateral, state.price)
        dv = fast.debt_value(state.debt, state.price)
        underwater = (dv > cv) & (dv > 0)
        if underwater.any():
            loss = float((dv - cv)[underwater].sum())
            state.bad_debt += loss
            # write off: the protocol socialises the loss (debt and collateral
            # cleared); suppliers take the haircut, so the written-off debt does
            # not become borrowable cash
            state.lp_supply = max(state.lp_supply - loss, 0.0)
            state.debt[underwater] = 0.0
            state.collateral[underwater] = 0.0
            cv = fast.collateral_value(state.collateral, state.price)
            dv = fast.debt_value(state.debt, state.price)
        # 7. arbitrage DEX <-> CEX
        xa = self.gated(x, "arbitrageur")
        gap = float(np.log(state.dex.price / state.cex_price))
        p_dex_before = state.dex.price
        arb_trade = self.arbitrageur.act(gap, state, gas_price_gwei, xa, rng)   # ETH bought (+) on DEX
        dex_log_move = float(np.log(state.dex.price / p_dex_before))             # realised DEX move of the arbitrage leg
        state.pending_cex_flow = arb_trade                                       # sold at the CEX
        # 8. aggregates
        u2, br2, _ = self.rates(state)
        state.t += 1
        if not record:
            return None
        hfq = np.quantile(np.where(np.isfinite(hf), hf, 10.0), [0.05, 0.25, 0.5]) if n else np.zeros(3)
        return StepLog(state.t, z, x.copy(), action, frac, eligible, liquidated, liq_inputs, flow, liq_volume, liq_coll,
                       int(liquidated.sum()), ret, state.cex_price, gap, arb_trade, dex_log_move, u2, br2,
                       float(dv.sum()), float(cv.sum()), state.bad_debt, hfq, lev, liq_frac)

    def _apply_borrower_actions(self, state: WorldState, action: np.ndarray, frac: np.ndarray) -> None:
        p = state.params
        C, D, price = state.collateral, state.debt, state.price
        cv = fast.collateral_value(C, price)
        dv = fast.debt_value(D, price)
        # top up: add a fraction of current collateral
        m = action == 1
        C[m, ETH] += frac[m] * np.maximum(C[m, ETH], 1e-9)
        # repay: a fraction of debt (both columns; the synthetic world has no ETH debt)
        m = action == 2
        D[m] -= frac[m, None] * D[m]
        # borrow: a fraction of the LTV headroom, if positive and liquidity allows
        m = action == 3
        if m.any():
            head = np.maximum((C[m] * price * p.ltv).sum(1) - dv[m], 0.0)
            amt = frac[m] * head / price[USDC]
            avail = max(state.lp_supply - D[:, USDC].sum(), 0.0)
            scale = 1.0 if amt.sum() <= avail else avail / max(amt.sum(), 1e-12)
            D[m, USDC] += amt * scale
        # withdraw: a fraction of withdrawable collateral keeping HF >= 1 under the LTV rule
        m = action == 4
        if m.any():
            dv_m = dv[m]
            max_coll_value_needed = dv_m / np.maximum(p.ltv[ETH], 1e-9)
            withdrawable = np.maximum(C[m, ETH] - max_coll_value_needed / price[ETH], 0.0)
            C[m, ETH] -= frac[m] * withdrawable

    # ---- rollouts -------------------------------------------------------------
    def run(self, state: WorldState, X: np.ndarray, rng: np.random.Generator, record: bool = True) -> List[StepLog]:
        if hasattr(self.price_process, "reset"):
            self.price_process.reset()
        logs = []
        for t in range(X.shape[0]):
            lg = self.step(state, X[t], rng, record)
            if record:
                logs.append(lg)
        return logs


# ---- views over logs ---------------------------------------------------------
AGG_NAMES = ["liq_volume", "n_liq", "ret", "dex_gap", "utilization", "borrow_rate", "total_debt",
             "total_collateral_value", "bad_debt", "hf_q05", "hf_q25", "hf_q50", "liq_collateral", "arb_trade", "arb_flow_in"]


def aggregates(logs: List[StepLog]) -> np.ndarray:
    return np.array([[l.liq_volume, l.n_liq, l.ret, l.dex_gap, l.utilization, l.borrow_rate, l.total_debt,
                      l.total_collateral_value, l.bad_debt, *l.hf_quantiles, l.liq_collateral, l.arb_trade, l.arb_flow_in]
                     for l in logs])


def exogenous_of(logs: List[StepLog]) -> np.ndarray:
    return np.array([l.x for l in logs])


def liquidation_events(logs: List[StepLog]) -> np.ndarray:
    """[t, volume_usd] per step with at least one liquidation."""
    return np.array([[l.t, l.liq_volume] for l in logs if l.n_liq > 0]).reshape(-1, 2)


@dataclass
class ActionDataset:
    """Per-address observations and actions, the W2 training data."""
    z: np.ndarray          # [N, Z_DIM]
    x: np.ndarray          # [N, 6] raw exogenous inputs at that step
    action: np.ndarray     # [N]
    frac: np.ndarray       # [N]
    address: np.ndarray    # [N] position id
    t: np.ndarray          # [N]
    regime: np.ndarray     # [N] regime id (environment label for the invariance penalty)

    @classmethod
    def from_logs(cls, logs: List[StepLog], regime_id: int = 0) -> "ActionDataset":
        z = np.concatenate([l.z for l in logs])
        n = logs[0].z.shape[0]
        x = np.concatenate([np.repeat(l.x[None], n, 0) for l in logs])
        action = np.concatenate([l.action for l in logs])
        frac = np.concatenate([l.frac for l in logs])
        address = np.concatenate([np.arange(n) for _ in logs])
        t = np.concatenate([np.full(n, l.t) for l in logs])
        return cls(z, x, action, frac, address, t, np.full(len(z), regime_id))

    @staticmethod
    def concat(parts: List["ActionDataset"]) -> "ActionDataset":
        return ActionDataset(*[np.concatenate([getattr(p, f) for p in parts]) for f in
                               ["z", "x", "action", "frac", "address", "t", "regime"]])

    def __len__(self):
        return len(self.action)


@dataclass
class LiquidationDataset:
    """Eligible position-steps with the liquidator's decision: W2 liquidator data.
    net: bonus value net of DEX slippage (USD); gas_unit: USD per unit of gas."""
    net: np.ndarray
    gas_unit: np.ndarray
    liquidated: np.ndarray
    x: np.ndarray
    regime: np.ndarray

    @classmethod
    def from_logs(cls, logs, regime_id: int = 0) -> "LiquidationDataset":
        rows = [(l.liq_inputs[i, 0], l.liq_inputs[i, 1], l.liquidated[i], l.x) for l in logs for i in np.flatnonzero(l.eligible)
                if np.isfinite(l.liq_inputs[i, 0])]
        if not rows:
            return cls(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 6)), np.zeros(0, int))
        return cls(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows], float),
                   np.array([r[3] for r in rows]), np.full(len(rows), regime_id))

    @staticmethod
    def concat(parts):
        return LiquidationDataset(*[np.concatenate([getattr(p, f) for p in parts]) for f in ["net", "gas_unit", "liquidated", "x", "regime"]])

    def __len__(self):
        return len(self.liquidated)


@dataclass
class SeriesDataset:
    """Per-step series for the arbitrageur and the price process."""
    gap: np.ndarray          # pre-arbitrage log(DEX / CEX)
    gas: np.ndarray          # log gas price
    arb_trade: np.ndarray    # ETH bought on the DEX by the arbitrageur
    dex_log_move: np.ndarray # realised log DEX price move of the arbitrage leg
    dex_reserve: np.ndarray  # DEX ETH reserve the price process is fitted against (config value)
    ret: np.ndarray          # CEX log return
    flow_in: np.ndarray      # arbitrage ETH sold at the CEX last step / DEX reserve
    x: np.ndarray            # [T, 6]
    regime: np.ndarray

    @classmethod
    def from_logs(cls, logs, dex_reserve: float, regime_id: int = 0) -> "SeriesDataset":
        T = len(logs)
        return cls(np.array([l.dex_gap for l in logs]), np.array([l.x[0] for l in logs]), np.array([l.arb_trade for l in logs]),
                   np.array([l.dex_log_move for l in logs]), np.full(T, dex_reserve), np.array([l.ret for l in logs]),
                   np.array([l.arb_flow_in for l in logs]), np.array([l.x for l in logs]), np.full(T, regime_id))

    @staticmethod
    def concat(parts):
        return SeriesDataset(*[np.concatenate([getattr(p, f) for p in parts]) for f in
                               ["gap", "gas", "arb_trade", "dex_log_move", "dex_reserve", "ret", "flow_in", "x", "regime"]])
