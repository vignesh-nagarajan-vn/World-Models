"""Real chain data into the simulator's objects: the layer E1 to E3 stand on.

  daily_exogenous(...)          the exogenous inputs X [D, 6] in the simulator's layout, from exchange prices,
                                the gas series and the DEX panel (X_REAL names below)
  world_state_from_snapshot(...) a 2-asset WorldState (ETH-equivalent collateral, USD debt) from a PositionSnapshot
  aggregate_series_real(...)    the (y, u) daily series the sequence baselines consume (baselines/common.py layout)
  liquidation_events_real(...)  [day index, USD] events for Hawkes and the cascade statistics
  window_outcomes_real(...)     the realised OUTCOMES of world_model.py over a window of the panel
  RealBorrower, RealLiquidator, RealArbitrageur, RealPrice   adapters wrapping the fitted real-data layers
  build_world_model(...)        the composed WorldModel for a protocol

Collapse convention (protocol_config.CONFIG["real"]["world_state"]): the simulator carries two assets, ETH and
USD, and a position's assets are split by class (STABLE_SYMBOLS). Volatile collateral C_j (prices p_j in ETH,
thresholds lt_j) becomes ETH collateral c = sum_j C_j p_j lt_j / lt_ref; stable collateral becomes USD collateral
sum_j C_j p_j lt_j eth_usd / lt_ref; stable debt becomes USD debt sum_j D_j p_j eth_usd and volatile debt ETH debt
sum_j D_j p_j. With lt_ref on both collateral columns the health factor equals the true threshold-weighted one at
the snapshot, and it moves with the ETH price exactly as a book whose volatile assets move together (beta one)
and whose stable assets do not: a stETH-collateral, WETH-debt loop or a USDC-collateral, USDT-debt position has
no ETH exposure, where the first collapse (2026-11-23 to 2026-12-06), which put every asset into the ETH column,
made both liquidatable by an ETH fall and the collapsed book several times more fragile than the true map
(lambda-hat 5.8 against 0.27 on 2022-05-01). lt_ref is the market's debt-weighted liquidation threshold on that
day. A governance change to one asset's threshold enters as a change to its class's threshold weighted by the
asset's share of that class's threshold-weighted collateral, exact for single-asset positions and an
approximation for mixed baskets. The bonus and LTV are collapsed the same way. ETH debt is repaid in kind when a
position with no USD debt is liquidated (no forced sale; sim/simulator.py). The DEX pool is the day's WETH/stable
depth; the exchange price is Binance's.

Exogenous layout X_REAL: the simulator reads x[0] as log gas (gwei) and x[1] as the stablecoin peg, so those two
come first; the rest are what the fitted layers read, each adapter mapping the columns it was trained on.
"""
from __future__ import annotations

import datetime as dt
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..agents.arbitrageur import ArbitrageurPolicy, _trade_for_fraction
from ..agents.borrower import BorrowerPolicy, EPS, N_ACTIONS
from ..agents.exogate import SparseGate
from ..agents.calibration import size_group
from ..agents.flow_sizes import FlowSizes
from ..agents.liquidator import LiquidatorPolicy, profit_inputs_for
from ..agents.price_process import PriceProcess
from ..eval.position_snapshots import PositionSnapshot
from ..protocol import fast
from ..sim.amm import ConstantProductPool
from ..sim.simulator import WorldConfig, WorldState
from ..world_model import WorldModel, OUTCOMES

X_REAL = ["log_gas", "peg", "vol_7d", "congestion", "eth_ret", "dex_volume_share"]
BORROWER_X = ["vol_7d", "peg", "eth_ret", "congestion"]          # action_panel.build_exogenous order
LONDON = "2021-08-05"
DUST_ETH = 0.01
Z_CLIP = 5.0        # standardised exogenous inputs are clipped to +-5 training standard deviations at fit and rollout, so an
                    # input far outside its training range (the USDC peg in March 2023 sits 200 sd out) cannot blow up a
                    # heteroskedastic head; what the gate arms do with such shifts is then E2's measurement, not an overflow


# ---------------------------------------------------------------------------------------------------------
# daily series
# ---------------------------------------------------------------------------------------------------------
def load_prices_daily(prices_dir: str) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(prices_dir, "daily.csv.gz"))
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def daily_exogenous(days: Sequence[str], prices_dir: str, gas_csv: str, dex_daily_csv: Optional[str] = None,
                    oracle_eth_usd: Optional[np.ndarray] = None, train_end: str = "2022-01-01",
                    gas_price_csv: Optional[str] = None) -> Tuple[np.ndarray, dict]:
    """X [D, 6] in X_REAL order, plus extras: eth_usd (exchange, oracle where the exchange is missing),
    ret (daily exchange log return), usdc_usd. Row t of X holds what is known at the start of day t, that is
    the end-of-day-(t-1) values: the simulator's step t produces day t's actions and price move from X[t], and
    the borrower was fitted on end-of-day rows predicting the next day's action. Pre-London gas is imputed
    from congestion by a regression fitted on post-London days before `train_end`; the extras say which days
    are imputed. With `gas_price_csv` (d1_gas/gas_price_daily.csv, the median price transactions paid, every
    day from 2019), the days with no base fee take that paid price instead and nothing is imputed. The paid
    price is the default since 2026-12-20 (real.gas_series, v4); the archived 2026-12-06 runs used the imputation."""
    days = list(days)
    px = load_prices_daily(prices_dir)
    eth = px[px.asset == "WETH"].set_index("date")["close_usd"]
    usdc = px[px.asset == "USDC"].set_index("date")["close_usd"]
    eth_usd = np.array([eth.get(d, np.nan) for d in days], float)
    if oracle_eth_usd is not None:
        m = ~np.isfinite(eth_usd)
        eth_usd[m] = np.asarray(oracle_eth_usd, float)[m]
    usdc_usd = np.array([usdc.get(d, np.nan) for d in days], float)
    lr = np.diff(np.log(eth_usd), prepend=np.nan)
    lr = np.nan_to_num(lr, nan=0.0)
    vol = np.array([lr[max(0, t - 6): t + 1].std() if t >= 1 else 0.0 for t in range(len(lr))])
    g = pd.read_csv(gas_csv).set_index("date")
    base = np.array([g["base_fee_gwei_median"].get(d, np.nan) for d in days], float)
    cong = np.array([g["gas_used_over_limit_mean"].get(d, np.nan) for d in days], float)
    cong = np.nan_to_num(cong, nan=float(np.nanmean(cong)) if np.isfinite(cong).any() else 0.5)
    paid = np.zeros(len(days), bool)
    if gas_price_csv and os.path.exists(gas_price_csv):
        gp = pd.read_csv(gas_price_csv).set_index("date")["gas_price_gwei_median"]
        paid_px = np.array([gp.get(d, np.nan) for d in days], float)
        paid = ~np.isfinite(base) & np.isfinite(paid_px)
        base = np.where(paid, paid_px, base)
    log_gas = np.log(np.maximum(base, 1e-3))
    imputed = ~np.isfinite(base)
    post = np.isfinite(base) & (np.array(days) >= LONDON) & (np.array(days) < train_end)
    if imputed.any() and post.sum() > 30:
        A = np.stack([np.ones(post.sum()), cong[post]], 1)
        beta, *_ = np.linalg.lstsq(A, log_gas[post], rcond=None)
        log_gas[imputed] = beta[0] + beta[1] * cong[imputed]
    elif imputed.any():
        log_gas[imputed] = np.log(30.0)
    share = np.zeros(len(days))
    if dex_daily_csv and os.path.exists(dex_daily_csv):
        d = pd.read_csv(dex_daily_csv)
        st = {"USDC", "USDT", "DAI"}
        m = ((d.symbol0 == "WETH") & d.symbol1.isin(st)) | ((d.symbol1 == "WETH") & d.symbol0.isin(st))
        d = d[m].copy()
        d["usd"] = np.where(d.symbol0 == "WETH", d.volume1, d.volume0)
        dex_usd = d.groupby("date")["usd"].sum()
        cex_usd = px[px.asset == "WETH"].set_index("date")["usd_volume"]
        for i, day in enumerate(days):
            a, b = dex_usd.get(day, 0.0), cex_usd.get(day, np.nan)
            share[i] = a / (a + b) if np.isfinite(b) and (a + b) > 0 else 0.0
    feat = np.stack([log_gas, np.nan_to_num(usdc_usd - 1.0, nan=0.0), np.log(np.maximum(vol, 1e-4)), cong, lr, share], 1)
    X = np.vstack([feat[:1], feat[:-1]])                       # X[t] = end of day t - 1 (X[0] repeats day 0)
    return X.astype(np.float64), {"eth_usd": eth_usd, "ret": lr, "usdc_usd": usdc_usd, "gas_imputed": imputed, "gas_paid_price": paid, "days": days}


def eth_depth_by_day(dex_daily_csv: str) -> Dict[str, float]:
    d = pd.read_csv(dex_daily_csv)
    st = {"USDC", "USDT", "DAI"}
    m = ((d.symbol0 == "WETH") & d.symbol1.isin(st)) | ((d.symbol1 == "WETH") & d.symbol0.isin(st))
    d = d[m].copy()
    d["weth"] = np.where(d.symbol0 == "WETH", d.reserve0, d.reserve1)
    return d.groupby("date")["weth"].sum().to_dict()


# ---------------------------------------------------------------------------------------------------------
# world state from a snapshot
# ---------------------------------------------------------------------------------------------------------
STABLE_SYMBOLS = {"USDC", "USDT", "DAI", "SAI", "TUSD", "BUSD", "SUSD", "GUSD", "USDP", "PAX", "FRAX", "FEI", "LUSD", "UST", "RAI"}


def asset_class(symbol: str) -> str:
    """'stable' or 'volatile' for a protocol asset symbol (Compound's cTokens by their underlying)."""
    sym = str(symbol)
    base = sym[1:] if sym.startswith("c") and len(sym) > 1 and sym[1:].upper() == sym[1:] else sym
    return "stable" if base.upper() in STABLE_SYMBOLS else "volatile"


def rate_params(protocol: str, lt_ref: float, ltv_ref: float, bonus_ref: float, rate_curve: dict) -> fast.MarketParams:
    rc = rate_curve[protocol]
    return fast.MarketParams(["ETH", "USD"], ltv=np.array([ltv_ref, ltv_ref]), lt=np.array([lt_ref, lt_ref]), bonus=np.array([bonus_ref, bonus_ref]),
                             close_factor=0.5, optimal_u=np.array([rc["optimal_u"]]), base_rate=np.array([rc["base"]]),
                             slope1=np.array([rc["slope1"]]), slope2=np.array([rc["slope2"]]), reserve_factor=np.array([rc["reserve_factor"]]))


@dataclass
class CollapsedBook:
    state: WorldState
    users: List[str]
    lt_ref: float
    ltv_ref: float
    bonus_ref: float
    debt_share_by_asset: Dict[str, float]
    kept: int
    dropped: dict
    coll_share_by_asset: Dict[str, float] = field(default_factory=dict)      # share of its class's threshold-weighted collateral
    asset_class: Dict[str, str] = field(default_factory=dict)


def world_state_from_snapshot(s: PositionSnapshot, protocol: str, eth_usd: float, eth_depth: float, utilization: float,
                              ltv_by_asset: Optional[Dict[str, float]], rate_curve: dict, dust_eth: float = DUST_ETH) -> CollapsedBook:
    """The 2-asset WorldState of a snapshot (collapse convention in the module docstring). Positions kept: debt at least
    `dust_eth`, solvent, no unpriced or unsupported asset, as in the action panel."""
    p = np.nan_to_num(s.price, nan=0.0)
    C, D = s.collateral, s.debt
    bad = set(s.flags.get("unpriced", [])) | set(s.flags.get("unsupported", []))
    cv, dv = C @ p, D @ p
    wcv = C @ (p * s.lt)
    keep = (dv >= dust_eth) & (cv >= dv) & np.array([u not in bad for u in s.users], bool) if len(s.users) else np.zeros(0, bool)
    n_all = len(s.users)
    C, D, cv, dv, wcv = C[keep], D[keep], cv[keep], dv[keep], wcv[keep]
    users = [u for u, k in zip(s.users, keep) if k]
    dvp = D * p
    debt_by_asset = dvp.sum(0)
    tot = max(debt_by_asset.sum(), 1e-12)
    # market references: debt-weighted threshold of the collateral that backs the debt
    lt_pos = np.where(cv > 0, wcv / np.maximum(cv, 1e-12), 0.0)
    lt_ref = float((lt_pos * dv).sum() / max(dv.sum(), 1e-12)) if len(dv) else 0.8
    bonus_pos = np.where(cv > 0, (C * (p * s.bonus)).sum(1) / np.maximum(cv, 1e-12), 0.0)
    bonus_ref = float((bonus_pos * dv).sum() / max(dv.sum(), 1e-12)) if len(dv) else 0.05
    if ltv_by_asset:
        ltv_vec = np.array([ltv_by_asset.get(a, lt_j) for a, lt_j in zip(s.assets, s.lt)])
        ltv_pos = np.where(cv > 0, (C * (p * ltv_vec)).sum(1) / np.maximum(cv, 1e-12), 0.0)
        ltv_ref = float((ltv_pos * dv).sum() / max(dv.sum(), 1e-12)) if len(dv) else lt_ref - 0.05
    else:
        ltv_ref = max(lt_ref - 0.05, 0.1) if protocol == "aave_v2" else lt_ref
    ltv_ref = min(ltv_ref, lt_ref)
    classes = {a: asset_class(a) for a in s.assets}
    vol = np.array([classes[a] == "volatile" for a in s.assets], bool)
    coll = np.zeros((len(users), 2)); debt = np.zeros((len(users), 2))
    wcv_pos = C * (p * s.lt)
    coll[:, 0] = wcv_pos[:, vol].sum(1) / max(lt_ref, 1e-9)                      # volatile collateral, ETH units
    coll[:, 1] = wcv_pos[:, ~vol].sum(1) / max(lt_ref, 1e-9) * eth_usd            # stable collateral, USD
    debt[:, 0] = dvp[:, vol].sum(1)                                               # volatile debt, ETH units
    debt[:, 1] = dvp[:, ~vol].sum(1) * eth_usd                                    # stable debt, USD
    params = rate_params(protocol, lt_ref, ltv_ref, bonus_ref, rate_curve)
    dex = ConstantProductPool(float(eth_depth), float(eth_depth) * eth_usd)
    # the pool lends the stablecoin debt, so its supply is that debt over the utilization of the stablecoin markets. Until
    # protocol v6 it was the supply of every asset, ETH collateral included, and utilization came out about 0.45 too low.
    lp_supply = debt[:, 1].sum() / min(max(float(utilization), 1e-3), 1.0 / 1.05)
    state = WorldState(coll, debt, np.array([eth_usd, 1.0]), eth_usd, dex, params, lp_supply)
    wc_by_asset = wcv_pos.sum(0)
    wtot = {c: max(sum(v for a, v in zip(s.assets, wc_by_asset) if classes[a] == c), 1e-12) for c in ("stable", "volatile")}
    return CollapsedBook(state, users, lt_ref, ltv_ref, bonus_ref, {a: float(v / tot) for a, v in zip(s.assets, debt_by_asset)}, len(users),
                         {"all": n_all, "dust_or_insolvent_or_flagged": int(n_all - len(users))},
                         {a: float(v / wtot[classes[a]]) for a, v in zip(s.assets, wc_by_asset)}, classes)


def params_after_change(book: CollapsedBook, s: PositionSnapshot, changes: pd.DataFrame, protocol: str, symbol_of: dict) -> fast.MarketParams:
    """params_new for E1: the event's new thresholds entered through each changed asset's share of its class's
    threshold-weighted collateral value, on that class's column (a threshold, LTV or bonus applies to the positions
    that hold the asset as collateral; the collapse of the module docstring). `changes` is the RQ1 CSV rows of the
    event."""
    p = book.state.params.copy()
    lt_new = {a: lt_j for a, lt_j in zip(s.assets, s.lt)}
    ltv_shift = np.zeros(2)
    for r in changes.itertuples(index=False):
        sym = symbol_of.get(str(r.market).lower(), r.symbol) if protocol == "aave_v2" else r.symbol
        key = sym if sym in lt_new else next((a for a in s.assets if a.lstrip("c") == str(sym).lstrip("c")), None)
        if key is None:
            continue
        col = 1 if book.asset_class.get(key, asset_class(key)) == "stable" else 0
        w = book.coll_share_by_asset.get(key, book.debt_share_by_asset.get(key, 0.0))
        cls = str(r.param_class)
        new = float(r.new_pct) / 100.0
        if cls in ("liquidation_threshold",) or (protocol == "compound_v2" and cls == "ltv"):
            p.lt[col] += w * (new - lt_new[key])
            if protocol == "compound_v2":
                ltv_shift[col] += w * (new - lt_new[key])
        elif cls == "ltv":
            ltv_shift[col] += w * (new - (float(r.old_pct) / 100.0))
        elif cls == "liquidation_bonus":
            p.bonus[col] += w * (new - float(r.old_pct) / 100.0)
    for col in (0, 1):
        p.ltv[col] = min(max(p.ltv[col] + ltv_shift[col], 0.0), p.lt[col])
    return p


# ---------------------------------------------------------------------------------------------------------
# aggregate series, events and realised outcomes
# ---------------------------------------------------------------------------------------------------------
def aggregate_series_real(market: pd.DataFrame, X: np.ndarray, extras: dict, params_by_day: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(y, u) per day in baselines/common.py layout. market: the panel market rows aligned with extras['days'].
    params_by_day: [D, 3] (lt, ltv, bonus) references."""
    eth = extras["eth_usd"]
    liq_usd = market["liq_debt"].to_numpy(float) * eth
    bad_inc = np.diff(np.concatenate([[0.0], market["insolvent_debt_eth"].to_numpy(float) * eth]))
    y = np.stack([np.log1p(np.maximum(liq_usd, 0)), np.log1p(market["n_liq_debt"].to_numpy(float)), extras["ret"],
                  market["utilization"].to_numpy(float), np.log(np.maximum(market["total_debt_eth"].to_numpy(float) * eth, 1.0)),
                  np.log(np.maximum(market["total_collateral_eth"].to_numpy(float) * eth, 1.0)),
                  np.nan_to_num(market["hf_q05"].to_numpy(float), nan=10.0), np.nan_to_num(market["hf_q25"].to_numpy(float), nan=10.0),
                  np.nan_to_num(market["hf_q50"].to_numpy(float), nan=10.0), np.zeros(len(market)), np.log1p(np.maximum(bad_inc, 0))], 1)
    u = np.concatenate([X, params_by_day], 1)
    return y.astype(np.float32), u.astype(np.float32)


def liquidation_events_real(liq_csv: str, days: Sequence[str], market: pd.DataFrame) -> np.ndarray:
    """[t, usd] per day with at least one liquidation, t the day index: the aggregate event series for Hawkes."""
    eth = market.set_index("date")["eth_usd"]
    liq = market.set_index("date")["liq_debt"]
    idx = {d: i for i, d in enumerate(days)}
    out = []
    for d in days:
        v = liq.get(d, 0.0) * eth.get(d, np.nan)
        if np.isfinite(v) and v > 0:
            out.append([idx[d], v])
    return np.array(out).reshape(-1, 2)


def window_outcomes_real(market: pd.DataFrame, extras: dict, t0: int, H: int) -> np.ndarray:
    """Realised OUTCOMES over days [t0, t0 + H): liquidated volume (USD), bad-debt increment, mean utilization,
    debt change (USD), number of liquidations, max drawdown of the exchange price."""
    w = market.iloc[t0: t0 + H]
    eth = extras["eth_usd"][t0: t0 + H]
    liq = float((w["liq_debt"].to_numpy(float) * eth).sum())
    n = float(w["n_liq_debt"].sum())
    util = float(w["utilization"].mean())
    debt = w["total_debt_eth"].to_numpy(float) * eth
    debt0 = market.iloc[t0 - 1]["total_debt_eth"] * extras["eth_usd"][t0 - 1] if t0 > 0 else debt[0]
    borrow = float(debt[-1] - debt0)
    bad = float((w["insolvent_debt_eth"].iloc[-1] - (market.iloc[t0 - 1]["insolvent_debt_eth"] if t0 > 0 else 0.0)) * eth[-1])
    px = np.asarray(eth, float)
    dd = float(np.max(1 - px / np.maximum.accumulate(px))) if len(px) else 0.0
    return np.array([liq, bad, util, borrow, n, dd])


# ---------------------------------------------------------------------------------------------------------
# adapters around the fitted layers
# ---------------------------------------------------------------------------------------------------------
_PANEL_CACHE: Dict[str, dict] = {}


def _panel_history(path: str) -> dict:
    """The history columns of an action panel, loaded once per process and shared by every RealBorrower."""
    if path not in _PANEL_CACHE:
        with np.load(path, allow_pickle=False) as a:
            _PANEL_CACHE[path] = {k: a[k] for k in ("users", "days", "user", "day", "days_since_action", "age_days") if k in a}
    return _PANEL_CACHE[path]


def training_index(train_users: Optional[np.ndarray], panel_users: Optional[np.ndarray]) -> Optional[Dict[str, int]]:
    """Address -> row of the training posterior. A checkpoint stores its training addresses as indices into the action
    panel's `users`, so they need the panel to become addresses. Until 2026-12-21 the index itself was used as the key:
    no address ever matched, and every rollout drew every type from the mixing weights."""
    if train_users is None:
        return None
    ids = np.asarray(train_users)
    if not np.issubdtype(ids.dtype, np.integer):
        return {str(u): i for i, u in enumerate(ids)}
    if panel_users is None:
        return None
    if len(ids) and int(ids.max()) >= len(panel_users):
        raise ValueError("the checkpoint's training addresses do not come from this action panel")
    return {str(panel_users[int(u)]): i for i, u in enumerate(ids)}


class RealBorrower:
    """The fitted borrower (run_w2_borrower_real.py checkpoint) acting on the simulator's z and X_REAL rows.
    Types per position come from the training posterior of known addresses (the panel file) or the mixing
    weights; the history features, when the checkpoint has them, are tracked per position from the panel's
    last-action day at the window start. `sizes_npz` holds the net daily flows its actions move (agents/flow_sizes.py,
    protocol v5); without it the simulator applies the Beta size of the single action."""

    def __init__(self, pt_path: str, panel_npz: Optional[str] = None, resp: Optional[np.ndarray] = None, seed: int = 0,
                 sizes_npz: Optional[str] = None, calib_npz: Optional[str] = None):
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.K = int(ck["K"]); self.z_dim = int(ck.get("z_dim", 9)); self.x_names = list(ck["x_names"])
        self.history = bool(ck.get("history_features"))
        self.x_mean, self.x_std = np.asarray(ck["x_mean"], float), np.asarray(ck["x_std"], float)
        hidden = int(ck["borrower"]["trunk.0.weight"].shape[0]) if "trunk.0.weight" in ck["borrower"] else 0
        self.policy = BorrowerPolicy(z_dim=self.z_dim, x_dim=len(self.x_names), K=self.K, hidden=hidden)
        self.policy.load_state_dict(ck["borrower"])
        self.gate = SparseGate(len(self.x_names), mode=ck.get("gate_mode", "sparse")); self.gate.load_state_dict(ck["gate"]); self.gate.hard = True
        self.sizes = FlowSizes.load(sizes_npz) if sizes_npz else None
        self.offsets = None
        if calib_npz:
            with np.load(calib_npz, allow_pickle=False) as c:
                self.offsets = c["offsets"]
        self.resp = ck.get("resp")
        self.cols = [X_REAL.index(n) for n in self.x_names]
        self.types: Optional[np.ndarray] = None
        self.dsa: Optional[np.ndarray] = None
        self.age: Optional[np.ndarray] = None
        self.panel = _panel_history(panel_npz) if panel_npz else None
        self.train_users = training_index(ck.get("train_users"), self.panel["users"] if self.panel else None)
        self.rng = np.random.default_rng(seed)

    def set_positions(self, users: List[str], date: str, resp: Optional[np.ndarray] = None, user_ids: Optional[Dict[str, int]] = None) -> None:
        """Types and history for the positions of a window start. `resp` [n_train_addr, K] and `user_ids` map a training
        address to its posterior; others draw from the mixing weights."""
        n = len(users)
        mix = torch.softmax(self.policy.log_mix, 0).detach().numpy()
        self.types = self.rng.choice(self.K, size=n, p=mix)
        if resp is None and self.resp is not None:
            resp, user_ids = self.resp, self.train_users
        if resp is not None and user_ids:
            for i, u in enumerate(users):
                j = user_ids.get(u)
                if j is not None and j < len(resp):
                    self.types[i] = self.rng.choice(self.K, p=resp[j] / resp[j].sum())
        self.dsa = np.full(n, -1, int); self.age = np.zeros(n, int)
        if self.history and self.panel is not None:
            days = list(self.panel["days"]); pos = {u: i for i, u in enumerate(self.panel["users"])}
            if days[0] < date <= days[-1]:                    # otherwise the panel has no row before this date: unknown
                di = int(np.searchsorted(np.array(days), date))
                user_rows = self.panel["user"]; day_rows = self.panel["day"]; dsa_rows = self.panel["days_since_action"]; age_rows = self.panel["age_days"]
                sel = day_rows == (di - 1 if di > 0 else 0)
                last = {int(u): (int(d), int(a)) for u, d, a in zip(user_rows[sel], dsa_rows[sel], age_rows[sel])}
                for i, u in enumerate(users):
                    j = pos.get(u)
                    if j is not None and j in last:
                        self.dsa[i], self.age[i] = last[j]
        self._init = (self.types.copy(), self.dsa.copy(), self.age.copy())

    def reset(self) -> None:
        """Back to the window start (types, history), so every rollout sample starts from the same positions."""
        if getattr(self, "_init", None) is not None:
            self.types, self.dsa, self.age = (v.copy() for v in self._init)

    def _features(self, z: np.ndarray) -> np.ndarray:
        if not self.history:
            return z
        f = np.zeros((len(z), 3), np.float32)
        unknown = self.dsa < 0
        f[:, 0] = np.where(unknown, 0.0, np.log1p(np.maximum(self.dsa, 0)))
        f[:, 1] = unknown
        f[:, 2] = np.log1p(np.maximum(self.age, 0))
        return np.concatenate([z, f], 1)

    def act(self, z: np.ndarray, x: np.ndarray, rng: np.random.Generator):
        n = z.shape[0]
        if self.types is None or len(self.types) != n:
            mix = torch.softmax(self.policy.log_mix, 0).detach().numpy()
            self.types = rng.choice(self.K, size=n, p=mix); self.dsa = np.full(n, -1, int); self.age = np.zeros(n, int)
        xb = np.clip((np.asarray(x, float)[self.cols] - self.x_mean) / self.x_std, -Z_CLIP, Z_CLIP).astype(np.float32)
        xb = self.gate.apply(xb, "borrower")
        off = None if self.offsets is None else self.offsets[size_group(z)]
        action, frac = self.policy.act(self._features(z).astype(np.float32), xb, rng, types=self.types, offset=off)
        # history moves one day forward
        self.age += 1
        self.dsa = np.where(action > 0, 0, np.where(self.dsa >= 0, self.dsa + 1, -1))
        return action, frac


class RealLiquidator:
    def __init__(self, fitted: dict):
        """fitted: {alpha, gas_units, margin} from w2_liquidator_real.json (the slippage fit)."""
        self.alpha, self.gas_units, self.margin = float(fitted["alpha"]), float(fitted["gas_units"]), float(fitted["margin"])

    def profit_inputs(self, i, state, gas_usd_per_unit):
        return profit_inputs_for(i, state, gas_usd_per_unit, float(state.params.bonus[0]), state.params.close_factor)

    def decide(self, net, gas_unit, x, rng):
        s = self.alpha * (net - self.gas_units * gas_unit - self.margin)
        return rng.random() < 1.0 / (1.0 + math.exp(-max(min(s, 60), -60)))

    @property
    def fitted(self):
        return {"alpha": self.alpha, "gas_units": self.gas_units, "margin": self.margin}


class RealArbitrageur:
    """The fitted daily arbitrageur (arbitrageur_daily.pt of run_w2_arb_price_real.py). The fitted closed fraction is the
    resolved one: the share of the closing gap gone by the next close, after both legs have moved their venue. In the
    simulator the exchange leg lands through the price process's impact term one step later (psi times the flow), so the
    DEX leg carries only 1 / (1 + k) of the closed fraction, k = |psi| (1 - f) X / ((2 - f) X0) (M3 P2's split of a move
    between the pool and the exchange; `WorldModel.transmitted_impact`). Sizing the DEX leg at the whole fraction, as the
    synthetic arbitrageur does with k = 0.25, overshoots when k is near or above 1: on real data in late 2022 (X about
    3.5 X0, |psi| about 1) the two venues then leapfrog each other and the rollout diverges. `set_impact` is called by
    build_world_model with the price process's psi and reserve; before it, k = 0 and the DEX leg carries everything."""

    def __init__(self, pt_path: str):
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.policy = ArbitrageurPolicy(x_dim=1).double(); self.policy.load_state_dict(ck["arbitrageur"])
        self.tau = float(ck["tau"])
        f = self.policy.fitted
        self.b0, self.b1, self.threshold, self.noise = f["b0"], f["b1"], f["threshold"], f["noise"]
        self.psi, self.X0 = 0.0, None

    def set_impact(self, psi: float, X0: float) -> None:
        self.psi, self.X0 = float(psi), float(X0)

    def dex_share(self, state) -> float:
        """1 / (1 + k) on the current pool reserve: the part of the closed fraction the DEX leg carries."""
        if not self.X0 or self.psi == 0.0:
            return 1.0
        fee = state.dex.fee
        k = abs(self.psi) * (1.0 - fee) * state.dex.x / ((2.0 - fee) * self.X0)
        return 1.0 / (1.0 + k)

    def act(self, gap, state, gas_price_gwei, x, rng):
        """closed fraction = sigmoid(b0 + b1 log gas) above the dead zone (the fit's x is zero), as ArbitrageurPolicy.act;
        the DEX leg closes dex_share(state) of it, the exchange leg follows through the price process."""
        if abs(gap) <= self.threshold:
            return 0.0
        f = 1.0 / (1.0 + math.exp(-(self.b0 + self.b1 * math.log(max(gas_price_gwei, 1e-9)))))
        f = float(np.clip(f + rng.normal(0, self.noise), 0.0, 1.0))
        return _trade_for_fraction(state, gap, f * self.dex_share(state))

    def fraction(self, gas, x):
        return self.policy.fraction(gas, torch.zeros(1, dtype=torch.float64))


class RealPrice:
    """The fitted daily price process (the price_process_daily_<mode>.pt checkpoint of run_w2_arb_price_real.py, mode in
    none, dense, sparse) reading X_REAL columns."""

    def __init__(self, pt_path: str):
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.x_names = list(ck["x_names"]); self.X0 = float(ck["X0"])
        self.pp = PriceProcess(len(self.x_names)).double(); self.pp.load_state_dict(ck["price"])
        self.gate = SparseGate(len(self.x_names), mode=ck.get("mode", "sparse")).double(); self.gate.load_state_dict(ck["gate"]); self.gate.hard = True
        self.x_mean, self.x_std = np.asarray(ck["x_mean"], float), np.asarray(ck["x_std"], float)
        self.cols = [X_REAL.index(n) if n in X_REAL else None for n in self.x_names]
        self.reset_hooks = []                 # the simulator calls reset() at the start of every run

    def reset(self) -> None:
        for h in self.reset_hooks:
            h()

    def _x(self, x):
        v = np.array([x[c] if c is not None else 0.0 for c in self.cols], float)
        return torch.tensor(np.clip((v - self.x_mean) / self.x_std, -Z_CLIP, Z_CLIP), dtype=torch.float64)

    def sample(self, x, flow, rng):
        with torch.no_grad():
            xt = self.gate.mask(self._x(x), "price")
            s = float(torch.exp(self.pp.log_sigma(xt)))
            return float(self.pp.mu) + self.psi * flow + s * rng.standard_normal()

    @property
    def psi(self):
        return float(self.pp.psi.detach())

    @property
    def fitted(self):
        return {**self.pp.fitted, "x_names": self.x_names}


class PassGate:
    """The simulator's gate for the fitted real layers: every consumer receives the whole X_REAL row and applies its
    own fitted gate inside (RealBorrower, RealPrice). `selection` reports the borrower's open inputs in X_REAL
    columns, for the overlap diagnostic (eval/intervention.borrower_input_columns)."""

    def __init__(self, borrower: RealBorrower, price: RealPrice):
        self.borrower, self.price = borrower, price

    def apply(self, x: np.ndarray, consumer: str) -> np.ndarray:
        return np.asarray(x, float)

    def selection(self) -> Dict[str, List[int]]:
        b = [self.borrower.cols[j] for j in self.borrower.gate.selection()["borrower"]]
        p = [c for c in (self.price.cols[j] for j in self.price.gate.selection()["price"]) if c is not None]
        return {"borrower": b, "price": p, "liquidator": [], "arbitrageur": []}


def build_world_model(protocol: str, borrower: RealBorrower, liquidator: RealLiquidator, arbitrageur: RealArbitrageur,
                      price: RealPrice, dex_reserve_X0: float) -> WorldModel:
    cfg = WorldConfig(dt=1.0 / 365.0, dex_eth_reserve=float(dex_reserve_X0))
    if hasattr(arbitrageur, "set_impact"):
        arbitrageur.set_impact(price.psi, dex_reserve_X0)        # the DEX leg carries 1 / (1 + k) of the closed fraction (P2)
    if borrower.reset not in price.reset_hooks:
        price.reset_hooks.append(borrower.reset)
    return WorldModel(cfg, borrower, liquidator, arbitrageur, price, gate=PassGate(borrower, price), types=None)
