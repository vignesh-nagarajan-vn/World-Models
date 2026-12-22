"""Shared loading and window construction for E1 to E3 on real data.

    data = load_protocol_data("aave_v2", snap_dir=..., prices_dir=..., actions_dir=..., w2_dir=...)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, params_by_day(data))
    w = window_at(data, snapshot_entry, H, y, u, ctx)   # dict: "window" (an EvalWindow of baselines/harness.py),
                                                        # "observed6", "book", "t0", "entry"; None past the data
    wm = build_world_model(data, arm="sparse+history")

Everything comes from the repository's real-data result folders (position panel, W1 liquidations, DEX panel,
gas, cascades) and from the extract-side files that stay outside the repository (position snapshots, action
panels, exchange prices, fitted layers). The exogenous layout is data/real_world.X_REAL.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, os.path.dirname(HERE))

from protocol_config import CONFIG  # noqa: E402
from wmcredit.baselines.harness import EvalWindow  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402
from wmcredit.world_model import WorldModel  # noqa: E402

REAL = CONFIG["real"]
RESULTS = os.path.join(HERE, "results")
GAS_CSV = os.path.join(RESULTS, "d1_gas", "gas_daily.csv")
GAS_PRICE_CSV = os.path.join(RESULTS, "d1_gas", "gas_price_daily.csv")   # the paid price, every day from 2019: fills the days before London (real.gas_series, v4)
IMPUTED_GAS = bool(os.environ.get("WM_IMPUTED_GAS"))                      # set to rebuild the archived 2026-12-06 features (congestion imputation)
DEX_DAILY = os.path.join(RESULTS, "dex_panel", "dex_daily.csv.gz")
DEX_HOURLY = os.path.join(RESULTS, "dex_panel", "dex_hourly_eth.csv.gz")


def crisis_mask(days: List[str], half: int = REAL["crisis_half_width_days"]) -> np.ndarray:
    d = np.array([dt.date.fromisoformat(s) for s in days])
    m = np.zeros(len(d), bool)
    for c in REAL["crises"].values():
        c = dt.date.fromisoformat(c)
        m |= np.array([abs((x - c).days) <= half for x in d])
    return m


def crisis_of(day: str, half: int = REAL["crisis_half_width_days"]) -> Optional[str]:
    d = dt.date.fromisoformat(day)
    for name, c in REAL["crises"].items():
        if abs((d - dt.date.fromisoformat(c)).days) <= half:
            return name
    return None


@dataclass
class ProtocolData:
    protocol: str
    days: List[str]
    market: pd.DataFrame                 # panel market rows aligned with days
    ltv_by_day: Dict[str, Dict[str, float]]
    X: np.ndarray
    extras: dict
    eth_depth: Dict[str, float]
    snapshots: List[dict]                # index entries with files present
    snap_dir: str
    flow_daily: Optional[pd.Series]      # net ETH bought on the DEX per day (hourly series summed), for innovations
    w2_dir: str
    actions_npz: Optional[str]
    cascades: dict
    liq_csv: str
    stable_util: pd.Series               # debt over supply of the stablecoin markets, by day
    day_index: Dict[str, int] = field(default_factory=dict)

    def t(self, day: str) -> int:
        return self.day_index[day]


def load_protocol_data(protocol: str, snap_dir: str, prices_dir: str, actions_dir: Optional[str], w2_dir: str) -> ProtocolData:
    market = pd.read_csv(os.path.join(RESULTS, "g1_positions", f"{protocol}_daily_market.csv"))
    market = market[market.asset == "ALL"].reset_index(drop=True) if "asset" in market else market
    days = market["date"].tolist()
    assets = pd.read_csv(os.path.join(RESULTS, "g1_positions", f"{protocol}_daily_assets.csv.gz"))
    ltv_by_day = {d: dict(zip(g.asset, g.ltv_bps / 1e4)) for d, g in assets.groupby("date")}
    st = assets[assets.asset.map(RW.asset_class) == "stable"].fillna(0.0)
    owed = ((st.borrowed_variable + st.borrowed_stable) * st.price_eth).groupby(st.date).sum()
    stable_util = (owed / (st.supplied * st.price_eth).groupby(st.date).sum()).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    X, extras = RW.daily_exogenous(days, prices_dir, GAS_CSV, DEX_DAILY, oracle_eth_usd=market["eth_usd"].to_numpy(float),
                                   gas_price_csv=None if IMPUTED_GAS else GAS_PRICE_CSV)
    depth = RW.eth_depth_by_day(DEX_DAILY)
    idx = json.load(open(os.path.join(snap_dir, "snapshots_index.json")))
    snaps = [e for e in idx.get(protocol, []) if os.path.exists(os.path.join(snap_dir, e["file"])) and e["positions"] > 0]
    for e in snaps:
        e["date"] = dt.datetime.fromtimestamp(e["timestamp"], dt.timezone.utc).strftime("%Y-%m-%d")
    flow = None
    if os.path.exists(DEX_HOURLY):
        h = pd.read_csv(DEX_HOURLY)
        h["date"] = h["hour"].str[:10]
        flow = h.groupby("date")["net_eth_flow"].sum()
    casc = json.load(open(os.path.join(RESULTS, "real_cascades", "real_cascades.json")))
    liq_csv = os.path.join(RESULTS, "w1_real", f"{protocol}_liquidations.csv.gz")
    act = os.path.join(actions_dir, f"{protocol}_actions.npz") if actions_dir else None
    return ProtocolData(protocol, days, market, ltv_by_day, X, extras, depth, snaps, snap_dir, flow, w2_dir,
                        act if act and os.path.exists(act) else None, casc, liq_csv, stable_util, {d: i for i, d in enumerate(days)})


def _bonus_frac(bonus_bps: np.ndarray) -> np.ndarray:
    """Aave's assets CSV stores the liquidation bonus as 10,000 + bonus (position_panel.py), Compound's as the
    incentive minus one (compound_panel.py); both become a fraction."""
    b = np.asarray(bonus_bps, float)
    return np.where(b >= 5000.0, (b - 1e4).clip(0) / 1e4, b.clip(0) / 1e4)


def params_by_day(data: ProtocolData) -> np.ndarray:
    """[D, 3] debt-weighted (lt, ltv, bonus) references per day from the asset rows."""
    assets = pd.read_csv(os.path.join(RESULTS, "g1_positions", f"{data.protocol}_daily_assets.csv.gz"))
    out = np.zeros((len(data.days), 3))
    g = {d: x for d, x in assets.groupby("date")}
    last = np.array([0.8, 0.75, 0.05])
    for i, d in enumerate(data.days):
        x = g.get(d)
        if x is not None and len(x):
            w = (x.debt_backed_eth if "debt_backed_eth" in x else x.borrowed_variable).to_numpy(float)
            w = np.nan_to_num(w); w = w / w.sum() if w.sum() > 0 else np.ones(len(x)) / len(x)
            last = np.array([(x.lt_bps.to_numpy(float) / 1e4 * w).sum(), (x.ltv_bps.to_numpy(float) / 1e4 * w).sum(),
                             (_bonus_frac(x.bonus_bps.to_numpy(float)) * w).sum()])
        out[i] = last
    return out


def stable_utilization(data: ProtocolData, day: str) -> float:
    """Debt over supply of the stablecoin markets at the close of the day before `day` (the snapshot is the state at the
    day's first block and the panel rows are day ends)."""
    s = data.stable_util
    at = int(np.searchsorted(s.index.to_numpy(), day)) - 1
    return float(s.iloc[max(at, 0)])


def snapshot_state(data: ProtocolData, entry: dict) -> RW.CollapsedBook:
    s = PositionSnapshot.load(os.path.join(data.snap_dir, entry["file"]))
    day = entry["date"]
    t = data.t(day) if day in data.day_index else None
    eth_usd = float(data.extras["eth_usd"][t]) if t is not None and np.isfinite(data.extras["eth_usd"][t]) else float(s.eth_usd)
    depth = data.eth_depth.get(day) or np.median(list(data.eth_depth.values()))
    return RW.world_state_from_snapshot(s, data.protocol, eth_usd, depth, stable_utilization(data, day), data.ltv_by_day.get(day), REAL["world_state"]["rate_curve"])


def innovations(data: ProtocolData, t0: int, H: int, psi: float, X0: float) -> np.ndarray:
    """eps_t = ret_t - psi * flow_{t-1} / X0 over the window (M2's exogenous innovations), the realised return when no
    flow series exists. flow = net ETH bought on the DEX the day before (sold at the exchange by arbitrage), the timing
    and sign of the price-process fit (run_w2_arb_price_real.py) and of the simulator, which applies last step's
    arbitrage flow to this step's return (arb_flow_in)."""
    ret = data.extras["ret"][t0: t0 + H]
    if data.flow_daily is None or psi == 0.0:
        return ret.copy()
    f = np.array([data.flow_daily.get(data.days[t - 1], 0.0) if t >= 1 else 0.0 for t in range(t0, t0 + H)])
    return ret - psi * f / X0


def window_at(data: ProtocolData, entry: dict, H: int, y: np.ndarray, u: np.ndarray, ctx: int) -> Optional[dict]:
    """EvalWindow plus the six realised outcomes, or None if the window runs past the data."""
    day = entry["date"]
    if day not in data.day_index:
        return None
    t0 = data.t(day)                                            # the snapshot is the state at the day's first block; outcomes from that day on
    if t0 + H > len(data.days) or t0 < 1:
        return None
    book = snapshot_state(data, entry)
    if book.kept == 0:
        return None
    obs6 = RW.window_outcomes_real(data.market, data.extras, t0, H)
    w = EvalWindow(book.state, data.X[t0: t0 + H], y[max(0, t0 - ctx): t0], u[max(0, t0 - ctx): t0], u[t0: t0 + H],
                   float(book.state.debt[:, 1].sum()), obs6[[0, 4]], f"{data.protocol}@{day}")
    w.users, w.date = book.users, day                            # for set_positions: types and history of the fitted borrower
    return {"window": w, "observed6": obs6, "book": book, "t0": t0, "entry": entry}


def prepare(model, w: EvalWindow):
    """Give a simulator-type model the window's addresses, so the fitted borrower draws types from the training
    posterior of known addresses and starts its history features from the panel. Returns the model."""
    b = getattr(model, "borrower", None) or getattr(getattr(model, "wm", None), "borrower", None)
    if b is not None and hasattr(b, "set_positions") and hasattr(w, "users"):
        b.set_positions(list(w.users), w.date)
    return model


def liquidator_fit(liq: list, protocol: str):
    """The liquidator costs a protocol's rollouts use: its primary slippage fit (health factor under 1, the frozen
    split) when its signs agree with the profit gate. Compound v2's does not (daily eligibility does not identify
    its costs; docs/W2_real_fit.md), so its rollouts take the Aave v2 costs, which are the liquidator's own (gas
    units and margin), not the protocol's. The 2026-12-20 sensitivity rows of run_w2_liquidator_real.py (paid gas
    price, "gas_source"; gas units fixed at another protocol's, "fixed_gas_units_from") are never primary, so the
    frozen rollouts keep the base-fee row with fitted gas units. Returns (row, source note)."""
    def primary(p):
        return next((r for r in liq if r["protocol"] == p and r.get("slippage") and r["hf_max"] == 1.0 and "fitted" in r
                     and r.get("test_start", REAL["train_end"]) == REAL["train_end"]
                     and r.get("gas_source", "base_fee") == "base_fee" and not r.get("fixed_gas_units_from")), None)
    own = primary(protocol)
    if own is not None and own.get("coef", {}).get("consistent_with_profit_gate", True):
        return own, f"{protocol} primary slippage fit"
    for p in ("aave_v2", "compound_v2"):
        r = primary(p)
        if p != protocol and r is not None and r.get("coef", {}).get("consistent_with_profit_gate", True):
            return r, f"{protocol} costs not identified (fit contradicts the profit gate); {p} primary slippage fit used"
    if own is not None:
        return own, f"{protocol} primary slippage fit (contradicts the profit gate; no other fit available)"
    r = next(r for r in liq if r["protocol"] == protocol and "fitted" in r)
    return r, f"{protocol} first available fit"


def build_world_model(data: ProtocolData, arm: str, liq_json: Optional[dict] = None, type_seed: Optional[int] = None) -> WorldModel:
    """arm: 'sparse+history', 'dense+history', 'none+history' or 'sparse' (no history features). type_seed seeds the
    fitted borrower's latent-type draws (RealBorrower's own generator); None keeps the default of seed 0, the frozen
    E3 behaviour. Anything else is a sensitivity (run_real_e3_types.py)."""
    gate, history = (arm.split("+")[0], "history" in arm)
    liq = liq_json or json.load(open(os.path.join(data.w2_dir, "w2_liquidator_real.json")))
    fit, source = liquidator_fit(liq, data.protocol)
    kb = _borrower_checkpoint(data, gate, history)
    borrower = real_borrower(data, kb, 0 if type_seed is None else type_seed)
    liquidator = RW.RealLiquidator(fit["fitted"])
    liquidator.source = source
    arb_pt = os.path.join(data.w2_dir, "arbitrageur_daily.pt")        # the daily-step fit; the hourly one if it is missing
    arb = RW.RealArbitrageur(arb_pt if os.path.exists(arb_pt) else os.path.join(data.w2_dir, "arbitrageur.pt"))
    price = RW.RealPrice(os.path.join(data.w2_dir, f"price_process_daily_{gate}.pt"))
    return RW.build_world_model(data.protocol, borrower, liquidator, arb, price, price.X0)


def real_borrower(data: ProtocolData, kb: str, seed: int = 0) -> RW.RealBorrower:
    """The fitted borrower of a checkpoint with the action sizes of the same training period (run_w2_sizes_real.py):
    a rolling fit `..._before2023.pt` takes the sizes before 2023, the main fit those before train_end."""
    m = re.search(r"_before(\d{4})\.pt$", kb)
    path = os.path.join(data.w2_dir, f"sizes_{data.protocol}_before{m.group(1) if m else REAL['train_end'][:4]}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: run experiments/run_w2_sizes_real.py first")
    calib = os.path.join(data.w2_dir, "calib_" + os.path.basename(kb)[:-3] + ".npz")
    if not os.path.exists(calib):
        raise FileNotFoundError(f"{calib}: run experiments/run_w2_calibration_real.py first")
    return RW.RealBorrower(kb, data.actions_npz, seed=seed, sizes_npz=path, calib_npz=calib)


def _borrower_checkpoint(data: ProtocolData, gate: str, history: bool, before_year: Optional[int] = None) -> str:
    """The checkpoint of the chosen K for an arm: w2_borrower_real*.json names the chosen K."""
    tag = ("_history" if history else "") + ("" if gate == "sparse" else f"_{gate}")
    js = os.path.join(data.w2_dir, f"w2_borrower_real{tag}.json")
    K = 6
    if os.path.exists(js):
        for r in json.load(open(js)):
            if r["protocol"] == data.protocol:
                K = int(r["chosen_K"])
    name = f"borrower_{data.protocol}_K{K}{tag}" + (f"_before{before_year}" if before_year else "") + ".pt"
    path = os.path.join(data.w2_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def selection_scale(data: ProtocolData, H: int, train_end: int) -> np.ndarray:
    """The harness's scale: training mean of [liquidated USD, number of liquidations] over H-day windows, non-crisis days before train_end."""
    crisis = crisis_mask(data.days)
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    nliq = data.market["n_liq_debt"].to_numpy(float)
    tr_days = np.arange(train_end)[~crisis[:train_end]]
    sc = [[np.nansum(liq_usd[s: s + H]), nliq[s: s + H].sum()] for s in tr_days[:: H] if s + H <= train_end]
    return np.maximum(np.nanmean(sc, 0), 1e-9)


def segments(y: np.ndarray, u: np.ndarray, keep: np.ndarray, min_len: int = 40) -> List[tuple]:
    """Contiguous runs of kept days as (y, u) series, for the sequence baselines' training and validation."""
    out, start = [], None
    for t in range(len(keep) + 1):
        k = t < len(keep) and keep[t]
        if k and start is None:
            start = t
        elif not k and start is not None:
            if t - start >= min_len:
                out.append((y[start: t], u[start: t]))
            start = None
    return out
