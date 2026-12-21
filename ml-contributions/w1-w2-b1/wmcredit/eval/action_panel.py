"""Per-address daily observations and actions on real chain data: the training
data of the borrower policy (W2) on Aave v2 and Compound v2.

`ActionPanel` hooks into `aave_chain.replay` or `compound_chain.replay`. At the
end of each UTC day it takes a `PositionSnapshot` of every position and turns
it into the protocol quantities z of `agents/features.py`, one row per
borrower. The next day's actions of that borrower are then recorded against
that z, so each row is (what the borrower saw at the end of day t, what it did
on day t + 1). This is the synthetic simulator's order: z first, then the
action.

Rows, conventions fixed before any policy was fitted:
  - an observed borrower at the end of day t has debt worth at least
    `dust_eth`, collateral worth at least its debt (insolvent positions are
    left out: no rule moves them and their owners have mostly left), and no
    unpriced or unsupported asset;
  - the action of day t + 1 is the borrower's largest action by ETH value at
    the end of day t + 1, among top up (deposit of a collateral asset), repay,
    borrow and withdraw (of a collateral asset); a day with none is
    "nothing". `n_kinds` counts the kinds of action taken that day, so days
    with several (a leverage loop of deposit and borrow) can be studied;
  - the size, a fraction in (0, 1), is
        top up    v / (collateral + v)
        repay     v / debt, capped at 1
        borrow    v / (max(borrow capacity - debt, 0) + v)
        withdraw  v / collateral, capped at 1
    with v the action's ETH value and the balances those of the end of day t.
    Top up and borrow use v / (base + v) so a large action maps into (0, 1)
    monotonically. A simulator applying a fitted size inverts the same map;
  - liquidations are the liquidator's action, not the borrower's, and are
    recorded as a flag on the row.

z per borrower, in the order of `agents.features.Z_NAMES`:
  log_hf          log of threshold-weighted collateral over debt, clipped at +-3
  borrow_rate     debt-weighted variable borrow APR of the assets owed
  supply_rate     collateral-weighted supply APR of the assets posted
  utilization     debt-weighted utilization of the assets owed
  lt              collateral-weighted liquidation threshold (Compound: collateral factor)
  ltv_headroom    (borrow capacity - debt) / collateral value
  bonus           collateral-weighted liquidation bonus
  log_coll_value  log collateral value in US dollars
  ret_1           the price-driven change in log health factor over the previous day (the move that led to
                  the observed state, as the simulator's last_ret; 0 on a position's first row)
                  alone, balances and thresholds held at the end of day t

The panel also keeps, per day, the oracle's ETH/USD and USDC/USD prices, from
which the exogenous inputs are built (`build_exogenous`).

Added 2026-12-06, for the slippage term and the activity drift:
  coll_asset      index into `assets` of the borrower's largest collateral asset by value
  coll_amount     whole tokens of that asset held as collateral at the end of day t
  coll_share      that asset's share of the borrower's collateral value
  n_coll_assets   number of collateral assets with a positive balance
  days_since_action   days since the borrower's last recorded action, -1 when
                      no action has been seen since the address entered the panel
  age_days        days since the address entered the panel
  assets          the asset symbols the indices refer to (the snapshot order on the last day)

Added 2026-12-21, for the size of a simulated action:
  net_coll        (deposits - withdrawals of collateral assets) / collateral, over day t + 1
  net_debt        (borrows - repayments) / debt, over day t + 1
Both are signed and cover every action of the day, not only the largest: half
of all withdrawal days, and 8 in 10 of those by Compound v2 borrowers above
$10M, also carry a repayment, a deposit or a borrow. Values are at the prices
of the end of day t + 1 over balances at the end of day t; 0 without an action.

History starts when an address enters the panel, so `days_since_action` is -1
until its first action and `age_days` counts from the first observed day.

Nothing here is a claim. It is training data.
"""
from __future__ import annotations

import datetime as _dt
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .position_panel import _day, _day_end
from .position_snapshots import aave_snapshot, compound_snapshot

ACTIONS = ["nothing", "top_up", "repay", "borrow", "withdraw"]
KIND_TO_ACTION = {"deposit": 1, "repay": 2, "borrow": 3, "withdraw": 4}
LOG_HF_CLIP = 3.0
MERGE_DATE = "2022-09-15"
EPS = 1e-3


def _aave_owner(kind: str, row):
    from ..protocol.aave_chain import DATA, T1, T2, T3, _a, _w
    if kind in ("deposit", "borrow"):
        return _a(row[T2]), _a(row[T1]), _w(row[DATA], 1)
    if kind in ("withdraw", "repay"):
        return _a(row[T2]), _a(row[T1]), _w(row[DATA], 0)
    if kind == "liquidation":
        return _a(row[T3]), None, 0
    return None


def _compound_owner(kind: str, row, state):
    from ..protocol.compound_chain import ADDR, DATA, _w, _wa
    sym = state.symbol.get(row[ADDR])
    d = row[DATA]
    if kind in ("mint", "redeem", "borrow"):
        return _wa(d, 0), sym, _w(d, 1)
    if kind == "repay":
        return _wa(d, 1), sym, _w(d, 2)
    if kind == "liquidation":
        return _wa(d, 1), None, 0
    return None


class ActionPanel:
    def __init__(self, state, protocol: str, dust_eth: float = 0.01, start: Optional[str] = None):
        if protocol not in ("aave_v2", "compound_v2"):
            raise ValueError(protocol)
        self.state, self.protocol, self.dust, self.start = state, protocol, dust_eth, start
        self.day: Optional[str] = None
        self.days: List[str] = []
        self.daily: List[dict] = []                       # per written day: eth_usd, usdc_usd, observed borrowers
        self.users: Dict[str, int] = {}
        self._acts: Dict[str, Dict[int, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self._liquidated: set = set()
        self._prev: Optional[dict] = None                 # the end-of-day observation the next day's actions answer
        self._chunks: Dict[str, list] = defaultdict(list)
        self._last_action: Dict[str, int] = {}            # user -> day index of the last recorded action
        self._last_ret: Dict[str, float] = {}             # user -> price-driven log HF move over the last closed day
        self._first_seen: Dict[str, int] = {}             # user -> day index of the first observation
        self.assets: List[str] = []
        state.action_hooks.append(self._on_action)

    # ---- hooks ------------------------------------------------------------------------------
    def _on_action(self, kind: str, row, state) -> None:
        got = _aave_owner(kind, row) if self.protocol == "aave_v2" else _compound_owner(kind, row, state)
        if got is None:
            return
        user, asset, amount = got
        if kind == "liquidation":
            self._liquidated.add(user)
            return
        if self.protocol == "aave_v2":
            asset = state.symbol.get(asset, asset)
        else:
            kind = {"mint": "deposit", "redeem": "withdraw"}.get(kind, kind)
        if asset is None or not amount:
            return
        self._acts[user][KIND_TO_ACTION[kind]][asset] += amount

    def on_block_time(self, ts: int, state) -> None:
        d = _day(ts)
        if self.day is not None and d != self.day:
            self._close_days(d)
        self.day = d

    def finish(self) -> None:
        if self.day is not None:
            self._close_days((_dt.date.fromisoformat(self.day) + _dt.timedelta(days=1)).isoformat())
            self.day = None

    def _close_days(self, until: str) -> None:
        day = self.day
        while day < until:
            self._close(day, _day_end(day))
            self._acts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
            self._liquidated = set()
            day = (_dt.date.fromisoformat(day) + _dt.timedelta(days=1)).isoformat()

    # ---- per-asset market quantities --------------------------------------------------------
    def _market(self, snap, date: str):
        """(decimals, ltv, borrow APR, supply APR, utilization) per snapshot asset."""
        k = len(snap.assets)
        dec, ltv, br, sr, ut = np.zeros(k), np.zeros(k), np.zeros(k), np.zeros(k), np.zeros(k)
        st = self.state
        if self.protocol == "aave_v2":
            # utilization as total debt over total supplied (the replay does not track the aToken's cash)
            debt_tok = snap.debt.sum(0) if len(snap.users) else np.zeros(k)
            for j, (asset, r) in enumerate(st.pool.reserves.items()):
                c = r.config
                dec[j] = c.decimals
                ltv[j] = c.ltv_bps / 1e4
                br[j] = r.current_variable_borrow_rate / 1e27
                sr[j] = r.current_liquidity_rate / 1e27
                scaled = sum(st.steth_internal.values()) * st.steth_index / 1e27 if asset == st.steth else sum(r.scaled_atoken.values())
                supplied = scaled * (r.normalized_income(self._now) / 1e27) / 10.0 ** c.decimals
                ut[j] = min(debt_tok[j] / supplied, 1.0) if supplied > 0 else 0.0
        else:
            bpy = 2_628_000 if date >= MERGE_DATE else 2_102_400
            for j, s in enumerate(snap.assets):
                m = st.comp.markets[s]
                dec[j] = m.underlying_decimals
                ltv[j] = snap.lt[j]
                denom = m.cash + m.total_borrows - m.total_reserves
                u = m.total_borrows / denom if denom > 0 else 0.0
                ut[j] = u
                model = st.models.get(st.model_of.get(s)) if st.model_of.get(s) else m.model
                rate = None
                if model is not None:
                    try:
                        rate = model.borrow_rate(m.cash, m.total_borrows, m.total_reserves)
                    except Exception:
                        rate = None
                if rate is not None:
                    br[j] = rate / 1e18 * bpy
                    sr[j] = br[j] * u * (1 - m.reserve_factor / 1e18)
        return dec, ltv, br, sr, ut

    # ---- one day ----------------------------------------------------------------------------
    def _close(self, date: str, now: int) -> None:
        self._now = now
        snap = aave_snapshot(self.state, 0, now) if self.protocol == "aave_v2" else compound_snapshot(self.state, 0, now)
        dec, ltv, br, sr, ut = self._market(snap, date)
        p = np.nan_to_num(snap.price, nan=0.0)
        idx = {s: j for j, s in enumerate(snap.assets)}
        snap_pos = {u: i for i, u in enumerate(snap.users)}
        usdc =idx.get("USDC" if self.protocol == "aave_v2" else "cUSDC")
        usdc_usd = float(snap.price[usdc] * snap.eth_usd) if usdc is not None and np.isfinite(snap.price[usdc]) else float("nan")

        # 1. the day's actions answer yesterday's observation
        prev = self._prev
        if prev is not None and (self.start is None or date > self.start):
            n = len(prev["users"])
            action = np.zeros(n, np.int8)
            frac = np.full(n, 0.5, np.float32)
            n_kinds = np.zeros(n, np.int8)
            liq = np.zeros(n, bool)
            net_coll, net_debt = np.zeros(n, np.float32), np.zeros(n, np.float32)
            pos = prev["pos"]
            for user, acts in self._acts.items():
                i = pos.get(user)
                if i is None:
                    continue
                best, best_v, kinds = 0, 0.0, 0
                value = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
                for a, per_asset in acts.items():
                    v = 0.0
                    for asset, amt in per_asset.items():
                        j = idx.get(asset)
                        if j is None or p[j] <= 0:
                            continue
                        if a in (1, 4):                    # top up and withdraw count collateral assets only
                            jp = prev["idx"].get(asset)
                            was = jp is not None and prev["C"][i, jp] > 0
                            si = snap_pos.get(user)
                            if not was and not (si is not None and snap.collateral[si, j] > 0):
                                continue
                        v += amt / 10.0 ** dec[j] * p[j]
                    value[a] = v
                    if v > 0:
                        kinds += 1
                        if v > best_v:
                            best, best_v = a, v
                n_kinds[i] = kinds
                if best:
                    cv, dv, cap = prev["cv"][i], prev["dv"][i], prev["cap"][i]
                    if best == 1:
                        f = best_v / (cv + best_v)
                    elif best == 2:
                        f = best_v / dv
                    elif best == 3:
                        f = best_v / (max(cap - dv, 0.0) + best_v)
                    else:
                        f = best_v / cv
                    action[i] = best
                    net_coll[i] = (value[1] - value[4]) / cv
                    net_debt[i] = (value[3] - value[2]) / dv
                    frac[i] = float(np.clip(f, EPS, 1 - EPS))
            for user in self._liquidated:
                i = pos.get(user)
                if i is not None:
                    liq[i] = True
            # ret_1 of the row is the price-driven change of log HF over the day before the observation (day t), the
            # move the simulator carries as last_ret when the policy acts; the move over day t + 1 (balances and
            # thresholds of the end of day t, prices of the end of day t + 1) is stored for the next row
            pp = np.array([p[idx[s]] if s in idx else 0.0 for s in prev["assets"]])
            wcv_now = prev["C"] @ (pp * prev["lt"])
            dv_now = prev["D"] @ pp
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = np.nan_to_num(np.log(wcv_now / dv_now) - np.log(prev["wcv"] / prev["dv"]), nan=0.0, posinf=0.0, neginf=0.0)
            z = prev["z"].copy()
            z[:, 8] = [self._last_ret.get(u_, 0.0) for u_ in prev["users"]]
            for i_, u_ in enumerate(prev["users"]):
                self._last_ret[u_] = float(ret[i_])
            uid = np.array([self.users.setdefault(u, len(self.users)) for u in prev["users"]], np.int32)
            day_idx = len(self.days)
            dsa = np.full(n, -1, np.int16)
            age = np.zeros(n, np.int16)
            for i, u in enumerate(prev["users"]):
                first = self._first_seen.setdefault(u, day_idx)
                age[i] = min(day_idx - first, 32000)
                last = self._last_action.get(u)
                if last is not None:
                    dsa[i] = min(day_idx - last, 32000)
            # the actions of day t + 1 update the history for the next row
            for i, u in enumerate(prev["users"]):
                if action[i]:
                    self._last_action[u] = day_idx + 1
            self._chunks["days_since_action"].append(dsa)
            self._chunks["age_days"].append(age)
            self._chunks["coll_asset"].append(prev["coll_asset"])
            self._chunks["coll_amount"].append(prev["coll_amount"])
            self._chunks["coll_share"].append(prev["coll_share"])
            self._chunks["n_coll_assets"].append(prev["n_coll"])
            self._chunks["user"].append(uid)
            self._chunks["day"].append(np.full(n, day_idx, np.int32))
            self._chunks["z"].append(z.astype(np.float32))
            self._chunks["action"].append(action)
            self._chunks["frac"].append(frac)
            self._chunks["n_kinds"].append(n_kinds)
            self._chunks["net_coll"].append(net_coll)
            self._chunks["net_debt"].append(net_debt)
            self._chunks["liquidated"].append(liq)
            self._chunks["debt_eth"].append(prev["dv"].astype(np.float32))
            self.days.append(date)
            self.daily.append({"date": date, "eth_usd": prev["eth_usd"], "usdc_usd": prev["usdc_usd"], "n": n,
                               "n_act": int((action > 0).sum()), "n_liq": int(liq.sum())})

        # 2. today's end-of-day observation
        self._prev = self._observe(snap, p, ltv, br, sr, ut, usdc_usd)

    def _observe(self, snap, p, ltv, br, sr, ut, usdc_usd) -> dict:
        C, D = snap.collateral, snap.debt
        bad = set(snap.flags.get("unpriced", [])) | set(snap.flags.get("unsupported", []))
        cv, dv = C @ p, D @ p
        wcv = C @ (p * snap.lt)
        cap = C @ (p * ltv)
        keep = (dv >= self.dust) & (cv >= dv) & np.array([u not in bad for u in snap.users], bool) if len(snap.users) else np.zeros(0, bool)
        C, D, cv, dv, wcv, cap = C[keep], D[keep], cv[keep], dv[keep], wcv[keep], cap[keep]
        users = [u for u, k in zip(snap.users, keep) if k]
        cvp, dvp = C * p, D * p
        z = np.zeros((len(users), 9))
        if len(users):
            z[:, 0] = np.clip(np.log(np.maximum(wcv / dv, 1e-12)), -LOG_HF_CLIP, LOG_HF_CLIP)
            z[:, 1] = dvp @ br / dv
            z[:, 2] = cvp @ sr / cv
            z[:, 3] = dvp @ ut / dv
            z[:, 4] = wcv / cv
            z[:, 5] = (cap - dv) / cv
            z[:, 6] = cvp @ snap.bonus / cv
            z[:, 7] = np.log(np.maximum(cv * snap.eth_usd, 1e-6)) if np.isfinite(snap.eth_usd) else np.log(np.maximum(cv, 1e-6))
        # the largest collateral asset per borrower, for the liquidator's slippage term
        if len(users):
            j_max = np.argmax(cvp, axis=1)
            coll_amount = C[np.arange(len(users)), j_max]
            coll_share = cvp[np.arange(len(users)), j_max] / np.maximum(cv, 1e-12)
            n_coll = (C > 0).sum(1)
        else:
            j_max = np.zeros(0, int); coll_amount = np.zeros(0); coll_share = np.zeros(0); n_coll = np.zeros(0, int)
        self.assets = list(snap.assets)
        return {"users": users, "pos": {u: i for i, u in enumerate(users)}, "C": C, "D": D, "cv": cv, "dv": dv, "wcv": wcv, "cap": cap,
                "z": z, "assets": list(snap.assets), "idx": {s: j for j, s in enumerate(snap.assets)}, "lt": snap.lt.copy(),
                "eth_usd": float(snap.eth_usd), "usdc_usd": usdc_usd,
                "coll_asset": j_max.astype(np.int16), "coll_amount": coll_amount.astype(np.float32),
                "coll_share": coll_share.astype(np.float32), "n_coll": n_coll.astype(np.int8)}

    # ---- output -----------------------------------------------------------------------------
    def arrays(self) -> dict:
        out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in self._chunks.items()}
        users = [None] * len(self.users)
        for u, i in self.users.items():
            users[i] = u
        out["users"] = np.array(users)
        out["days"] = np.array(self.days)
        out["eth_usd"] = np.array([d["eth_usd"] for d in self.daily])
        out["usdc_usd"] = np.array([d["usdc_usd"] for d in self.daily])
        out["protocol"] = self.protocol
        out["assets"] = np.array(self.assets)
        return out

    def save(self, path: str) -> None:
        np.savez_compressed(path, **self.arrays())


def build_exogenous(days: np.ndarray, eth_usd: np.ndarray, usdc_usd: np.ndarray, gas_csv: Optional[str] = None) -> tuple:
    """Daily market-wide inputs for the exogenous gate, each known at the end of day t:
       vol_7d      log of the 7-day realized volatility of the ETH/USD oracle price (daily log returns)
       peg         USDC/USD from the oracle, minus 1
       eth_ret     the day's ETH/USD log return
       congestion  mean gas used over gas limit per block (the one gas measure the extract has before London)
    Returns (names, x [days, 4])."""
    lr = np.diff(np.log(np.where(eth_usd > 0, eth_usd, np.nan)), prepend=np.nan)
    lr = np.nan_to_num(lr, nan=0.0)
    vol = np.array([lr[max(0, t - 6): t + 1].std() if t >= 1 else 0.0 for t in range(len(lr))])
    x = np.zeros((len(days), 4))
    x[:, 0] = np.log(np.maximum(vol, 1e-4))
    x[:, 1] = np.nan_to_num(usdc_usd - 1.0, nan=0.0)
    x[:, 2] = lr
    if gas_csv is not None:
        import pandas as pd
        g = pd.read_csv(gas_csv).set_index("date")["gas_used_over_limit_mean"]
        x[:, 3] = np.array([g.get(d, np.nan) for d in days])
        x[:, 3] = np.nan_to_num(x[:, 3], nan=float(np.nanmean(x[:, 3])) if np.isfinite(x[:, 3]).any() else 0.0)
    return ["vol_7d", "peg", "eth_ret", "congestion"], x
