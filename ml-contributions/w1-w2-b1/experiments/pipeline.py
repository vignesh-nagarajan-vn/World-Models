"""Shared pieces of the synthetic experiments: the truth data, the trained
arms, the crisis and event histories, and the model variants of the ablation
grid. Every random stream uses the same seed offsets as run_smoke.py, so the
data equal that script's for the same seed and size, and its checkpoints
(trained arms) can be reused instead of retrained.
"""
from __future__ import annotations

import copy
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

from protocol_config import CONFIG
from wmcredit.agents.price_process import innovations
from wmcredit.agents.train import JointTrainer, TrainConfig
from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline
from wmcredit.baselines.common import aggregate_series
from wmcredit.data.synthetic_world import aave_v2_params, build_book, make_true_world, world_in_regime
from wmcredit.protocol.learned import LearnedProtocol
from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
from wmcredit.sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset
from wmcredit.world_model import WorldModel, outcomes_of

SP, TR, TH = CONFIG["splits"], CONFIG["training"], CONFIG["thresholds"]


def sizes(quick: bool) -> dict:
    return CONFIG["sizes"]["quick" if quick else "full"]


def build_truth(sz: dict, seed: int) -> dict:
    n, T = sz["n"], sz["T_train"]
    world, _ = make_true_world(n, seed)
    names = list(SP["train_regimes"])
    acts, liqs, sers, agg, logs_by, states = [], [], [], [], {}, {}
    for k, name in enumerate(names):
        st = build_book(n, np.random.default_rng(seed + 100 + k))
        states[name] = st.copy()
        rng = np.random.default_rng(seed + 200 + k)
        X = sample_inputs(DEFAULT_REGIMES[name], T, rng)
        logs = world_in_regime(world, DEFAULT_REGIMES[name]).simulator().run(st, X, rng)
        logs_by[name] = (logs, X)
        acts.append(ActionDataset.from_logs(logs, k)); liqs.append(LiquidationDataset.from_logs(logs, k))
        sers.append(SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve, k))
        agg.append(aggregate_series(logs, st.params))
    return {"world": world, "names": names, "train_logs": logs_by, "train_states": states, "A": ActionDataset.concat(acts),
            "L": LiquidationDataset.concat(liqs), "S": SeriesDataset.concat(sers), "agg_series": agg}


def train_arm(mode: str, K: int, sz: dict, seed: int, data: dict, lambda_sparse=None, lambda_inv=None) -> JointTrainer:
    cfg = TrainConfig(K=K, gate_mode=mode, em_rounds=sz["em_rounds"], epochs_per_round=TR["epochs_per_round"],
                      lambda_inv=TR["lambda_inv"] if lambda_inv is None else lambda_inv,
                      lambda_sparse=TR["lambda_sparse"] if lambda_sparse is None else lambda_sparse, seed=seed)
    return JointTrainer(cfg).fit(data["A"], data["L"], data["S"])


def _cached(path, make):
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = make()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    return obj


def load_or_train(smoke_dir, cache_dir, sz: dict, seed: int, data: dict, k1_modes=("sparse",)):
    """(arms, k1): the three K=3 arms and the K=1 arms for `k1_modes`. Arms
    saved by run_smoke.py in `smoke_dir` are reused; the rest are trained and
    cached in `cache_dir`."""
    arms = None
    p = os.path.join(smoke_dir, "ckpt_arms.pkl") if smoke_dir else None
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            arms = pickle.load(f)
    if not arms or set(arms) != {"sparse", "dense", "none"}:
        arms = _cached(os.path.join(cache_dir, "ckpt_arms.pkl"), lambda: {m: train_arm(m, 3, sz, seed, data) for m in ("sparse", "dense", "none")})
    k1 = {}
    for m in k1_modes:
        p = os.path.join(smoke_dir, "ckpt_k1.pkl") if (smoke_dir and m == "sparse") else None
        if p and os.path.exists(p):
            with open(p, "rb") as f:
                k1[m] = pickle.load(f)
        else:
            k1[m] = _cached(os.path.join(cache_dir, f"ckpt_k1_{m}.pkl"), lambda m=m: train_arm(m, 1, sz, seed, data))
    return arms, k1


def run_with_snapshots(sim, state, X, rng, snap_times):
    logs, snaps = [], {}
    for t in range(X.shape[0]):
        if t in snap_times:
            snaps[t] = state.copy()
        logs.append(sim.step(state, X[t], rng))
    return logs, snaps


def crisis_windows(world, sz: dict, seed: int) -> dict:
    """The RQ2 crisis of run_smoke.py with its evaluation windows."""
    n, T, H, ctx = sz["n"], sz["T_crisis"], sz["H"], SP["rq2_context_steps"]
    st = build_book(n, np.random.default_rng(seed + 300))
    rng = np.random.default_rng(seed + 400)
    X = sample_inputs(DEFAULT_REGIMES["crisis"], T, rng)
    windows = list(range(ctx, T - H, max(H, (T - H - ctx) // 4)))[:SP["rq2_max_windows"]]
    logs, snaps = run_with_snapshots(world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator(), st, X, rng, set(windows))
    ser = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve, 9)
    return {"logs": logs, "snaps": snaps, "X": X, "windows": windows, "eps": innovations(ser.ret, ser.flow_in, world.price.psi), "H": H}


def crisis_runs(world, sz: dict, seed: int, snap_times=()) -> list:
    """The RQ3 crisis runs of run_smoke.py: (initial state, X, logs, eps, snapshots)."""
    out = []
    for s in range(sz["n_crisis"]):
        st = build_book(sz["n"], np.random.default_rng(seed + 700 + s)); st0 = st.copy()
        rng = np.random.default_rng(seed + 800 + s)
        X = sample_inputs(DEFAULT_REGIMES["crisis"], sz["T_crisis"], rng)
        logs, snaps = run_with_snapshots(world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator(), st, X, rng, set(snap_times))
        ser = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve)
        out.append((st0, X, logs, innovations(ser.ret, ser.flow_in, world.price.psi), snaps))
    return out


def event_history(world, sz: dict, seed: int, behavior_change: bool = False, n_truth=None) -> dict:
    """The RQ1 history of run_smoke.py: a calm regime, placebo windows, then
    the liquidation threshold goes 82.5% -> 80% and the LTV 80% -> 77.5%."""
    n, H = sz["n"], sz["H"]
    n_truth = n_truth or sz["n_samples"]
    params_old = aave_v2_params()
    params_new = params_old.copy(); params_new.lt[0] = 0.80; params_new.ltv[0] = 0.775
    st = build_book(n, np.random.default_rng(seed + 500))
    rng = np.random.default_rng(seed + 600)
    T_e, t_event, n_pl = SP["rq1_history_multiple_of_H"] * H, SP["rq1_event_at_multiple_of_H"] * H, sz["n_placebo"]
    regime = DEFAULT_REGIMES[SP["rq1_event_regime"]]
    X = sample_inputs(regime, T_e, rng)
    starts = [H // 2 + i * ((t_event - H - H // 2) // n_pl) for i in range(n_pl)]
    world_e = world_in_regime(world, regime)
    world_post = copy.deepcopy(world_e)
    if behavior_change:
        world_post.borrower.b[0, 1] += 1.5
        world_post.borrower.b[2, 3] -= 1.0
    sim = world_e.simulator()
    logs, snaps = [], {}
    for t in range(T_e):
        if t in starts or t == t_event:
            snaps[t] = st.copy()
        if t == t_event:
            st.params = params_new.copy()
            sim = world_post.simulator()
        logs.append(sim.step(st, X[t], rng))
    ser = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve)
    eps = innovations(ser.ret, ser.flow_in, world.price.psi)
    s0 = snaps[t_event]
    debt0, bad0 = s0.debt[:, 1].sum(), s0.bad_debt
    obs = outcomes_of(logs[t_event: t_event + H], debt0, bad0)
    Xw, ew = X[t_event: t_event + H], eps[t_event: t_event + H]

    def mu(w, params):
        out = []
        for k in range(n_truth):
            s = s0.copy(); s.params = params.copy()
            out.append(outcomes_of(w.with_price_path(ew).simulator().run(s, Xw, np.random.default_rng(777 + k)), debt0, bad0))
        return np.array(out).mean(0)
    mu_oo, mu_no, mu_nn = mu(world_e, params_old), mu(world_e, params_new), mu(world_post, params_new)
    return {"state": s0, "X": Xw, "eps": ew, "observed": obs, "params_old": params_old, "params_new": params_new,
            "truth": {"composition": mu_no - mu_oo, "behavioral": mu_nn - mu_no, "total": mu_nn - mu_oo},
            "snaps": snaps, "logs": logs, "X_all": X, "eps_all": eps, "t_event": t_event, "placebo_starts": starts, "H": H}


def make_model(cfg, protocol: str, agents: str, gate: str, arms: dict, k1: dict, learned: LearnedProtocol):
    """One cell of the ablation grid. Returns (model, collapse_book): a model
    with rollout / with_price_path / simulator, and whether cascade
    simulations must start from the collapsed book."""
    rules = learned if protocol == "learned" else None
    if agents == "types_k3":
        tr = arms[gate]
        return WorldModel(cfg, tr.borrower, tr.liquidator, tr.arbitrageur, tr.price, tr.gate, tr.types(), rules), False
    tr = k1[gate]
    wm = WorldModel(cfg, tr.borrower, tr.liquidator, tr.arbitrageur, tr.price, tr.gate, None, rules)
    if agents == "pooled_k1":
        return wm, False
    if agents == "aggregate_book":
        return AggregateBorrowerBaseline(wm), True
    raise ValueError(agents)


def fit_learned_protocol(data: dict) -> LearnedProtocol:
    return LearnedProtocol.fit([data["train_logs"][nm][0] for nm in data["names"]])
