"""Penalty selection for the sparse gate on a held-out pre-crisis regime. The crisis
columns are printed for information only and are never used for selection.
Run: python experiments/scan_gate.py
"""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np, itertools
from wmcredit.data.synthetic_world import generate_training_regimes, build_book, run_regime
from wmcredit.sim.exogenous import DEFAULT_REGIMES, INPUT_NAMES
from wmcredit.sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset
from wmcredit.agents.train import JointTrainer, TrainConfig
G = generate_training_regimes(n=200, T=900, seed=0); world = G["world"]
acts=[ActionDataset.from_logs(r["logs"], r["regime_id"]) for r in G["regimes"].values()]
liqs=[LiquidationDataset.from_logs(r["logs"], r["regime_id"]) for r in G["regimes"].values()]
sers=[SeriesDataset.from_logs(r["logs"], world.cfg.dex_eth_reserve, r["regime_id"]) for r in G["regimes"].values()]
A,L,S=ActionDataset.concat(acts),LiquidationDataset.concat(liqs),SeriesDataset.concat(sers)
# selection on a held-out PRE-CRISIS regime (a fresh draw of calm conditions),
# never on a crisis: the crisis is reported for information only
from wmcredit.sim.exogenous import Regime
val_regime = Regime("calm_val", gas_mean=3.8, vol_mean=-0.2, spur_a_offset=0.0, spur_b_coef=0.5)
logs_v,_ = run_regime(world, build_book(200, np.random.default_rng(8)), val_regime, 500, seed=11)
Av, Lv, Sv = ActionDataset.from_logs(logs_v, 8), LiquidationDataset.from_logs(logs_v, 8), SeriesDataset.from_logs(logs_v, world.cfg.dex_eth_reserve, 8)
logs_c,_ = run_regime(world, build_book(200, np.random.default_rng(9)), DEFAULT_REGIMES["crisis"], 500, seed=10)
Ac, Lc, Sc = ActionDataset.from_logs(logs_c, 9), LiquidationDataset.from_logs(logs_c, 9), SeriesDataset.from_logs(logs_c, world.cfg.dex_eth_reserve, 9)
true = world.borrower.types
for ls, li, rounds in [(5e-3,5.0,12),(2e-3,2.0,12),(1e-2,5.0,12),(5e-3,20.0,12)]:
    tr = JointTrainer(TrainConfig(gate_mode="sparse", em_rounds=rounds, epochs_per_round=2, lambda_inv=li, lambda_sparse=ls, seed=0, restarts=2)).fit(A,L,S)
    acc = max(np.mean(np.array(p)[tr.types()]==true) for p in itertools.permutations(range(3)))
    sel = {c: [INPUT_NAMES[j] for j in v] for c,v in tr.gate.selection().items()}
    hv = tr.held_out_nll(Av, Lv, Sv); ho = tr.held_out_nll(Ac, Lc, Sc)
    print(f"ls={ls} li={li} rounds={rounds} acc={acc:.3f} gate={sel} VALIDATION nll borrower={hv['borrower']:.4f} price={hv['price']:.4f} liq={hv.get('liquidator',float('nan')):.4f} | crisis (information only) borrower={ho['borrower']:.4f} price={ho['price']:.4f} sigma0={tr.price.fitted['sigma0']:.4f}", flush=True)
for mode in ["dense","none"]:
    tr = JointTrainer(TrainConfig(gate_mode=mode, em_rounds=12, epochs_per_round=2, seed=0, restarts=2)).fit(A,L,S)
    hv = tr.held_out_nll(Av, Lv, Sv); ho = tr.held_out_nll(Ac, Lc, Sc)
    print(f"{mode} VALIDATION nll borrower={hv['borrower']:.4f} price={hv['price']:.4f} | crisis (information only) borrower={ho['borrower']:.4f} price={ho['price']:.4f} sigma0={tr.price.fitted['sigma0']:.4f}", flush=True)
