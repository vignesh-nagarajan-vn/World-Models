"""Checks on the real-data fit helpers added 2026-12-06: the liquidator fit's profit is the simulator's, the
exchange-depth slope drops negative lambdas, params_by_day reads both bonus conventions, and the dead-zone
guard falls back to the pool fee when the classes do not separate."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

from wmcredit.agents.liquidator import optimal_sale  # noqa: E402
from wmcredit.sim.amm import ConstantProductPool  # noqa: E402
from wmcredit.eval import exchange_depth as XD  # noqa: E402


def test_liquidator_fit_profit_matches_simulator_objective():
    import run_w2_liquidator_real as L
    X, Y, f, bonus = 10_000.0, 20_000_000.0, 0.003, 0.05
    px = Y / X
    pool = ConstantProductPool(X, Y, f)
    for c_max in (50.0, 500.0, 2000.0):
        c = optimal_sale(pool, px, bonus, c_max)
        gross = c * px * bonus / (1 + bonus)
        slip = c * px - L.slippage_proceeds_usd(c, X, Y, f)
        net_fit = gross - slip
        net_sim = pool.quote_sell(c) - c * px / (1 + bonus)
        assert net_fit == pytest.approx(net_sim, rel=1e-9)
        assert net_sim >= pool.quote_sell(c_max) - c_max * px / (1 + bonus) - 1e-9     # c* is never worse than selling everything


def test_transmitted_slope_drops_negative_lambda():
    assert XD.transmitted_slope(-1e-6, 1e5)["L_phi"] == 0.0
    s = XD.transmitted_slope(2e-6, 1e6)
    assert 0 < s["L_phi"] < 2e-6 and s["k"] == pytest.approx(2e-6 * 0.997 * 1e6 / 1.997)
    import pandas as pd
    depth = pd.DataFrame({"asset": ["WETH"] * 3, "date": ["2021-01-01", "2021-01-02", "2021-01-03"],
                          "kyle_lambda": [1e-6, -1e-6, 2e-6], "kyle_se": [1e-7] * 3, "amihud": [0.0] * 3, "usd_volume": [1.0] * 3})
    d = XD.daily_L_phi(depth, {"2021-01-01": 1e5, "2021-01-02": 1e5, "2021-01-03": 1e5})
    assert list(d.date) == ["2021-01-01", "2021-01-03"]


def test_bonus_fraction_reads_both_conventions():
    import real_common as RC
    assert RC._bonus_frac(np.array([10500.0, 10800.0])).tolist() == pytest.approx([0.05, 0.08])
    assert RC._bonus_frac(np.array([500.0, 800.0, 0.0])).tolist() == pytest.approx([0.05, 0.08, 0.0])


def test_dead_zone_guard_falls_back_to_pool_fee():
    import pandas as pd
    import run_w2_arb_price_real as A
    rng = np.random.default_rng(0)
    n = 2000
    gap = rng.normal(0, 0.002, n)
    flow = rng.normal(0, 0.004 * 1e5, n)                     # flow unrelated to the gap: the classes do not separate
    df = pd.DataFrame({"gap": gap, "gap_next": gap * 0.1, "log_gas": rng.normal(3, 0.5, n), "net_eth_flow": flow})
    r = A.fit_arbitrageur(df, 1e5)
    assert r["tau_dead_zone"] == A.TAU_FALLBACK and r["dead_zone_fit"]["tau_source"].startswith("fallback")
    assert r["fitted"]["threshold"] == pytest.approx(A.TAU_FALLBACK)


def test_psi_rule_prefers_a_clear_negative_regression_else_the_kyle_bound():
    from run_w2_arb_price_real import psi_rule
    kyle = {"psi_median": 1.0}
    assert psi_rule({"psi": -0.4, "se": 0.1}, kyle)["psi"] == -0.4
    assert psi_rule({"psi": -0.4, "se": 0.1}, kyle)["source"] == "lagged regression"
    weak = psi_rule({"psi": -0.11, "se": 0.08}, kyle)          # negative but within two standard errors of zero
    assert weak["psi"] == -1.0 and weak["source"] == "kyle_lambda_bound"
    wrong_sign = psi_rule({"psi": 0.05, "se": 0.01}, kyle)      # a clear positive slope is reverse causality, never impact
    assert wrong_sign["psi"] == -1.0
    none = psi_rule({"psi": 0.05, "se": 0.01}, None)
    assert none["psi"] == 0.0 and none["source"] == "none"


def test_price_process_reads_last_steps_flow():
    """The regressor of the price process is the previous step's DEX flow (the simulator applies last step's
    arbitrage flow to this step's return), at the hourly and the daily step."""
    import pandas as pd
    from run_w2_arb_price_real import to_daily
    idx = pd.date_range("2021-01-01", periods=240, freq="h", tz="UTC")
    df = pd.DataFrame(index=idx)
    df["p_cex"] = 1000.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 240)))
    df["p_dex"] = df["p_cex"]
    df["net_eth_flow"] = np.arange(240, dtype=float)
    for c in ("dex_usd_volume", "cex_usd_volume", "log_gas", "congestion", "peg"):
        df[c] = 1.0
    df["eth_depth"] = 1e5; df["crisis"] = False; df["env"] = 0
    df["flow_prev"] = df["net_eth_flow"].shift(1).fillna(0.0)        # build_series's definition
    assert df["flow_prev"].iloc[5] == df["net_eth_flow"].iloc[4]
    d = to_daily(df)
    full = df.groupby(df.index.floor("D"))["net_eth_flow"].sum()
    last = d.index[-1]
    assert d["flow_prev"].loc[last] == full.loc[last - pd.Timedelta(days=1)]        # yesterday's summed flow


def test_real_arbitrageur_dex_leg_carries_one_over_one_plus_k(tmp_path):
    """M3 P2's split: with impact psi and reserve X the DEX leg closes 1 / (1 + k) of the fraction, k = |psi| (1 - f) X / ((2 - f) X0);
    without impact it closes all of it (the synthetic convention)."""
    import torch
    from wmcredit.agents.arbitrageur import ArbitrageurPolicy
    from wmcredit.data import real_world as RW
    pol = ArbitrageurPolicy(x_dim=1).double()
    pt = tmp_path / "arb.pt"
    torch.save({"arbitrageur": pol.state_dict(), "tau": 0.003, "X0": 1e5}, pt)
    arb = RW.RealArbitrageur(str(pt))

    class S:
        dex = ConstantProductPool(3.5e5, 3.5e5 * 1500.0, 0.003)
    assert arb.dex_share(S()) == 1.0
    arb.set_impact(-1.0, 1e5)
    k = 1.0 * (1 - 0.003) * 3.5e5 / ((2 - 0.003) * 1e5)
    assert arb.dex_share(S()) == pytest.approx(1.0 / (1.0 + k))
    assert k > 1.0                                                  # the late-2022 regime, where the whole-fraction leg diverges


def test_liquidator_fit_falls_back_to_aave_costs_when_compound_contradicts_the_gate():
    import real_common as RC
    te = RC.REAL["train_end"]
    liq = [{"protocol": "aave_v2", "hf_max": 1.0, "slippage": True, "test_start": te, "fitted": {"alpha": 0.02, "gas_units": 3.6e5, "margin": 166.0},
            "coef": {"consistent_with_profit_gate": True}},
           {"protocol": "compound_v2", "hf_max": 1.0, "slippage": True, "test_start": te, "fitted": {"alpha": 1e-12, "gas_units": 2e15, "margin": 5e12},
            "coef": {"consistent_with_profit_gate": False}},
           {"protocol": "compound_v2", "hf_max": 1.0, "slippage": True, "test_start": "2023-01-01", "fitted": {"alpha": 0.5, "gas_units": 1.0, "margin": 1.0},
            "coef": {"consistent_with_profit_gate": True}}]
    own, note = RC.liquidator_fit(liq, "aave_v2")
    assert own["fitted"]["gas_units"] == 3.6e5 and note.startswith("aave_v2 primary")
    fb, note = RC.liquidator_fit(liq, "compound_v2")
    assert fb["protocol"] == "aave_v2" and "not identified" in note        # never the degenerate fit, never the 2023 sensitivity split
