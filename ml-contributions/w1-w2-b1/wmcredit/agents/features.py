"""Protocol quantities z that agent policies observe (the only channel through
which governance parameters reach agents: policy invariance).

Per position: log health factor, borrow rate, supply rate, utilization,
liquidation threshold, LTV headroom, liquidation bonus, log collateral value,
last oracle log return. The feature vector is built from the fast protocol
layer; the exact engine produces the same quantities (agent_observables).
"""
from __future__ import annotations

import numpy as np

from ..protocol import fast

Z_NAMES = ["log_hf", "borrow_rate", "supply_rate", "utilization", "lt", "ltv_headroom", "bonus", "log_coll_value", "ret_1"]
Z_DIM = len(Z_NAMES)
LOG_HF_CLIP = 3.0


def position_features(collateral: np.ndarray, debt: np.ndarray, price: np.ndarray, params: fast.MarketParams,
                      borrow_rate: float, supply_rate: float, utilization: float, ret_1: float) -> np.ndarray:
    n = collateral.shape[0]
    hf = fast.health_factor(collateral, debt, price, params.lt)
    with np.errstate(divide="ignore"):
        log_hf = np.clip(np.log(np.maximum(hf, 1e-12)), -LOG_HF_CLIP, LOG_HF_CLIP)
    cv = fast.collateral_value(collateral, price)
    dv = fast.debt_value(debt, price)
    lt = fast.avg_liquidation_threshold(collateral, price, params.lt)
    ltv_cap = (collateral * price * params.ltv).sum(1)
    headroom = np.where(cv > 0, (ltv_cap - dv) / np.maximum(cv, 1e-12), 0.0)
    bonus = np.full(n, float(params.bonus[0]))
    z = np.stack([log_hf, np.full(n, borrow_rate), np.full(n, supply_rate), np.full(n, utilization), lt,
                  headroom, bonus, np.log(np.maximum(cv, 1e-6)), np.full(n, ret_1)], 1)
    return z
