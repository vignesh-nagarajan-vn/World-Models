"""Synthetic governance events with known effects, and misspecified variants.

One call builds a calm history with a block of placebo windows, then a
governance change, and returns everything E1 needs (eval/intervention.py)
together with the truth: the composition effect, and the behavioral effect
both as it happened and as the parameter change caused it.

Scenarios (the `Scenario` fields):

  well specified         the change moves agents to new z and nothing else
  invariance broken      borrowers respond to the change itself, not only to
                         z: their policy shifts by `level_post` at execution
  anticipation           the same shift starts `lead` steps before execution,
                         so the placebo windows nearest the event are not clean
  confounder at event    a hidden variable shifts behavior from the execution
                         step on, for reasons unrelated to the change. Behavior
                         did change; the change did not cause it
  persistent confounder  a hidden slow AR(1) variable moves behavior all the
                         time, and governance acts when it is high
  large change           a large threshold cut on a safe book, with the true
                         policies as the model: nothing is misspecified, but
                         the event window is far noisier than any placebo
  poor overlap           the model was trained on a safe book of cautious and
                         passive borrowers that never came near liquidation,
                         a large threshold cut pushes the book there, and the
                         model's policy is wrong where it has no data
                         (`SupportLimitedBorrower`)

A behavior shift of level s adds s x `delta_b` to the true borrower's action
logits. The hidden variable works the same way, so a model that sees only z
and the exogenous inputs cannot tell the two apart.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..agents.borrower import TrueBorrower, default_true_borrower
from ..agents.features import Z_NAMES
from ..agents.price_process import ReplayPriceProcess, innovations
from ..eval.intervention import Window
from ..sim.exogenous import DEFAULT_REGIMES, INPUT_NAMES, sample_inputs
from ..sim.simulator import ActionDataset, SeriesDataset, Simulator, StepLog
from ..world_model import OUTCOMES, WorldModel, outcomes_of
from .synthetic_world import TrueWorld, aave_v2_params, build_book, make_true_world, world_in_regime

OBS_NAMES = list(Z_NAMES) + list(INPUT_NAMES)


def default_shift(K: int = 3) -> np.ndarray:
    """Logit shift per unit level: every type repays more, the cautious type
    tops up more, and the leverage seekers borrow less."""
    d = np.zeros((K, 5))
    d[:, 2] += 1.0
    d[0, 1] += 1.5
    d[2, 3] -= 1.0
    return d


@dataclass
class ShiftedBorrower:
    """The true borrower with `level` x `delta_b` added to its logits. `level`
    is set step by step by the history generator."""
    base: TrueBorrower
    delta_b: np.ndarray
    level: float = 0.0

    @property
    def types(self):
        return self.base.types

    def act(self, z, x, rng, types=None):
        if self.level == 0.0:
            return self.base.act(z, x, rng, types)
        return dataclasses.replace(self.base, b=self.base.b + self.level * self.delta_b).act(z, x, rng, types)


@dataclass
class SupportLimitedBorrower:
    """A policy that is right where it has data and wrong where it has none:
    the true borrower for positions whose log health factor is at or above
    `min_log_hf` (the lowest value in its training data), and the passive type
    below it. Stands in for a learned policy that extrapolates badly."""
    base: TrueBorrower
    min_log_hf: float
    passive_type: int = 1

    @property
    def types(self):
        return self.base.types

    def act(self, z, x, rng, types=None):
        t = np.array(self.base.types if types is None else types).copy()
        t[z[:, 0] < self.min_log_hf] = self.passive_type
        return self.base.act(z, x, rng, types=t)


@dataclass
class Scenario:
    name: str = "well_specified"
    lt_new: float = 0.80
    ltv_new: float = 0.775
    level_post: float = 0.0            # behavior shift caused by the change (0 = policy invariance holds)
    lead: int = 0                      # steps before execution at which that shift starts
    confounder: str = "none"           # "none" | "at_event" | "persistent"
    confounder_level: float = 1.0      # shift level of the hidden variable (its sd when persistent)
    confounder_ar: float = 0.995
    regime: str = "calm_2021"
    hf_mix: Optional[tuple] = None     # book mixture; None = the default book
    type_mix: Optional[tuple] = None   # shares of the three borrower types; None = the default world
    limited_model: bool = False        # the model's policy is wrong outside its training support

    @property
    def causal_behavior_change(self) -> bool:
        return self.level_post != 0.0


SCENARIOS: Dict[str, Scenario] = {
    "well_specified": Scenario("well_specified"),
    "invariance_broken": Scenario("invariance_broken", level_post=1.0),
    "invariance_broken_anticipated": Scenario("invariance_broken_anticipated", level_post=1.0, lead=96),
    "confounder_at_event": Scenario("confounder_at_event", confounder="at_event", confounder_level=1.0),
    "confounder_persistent": Scenario("confounder_persistent", confounder="persistent", confounder_level=0.7),
    "large_change": Scenario("large_change", lt_new=0.45, ltv_new=0.40, hf_mix=((2.0, 3.0, 0.6), (3.0, 5.0, 0.4)), type_mix=(0.6, 0.4, 0.0)),
    "poor_overlap": Scenario("poor_overlap", lt_new=0.45, ltv_new=0.40, hf_mix=((2.0, 3.0, 0.6), (3.0, 5.0, 0.4)),
                             type_mix=(0.6, 0.4, 0.0), limited_model=True),
    "poor_overlap_moderate": Scenario("poor_overlap_moderate", lt_new=0.60, ltv_new=0.55, hf_mix=((2.0, 3.0, 0.6), (3.0, 5.0, 0.4)),
                                      type_mix=(0.6, 0.4, 0.0), limited_model=True),
}


@dataclass
class EventData:
    scenario: Scenario
    event: Window
    placebos: List[Window]
    truth: Dict[str, np.ndarray]       # composition, behavioral (as it happened), behavioral_causal, total
    model: WorldModel                  # the pre-event policies (an oracle, or the support-limited one)
    ref_obs: np.ndarray                # observations of the pre-event history: the model's training data
    actions: ActionDataset             # the same history as the schema's per-address action data
    logs: List[StepLog]
    X: np.ndarray
    t_event: int
    level: np.ndarray                  # the behavior level path, hidden from the model
    params_old: object
    params_new: object
    meta: dict = field(default_factory=dict)


def _run(world: TrueWorld, borrower: ShiftedBorrower, state, X, level, rng, params_at: Optional[dict] = None, eps=None, snaps_at=()):
    """Step the true world with a level path. `params_at` maps a step to the
    parameters that take effect there; `eps` replays exchange innovations."""
    price = ReplayPriceProcess(eps, world.price.psi) if eps is not None else world.price
    sim = Simulator(world.cfg, borrower, world.liquidator, world.arbitrageur, price, world.gate)
    logs, snaps = [], {}
    for t in range(X.shape[0]):
        if t in snaps_at:
            snaps[t] = state.copy()
        if params_at and t in params_at:
            state.params = params_at[t].copy()
        borrower.level = float(level[t])
        logs.append(sim.step(state, X[t], rng))
    borrower.level = 0.0
    return logs, snaps


def simulate_event(sc: Scenario, n: int = 80, H: int = 48, n_placebo: int = 39, seed: int = 0, n_truth: int = 16,
                   delta_b: Optional[np.ndarray] = None, world: Optional[TrueWorld] = None) -> EventData:
    world = world or make_true_world(n, seed)[0]
    if sc.type_mix is not None:
        world = dataclasses.replace(world, borrower=default_true_borrower(n, np.random.default_rng(seed), mix=sc.type_mix))
    world = world_in_regime(world, DEFAULT_REGIMES[sc.regime])
    delta_b = default_shift(world.borrower.b.shape[0]) if delta_b is None else delta_b
    rng = np.random.default_rng(seed + 31_000)
    n_cand = 10 if sc.confounder == "persistent" else 1
    first = H // 2 + n_placebo * H                         # earliest execution step with n_placebo clean windows before it
    T = first + (n_cand - 1) * H + H
    X = sample_inputs(DEFAULT_REGIMES[sc.regime], T, rng)
    # hidden variable
    u = np.zeros(T)
    if sc.confounder == "persistent":
        s = sc.confounder_level * np.sqrt(1 - sc.confounder_ar ** 2)
        v = sc.confounder_level * rng.standard_normal()
        for t in range(T):
            v = sc.confounder_ar * v + s * rng.standard_normal()
            u[t] = v
        cands = [first + j * H for j in range(n_cand)]
        t_event = int(max(cands, key=lambda t: u[t: t + H].mean()))      # governance acts when the hidden variable is high
    else:
        t_event = first
        if sc.confounder == "at_event":
            u[t_event:] = sc.confounder_level
    caused = np.zeros(T)
    caused[max(t_event - sc.lead, 0):] = sc.level_post
    level = u + caused
    starts = [t_event - (k + 1) * H for k in range(n_placebo)][::-1]
    params_old = aave_v2_params()
    params_new = params_old.copy(); params_new.lt[0] = sc.lt_new; params_new.ltv[0] = sc.ltv_new
    kw = {"hf_mix": sc.hf_mix} if sc.hf_mix is not None else {}
    state = build_book(n, np.random.default_rng(seed + 32_000), **kw)
    borrower = ShiftedBorrower(world.borrower, delta_b)
    logs, snaps = _run(world, borrower, state, X[: t_event + H], level, np.random.default_rng(seed + 33_000),
                       {t_event: params_new}, None, set(starts) | {t_event})
    ser = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve)
    eps = innovations(ser.ret, ser.flow_in, world.price.psi)

    def window(t0, new=None):
        s0 = snaps[t0]
        obs = outcomes_of(logs[t0: t0 + H], s0.debt[:, 1].sum(), s0.bad_debt)
        return Window(s0, X[t0: t0 + H], eps[t0: t0 + H], obs, params_old, new)
    event = window(t_event, params_new)
    placebos = [window(t) for t in starts]

    # ---- truth, conditional on the realised innovations (M2's mu)
    s0 = snaps[t_event]
    debt0, bad0 = s0.debt[:, 1].sum(), s0.bad_debt

    def mu(params, lvl):
        out = []
        for k in range(n_truth):
            st = s0.copy(); st.params = params.copy()
            lg, _ = _run(world, ShiftedBorrower(world.borrower, delta_b), st, event.X, lvl, np.random.default_rng(seed + 34_000 + k), None, event.eps)
            out.append(outcomes_of(lg, debt0, bad0))
        return np.array(out).mean(0)
    zero = np.zeros(H)
    lv_actual = level[t_event: t_event + H]
    lv_noncausal = u[t_event: t_event + H]
    mu_oo, mu_no, mu_nn = mu(params_old, zero), mu(params_new, zero), mu(params_new, lv_actual)
    mu_nc = mu(params_new, lv_noncausal) if sc.causal_behavior_change and np.any(lv_noncausal != 0) else (mu_no if sc.causal_behavior_change else mu_nn)
    truth = {"composition": mu_no - mu_oo, "behavioral": mu_nn - mu_no, "behavioral_causal": mu_nn - mu_nc, "total": mu_nn - mu_oo}

    # ---- the model: the pre-event policies, trained on the pre-event history
    pre = logs[:t_event]
    actions = ActionDataset.from_logs(pre)
    ref_obs = np.concatenate([actions.z, actions.x], 1)
    model_borrower = world.borrower
    meta = {"t_event": t_event, "T": T, "mean_hidden_level_event": float(u[t_event: t_event + H].mean()),
            "mean_hidden_level_placebos": float(np.mean([u[t: t + H].mean() for t in starts]))}
    if sc.limited_model:
        with_debt = actions.z[:, 0] < 2.9
        lo = float(actions.z[with_debt, 0].min())
        model_borrower = SupportLimitedBorrower(world.borrower, lo)
        meta["model_min_log_hf"] = lo
    model = WorldModel(world.cfg, model_borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    return EventData(sc, event, placebos, truth, model, ref_obs, actions, logs, X[: t_event + H], t_event, level[: t_event + H],
                     params_old, params_new, meta)


# ---- a long history with several proposals, for the G1 outcome check ------------------------------
def simulate_proposal_history(n: int = 80, days: int = 420, n_proposals: int = 5, seed: int = 0, effect_level: float = 1.0,
                              lt_step: float = 0.0, steps_per_day: int = 24, min_gap_days: int = 65, regime: str = "calm_2021"):
    """An hourly history with `n_proposals` execution dates. At each one the
    borrowers' behavior level moves by +/- `effect_level` and stays there
    (0 = the proposal has no effect on outcomes), and the liquidation
    threshold moves by -`lt_step` when it is nonzero. Returns (y, u, proposal
    days, logs): the aggregate series of the schema and the execution days."""
    from ..baselines.common import aggregate_series
    world = world_in_regime(make_true_world(n, seed)[0], DEFAULT_REGIMES[regime])
    rng = np.random.default_rng(seed + 41_000)
    T = days * steps_per_day
    X = sample_inputs(DEFAULT_REGIMES[regime], T, rng)
    lo, hi = 35, days - 35
    slots = np.linspace(lo, hi, n_proposals + 2)[1:-1]
    pdays = [int(round(s + rng.integers(-5, 6))) for s in slots]
    assert all(b - a >= min_gap_days for a, b in zip(pdays[:-1], pdays[1:])), "proposals too close for clean windows; use fewer or a longer history"
    level = np.zeros(T)
    params_at, p = {}, aave_v2_params()
    sign = 1.0
    for d in pdays:
        level[d * steps_per_day:] += sign * effect_level
        sign = -sign
        if lt_step:
            p = p.copy(); p.lt[0] -= lt_step; p.ltv[0] -= lt_step
            params_at[d * steps_per_day] = p
    state = build_book(n, np.random.default_rng(seed + 42_000))
    logs, _ = _run(world, ShiftedBorrower(world.borrower, default_shift(world.borrower.b.shape[0])), state, X, level,
                   np.random.default_rng(seed + 43_000), params_at)
    y, u = aggregate_series(logs, aave_v2_params())
    return y, u, pdays, logs
