"""Baseline fairness harness (B1): one tuning budget, one split and one set
of metrics for every model, with the budget written down before anything is
fitted and a ledger showing it was kept.

A model enters as a `ModelSpec`: a name, a list of candidate configurations,
a `fit(config, train)` function and a `sample(model, window, n, seed)`
function returning outcome samples. The harness

  1. refuses a model whose number of candidates differs from the budget,
  2. fits every candidate on the same training split,
  3. scores every candidate on the same validation windows with the same
     selection metric, and picks the best,
  4. scores the selected candidate of every model on the same test windows
     with the same metrics, and
  5. returns a ledger (candidates tried, validation scores, wall-clock time,
     the windows and seeds used) and `check()` verifies that every model got
     exactly the budget.

Test windows are never used for selection: the harness scores them only for
the candidate chosen on validation.

Outcomes are the ones every model in B1 can produce: liquidated volume and
the number of liquidations over a window (the Hawkes and GARCH models have no
positions, so they cannot produce the rest). The selection metric is the mean
over those outcomes of CRPS divided by a fixed scale (the training mean of
the outcome over windows of the same length), so no outcome dominates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..eval.metrics import crps

COMMON_OUTCOMES = ["liq_volume", "n_liq"]


@dataclass
class EvalWindow:
    """What any model may condition on for one evaluation window."""
    state: Any                    # WorldState at the window start (simulators)
    X: np.ndarray                 # exogenous path over the window [H, 6]
    y_ctx: np.ndarray             # aggregate series before the window (sequence models)
    u_ctx: np.ndarray
    u_future: np.ndarray          # conditioning inputs over the window
    debt0: float
    observed: np.ndarray          # realised [liq_volume, n_liq]
    label: str = ""

    @property
    def H(self) -> int:
        return int(self.X.shape[0])


@dataclass
class ModelSpec:
    name: str
    candidates: List[dict]
    fit: Callable[[dict, Any], Any]
    sample: Callable[[Any, EvalWindow, int, int], np.ndarray]     # -> [n_samples, 2] in COMMON_OUTCOMES order
    note: str = ""


def scaled_crps(samples: np.ndarray, observed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.array([crps(samples[:, j], observed[j]) / scale[j] for j in range(len(observed))])


class BudgetError(ValueError):
    pass


@dataclass
class FairnessHarness:
    budget: dict                              # the tuning_budget block of the frozen protocol
    scale: np.ndarray                         # per-outcome scale of the selection metric
    seed: int = 0
    specs: List[ModelSpec] = field(default_factory=list)
    ledger: Dict[str, dict] = field(default_factory=dict)

    def register(self, spec: ModelSpec) -> None:
        n = int(self.budget["n_configs"])
        if len(spec.candidates) != n:
            raise BudgetError(f"{spec.name} has {len(spec.candidates)} candidate configurations; the budget is {n} for every model")
        if any(s.name == spec.name for s in self.specs):
            raise BudgetError(f"{spec.name} is already registered")
        self.specs.append(spec)

    def _score(self, spec: ModelSpec, model, windows: Sequence[EvalWindow]) -> dict:
        ns = int(self.budget["n_samples"])
        raw, scaled = [], []
        for w in windows:
            s = np.asarray(spec.sample(model, w, ns, self.seed), float)
            if s.shape != (ns, len(COMMON_OUTCOMES)):
                raise ValueError(f"{spec.name} returned samples of shape {s.shape}, expected {(ns, len(COMMON_OUTCOMES))}")
            raw.append([crps(s[:, j], w.observed[j]) for j in range(len(COMMON_OUTCOMES))])
            scaled.append(scaled_crps(s, w.observed, self.scale))
        raw, scaled = np.array(raw), np.array(scaled)
        return {"selection_metric": float(scaled.mean()), "crps": {o: float(raw[:, j].mean()) for j, o in enumerate(COMMON_OUTCOMES)},
                "scaled_crps": {o: float(scaled[:, j].mean()) for j, o in enumerate(COMMON_OUTCOMES)}, "n_windows": len(windows)}

    def run(self, train, val_windows: Sequence[EvalWindow], test_windows: Sequence[EvalWindow]) -> dict:
        if len(val_windows) != int(self.budget["n_val_windows"]):
            raise BudgetError(f"{len(val_windows)} validation windows given; the budget fixes {self.budget['n_val_windows']}")
        report = {}
        for spec in self.specs:
            tried, models = [], []
            for cfg in spec.candidates:
                t0 = time.time()
                model = spec.fit(cfg, train)
                t_fit = time.time() - t0
                sc = self._score(spec, model, val_windows)
                tried.append({"config": cfg, "validation": sc, "fit_seconds": t_fit})
                models.append(model)
            best = int(np.argmin([t["validation"]["selection_metric"] for t in tried]))
            test = self._score(spec, models[best], test_windows)
            self.ledger[spec.name] = {"n_candidates": len(tried), "candidates": tried, "selected": best, "note": spec.note,
                                      "val_windows": [w.label for w in val_windows], "test_windows": [w.label for w in test_windows],
                                      "n_samples": int(self.budget["n_samples"]), "seed": self.seed,
                                      "fit_seconds_total": float(sum(t["fit_seconds"] for t in tried))}
            report[spec.name] = {"selected_config": spec.candidates[best], "validation": tried[best]["validation"], "test": test,
                                 "validation_spread": float(np.ptp([t["validation"]["selection_metric"] for t in tried]))}
        self.check()
        return report

    def check(self) -> None:
        """Raise unless every registered model was given exactly the budget:
        the same number of candidates, the same validation and test windows,
        the same number of samples and the same seed."""
        n = int(self.budget["n_configs"])
        ref = None
        for spec in self.specs:
            led = self.ledger.get(spec.name)
            if led is None:
                raise BudgetError(f"{spec.name} was registered but not run")
            if led["n_candidates"] != n:
                raise BudgetError(f"{spec.name} tried {led['n_candidates']} candidates, budget {n}")
            sig = (tuple(led["val_windows"]), tuple(led["test_windows"]), led["n_samples"], led["seed"])
            if ref is None:
                ref = sig
            elif sig != ref:
                raise BudgetError(f"{spec.name} was scored on different windows, samples or seed than the other models")
