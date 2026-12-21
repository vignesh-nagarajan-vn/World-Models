"""Across-seed statistics for every reported metric.

  t_interval(values, level)        mean and Student-t interval over seeds
  summarize(values, level)         n, mean, sd, interval, as a dict
  paired_summary(a, b, level)      the same for the per-seed difference a - b
  flatten(tree)                    nested results dict -> {path: scalar}
  aggregate(runs, level)           per-path summaries across per-seed dicts
  benjamini_hochberg(p, q)         BH step-up rejections

Seeds are the unit of replication: one seed gives one world draw, one set of
books and exogenous paths, and one training run. Intervals are Student-t on
the per-seed values, so with five seeds the multiplier is 2.776, not 1.96.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import stats as _st


def t_interval(values: Sequence[float], level: float = 0.95):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    half = float(_st.t.ppf(0.5 + level / 2.0, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return m, m - half, m + half


def summarize(values: Sequence[float], level: float = 0.95) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    m, lo, hi = t_interval(v, level)
    return {"n": int(len(v)), "n_missing": int(len(list(values)) - len(v)), "mean": m,
            "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "lo": lo, "hi": hi, "level": level,
            "values": [float(x) for x in v]}


def paired_summary(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> dict:
    """Summary of a_i - b_i over seeds where both are finite. The interval
    excluding zero is the paired t-test at 1 - level."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    out = summarize(a[ok] - b[ok], level)
    out["n_missing"] = int((~ok).sum())
    out["excludes_zero"] = bool(out["n"] > 1 and (out["lo"] > 0 or out["hi"] < 0))
    return out


def flatten(tree, prefix: str = "", names: Dict[int, List[str]] | None = None) -> Dict[str, float]:
    """Scalar leaves of a nested dict / list, keyed by a slash path. Lists of
    numbers are indexed by position, or by name when `names` maps the list
    length to labels (the six window outcomes, for example)."""
    out: Dict[str, float] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k), names))
    elif isinstance(tree, (list, tuple)):
        if all(isinstance(x, (int, float)) or x is None for x in tree):
            labels = (names or {}).get(len(tree))
            for i, x in enumerate(tree):
                if x is not None and not isinstance(x, bool):
                    out[f"{prefix}/{labels[i] if labels else i}"] = float(x)
    elif isinstance(tree, bool):
        out[prefix] = float(tree)
    elif isinstance(tree, (int, float)):
        out[prefix] = float(tree)
    return out


def aggregate(runs: Iterable[Dict[str, float]], level: float = 0.95) -> Dict[str, dict]:
    runs = list(runs)
    keys = sorted(set().union(*[r.keys() for r in runs])) if runs else []
    return {k: summarize([r.get(k, float("nan")) for r in runs], level) for k in keys}


def benjamini_hochberg(p: Sequence[float], q: float = 0.10) -> np.ndarray:
    """Boolean rejections of the BH step-up procedure at false discovery rate q."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    rej = np.zeros(len(p), bool)
    if not ok.any():
        return rej
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    passed = p[order] <= q * (np.arange(1, m + 1) / m)
    if passed.any():
        rej[order[: np.flatnonzero(passed).max() + 1]] = True
    return rej


def fmt(s: dict, digits: int = 3) -> str:
    """'mean [lo, hi]' for a summary dict."""
    if s is None or s.get("n", 0) == 0:
        return "n/a"
    if s["n"] < 2 or not np.isfinite(s["lo"]):
        return f"{s['mean']:.{digits}g} (n={s['n']})"
    return f"{s['mean']:.{digits}g} [{s['lo']:.{digits}g}, {s['hi']:.{digits}g}]"
