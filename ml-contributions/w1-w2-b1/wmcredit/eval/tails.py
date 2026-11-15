"""Tail statistics for cascade sizes, with intervals and a test (RQ3 methods).

These are experiment methods, not derivations (math-derivations/README.md,
"Not derivations"). Each is a textbook estimator; nothing here is claimed.

  CascadeDefinition        what counts as one cascade, fixed before results
  cascade_table(events)    start, end, number of events and size per cascade
  hill_ci(x)               Hill tail index with asymptotic and bootstrap intervals
  hill_curve(x)            the index as a function of k, for a stability check
  cvar_ci(x, beta)         CVaR with a bootstrap interval
  cvar_level(n)            the highest CVaR level a sample of n supports
  ks_upper_test(a, b)      upper-tail KS distance with a permutation p-value
  tail_report(model, real) all of the above for one model against the realised sample

Point estimates come from eval/metrics.py so the single-seed tables and these
agree to the digit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .metrics import boot_ci, cvar, hill, jump_frequency, ks_upper

_Z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}


def _z(level: float) -> float:
    if level in _Z:
        return _Z[level]
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))


@dataclass(frozen=True)
class CascadeDefinition:
    """A cascade is a maximal run of liquidation events in which consecutive
    events are at most `quiet_gap` steps apart. Its size is the summed
    liquidated volume. Runs with fewer than `min_events` events or less than
    `min_volume` are dropped. The values are part of the frozen protocol."""
    quiet_gap: int = 6
    min_events: int = 1
    min_volume: float = 0.0

    def table(self, events: np.ndarray) -> np.ndarray:
        """events [m, 2] of (step, volume) -> [c, 4] of (start, end, n_events, size)."""
        ev = np.asarray(events, float).reshape(-1, 2)
        if len(ev) == 0:
            return np.zeros((0, 4))
        ev = ev[np.argsort(ev[:, 0], kind="stable")]
        rows, start, last, cnt, size = [], ev[0, 0], ev[0, 0], 0, 0.0
        for t, v in ev:
            if t - last > self.quiet_gap:
                rows.append((start, last, cnt, size))
                start, cnt, size = t, 0, 0.0
            cnt += 1; size += v; last = t
        rows.append((start, last, cnt, size))
        out = np.array(rows)
        return out[(out[:, 2] >= self.min_events) & (out[:, 3] >= self.min_volume)]

    def sizes(self, events: np.ndarray) -> np.ndarray:
        return self.table(events)[:, 3]

    def durations(self, events: np.ndarray) -> np.ndarray:
        t = self.table(events)
        return t[:, 1] - t[:, 0] + 1


def cascade_table(events: np.ndarray, quiet_gap: int = 6) -> np.ndarray:
    return CascadeDefinition(quiet_gap).table(events)


# ---- Hill ---------------------------------------------------------------------
def hill_k(n: int, fraction: float = 0.10, k_min: int = 5) -> int:
    return int(min(max(k_min, int(fraction * n)), max(n - 1, 1)))


def hill_ci(x: np.ndarray, k: Optional[int] = None, level: float = 0.95, B: int = 400, seed: int = 0,
            fraction: float = 0.10, k_min: int = 5) -> dict:
    """Hill index on the k largest values. The asymptotic interval uses
    sqrt(k) (alpha_hat - alpha) -> N(0, alpha^2), which needs k large and the
    tail close to Pareto; the bootstrap interval is the percentile interval
    of metrics.boot_ci. Both are reported because neither is reliable alone
    at the sample sizes a single crisis gives."""
    x = np.asarray(x, float)
    pos = x[x > 0]
    n = len(pos)
    if n < 5:
        return {"alpha": float("nan"), "k": 0, "n": int(n), "asymptotic": (float("nan"), float("nan")),
                "bootstrap": (float("nan"), float("nan")), "level": level}
    k = int(min(k if k else hill_k(n, fraction, k_min), n - 1))
    a = hill(pos, k)
    half = _z(level) * a / math.sqrt(k)
    return {"alpha": a, "k": k, "n": int(n), "asymptotic": (a - half, a + half),
            "bootstrap": boot_ci(lambda s: hill(s, min(k, max(len(s[s > 0]) - 1, 1))), pos, B, seed), "level": level}


def hill_curve(x: np.ndarray, ks: Optional[np.ndarray] = None) -> np.ndarray:
    """[len(ks), 2] of (k, alpha_hat(k)). A flat stretch is where the estimate
    can be trusted; a steady drift means the sample has no clear Pareto tail."""
    pos = np.asarray(x, float); pos = pos[pos > 0]
    n = len(pos)
    if n < 6:
        return np.zeros((0, 2))
    ks = np.arange(5, max(6, n // 2)) if ks is None else np.asarray(ks, int)
    return np.array([[k, hill(pos, int(k))] for k in ks if 1 <= k < n])


def hill_stability(x: np.ndarray, lo: float = 0.05, hi: float = 0.20) -> float:
    """Relative spread (max - min) / median of the Hill estimate for k between
    lo and hi of the sample. Above about 0.5 the index should not be quoted."""
    pos = np.asarray(x, float); pos = pos[pos > 0]
    n = len(pos)
    ks = np.unique(np.clip(np.arange(int(lo * n), int(hi * n) + 1), 5, max(n - 1, 5)))
    c = hill_curve(pos, ks)
    if len(c) < 2:
        return float("nan")
    return float((c[:, 1].max() - c[:, 1].min()) / np.median(c[:, 1]))


# ---- CVaR ---------------------------------------------------------------------
def cvar_level(n: int, min_tail_points: int = 10, max_level: float = 0.99) -> float:
    """Highest level with at least `min_tail_points` observations in the tail."""
    return float(min(max_level, 1.0 - min_tail_points / max(n, 1))) if n > min_tail_points else 0.0


def cvar_ci(x: np.ndarray, beta: float = 0.99, level: float = 0.95, B: int = 400, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    n_tail = int((x >= np.quantile(x, beta)).sum()) if len(x) else 0
    return {"cvar": cvar(x, beta), "beta": beta, "n": int(len(x)), "n_tail": n_tail,
            "bootstrap": boot_ci(lambda s: cvar(s, beta), x, B, seed), "level": level}


# ---- upper-tail KS test ---------------------------------------------------------
def ks_upper_test(a: np.ndarray, b: np.ndarray, q: float = 0.90, n_perm: int = 999, seed: int = 0) -> dict:
    """KS distance between the two samples above the pooled q-quantile, with a
    permutation p-value. Labels are permuted among the tail points only, so
    the test is about the shape of the tail given an exceedance. Whether the
    two samples exceed the threshold equally often is a separate question,
    answered by `exceed_p` (two-sided Fisher exact test on the counts). The
    shape test has little power against a model whose tail is too light,
    because such a model contributes few tail points; `exceed_p` catches that
    case, and tail_report combines the two."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = {"ks": float("nan"), "p": float("nan"), "q": q, "n_tail_a": 0, "n_tail_b": 0, "threshold": float("nan"),
           "exceed_p": float("nan"), "n_perm": n_perm}
    if len(a) == 0 or len(b) == 0:
        return out
    thr = float(np.quantile(np.concatenate([a, b]), q))
    ta, tb = a[a >= thr], b[b >= thr]
    out.update({"n_tail_a": int(len(ta)), "n_tail_b": int(len(tb)), "threshold": thr})
    from scipy.stats import fisher_exact
    out["exceed_p"] = float(fisher_exact([[len(ta), len(a) - len(ta)], [len(tb), len(b) - len(tb)]])[1])
    if len(ta) < 2 or len(tb) < 2:
        return out

    def dist(u, v):
        grid = np.sort(np.concatenate([u, v]))
        Fu = np.searchsorted(np.sort(u), grid, side="right") / len(u)
        Fv = np.searchsorted(np.sort(v), grid, side="right") / len(v)
        return float(np.max(np.abs(Fu - Fv)))

    d0 = dist(ta, tb)
    pooled = np.concatenate([ta, tb])
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(pooled))
        if dist(pooled[perm[: len(ta)]], pooled[perm[len(ta):]]) >= d0 - 1e-12:
            ge += 1
    out.update({"ks": d0, "p": (1 + ge) / (n_perm + 1)})
    return out


# ---- one model against the realised sample ---------------------------------------
def tail_report(model: np.ndarray, real: np.ndarray, thresholds: Optional[dict] = None, level: float = 0.95,
                B: int = 400, seed: int = 0) -> dict:
    """Hill, CVaR, upper-tail KS with p-value and jump frequency for a model's
    cascade sizes against the realised ones. `thresholds` is the block of the
    frozen protocol (experiments/protocol_config.py); the defaults equal it."""
    th = {"hill_k_fraction": 0.10, "hill_k_min": 5, "ks_upper_quantile": 0.90, "ks_permutations": 999, "ks_alpha": 0.05,
          "jump_quantile_of_realised": 0.95, "cvar_min_tail_points": 10, "cvar_max_level": 0.99}
    th.update(thresholds or {})
    model, real = np.asarray(model, float), np.asarray(real, float)
    beta = cvar_level(len(real), th["cvar_min_tail_points"], th["cvar_max_level"])
    jump_thr = float(np.quantile(real, th["jump_quantile_of_realised"])) if len(real) else 0.0
    rep = {"n_model": int(len(model)), "n_real": int(len(real)), "cvar_level": beta, "jump_threshold": jump_thr,
           "hill_real": hill_ci(real, None, level, B, seed, th["hill_k_fraction"], th["hill_k_min"]),
           "hill_model": hill_ci(model, None, level, B, seed, th["hill_k_fraction"], th["hill_k_min"]),
           "hill_stability_real": hill_stability(real) if len(real) > 25 else float("nan"),
           "cvar_real": cvar_ci(real, beta, level, B, seed), "cvar_model": cvar_ci(model, beta, level, B, seed),
           "jump_freq_real": jump_frequency(real, jump_thr), "jump_freq_model": jump_frequency(model, jump_thr) if len(model) else 0.0}
    rep["ks"] = ks_upper_test(model, real, th["ks_upper_quantile"], th["ks_permutations"], seed)
    rep["ks_rejects"] = bool(np.isfinite(rep["ks"]["p"]) and rep["ks"]["p"] <= th["ks_alpha"])
    # A model that rarely reaches the tail leaves the shape test with few
    # points and little power, so the tail is called different when either the
    # shape test or the exceedance test rejects, each at half the level.
    half = th["ks_alpha"] / 2.0
    rep["tail_rejects"] = bool((np.isfinite(rep["ks"]["p"]) and rep["ks"]["p"] <= half)
                               or (np.isfinite(rep["ks"]["exceed_p"]) and rep["ks"]["exceed_p"] <= half))
    # agreement with the single-seed table, by construction
    assert not (len(model) > 4 and len(real) > 4) or abs(rep["ks"]["ks"] - ks_upper(model, real, th["ks_upper_quantile"])) < 1e-12 or not np.isfinite(rep["ks"]["ks"])
    return rep
