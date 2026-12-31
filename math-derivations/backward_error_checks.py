"""Numerical checks for backward-error.md: each theorem is attacked with random systems, and each sharpness claim is attained.

Run: python math-derivations/backward_error_checks.py      (about 30 seconds, exits nonzero on failure)
The same statements, Theorem G excepted, are proved in lean/.
"""

import sys

import numpy as np

rng = np.random.default_rng(20261231)
results = []


def report(name, bad, n, detail=""):
    results.append(bad == 0)
    print(f"{'PASS' if bad == 0 else 'FAIL'}  {name}: {bad} violations in {n} cases{', ' + detail if detail else ''}")


def cascade(h, m, phi, d, steps=None):
    """End of the cascade from shock d (least fixed point), or its state after `steps` rounds."""
    D, k = d, 0
    while True:
        N = d + phi(m[h <= D + 1e-13].sum())
        k += 1
        if k == steps:
            return max(N, D)
        if N <= D + 1e-13:
            return D
        D = N


def impact():
    L = rng.uniform(0.2, 3)
    return [(lambda v: L * v, L), (lambda v: L * np.log1p(v), L), (lambda v: L * min(v, 0.3), L)][rng.integers(3)]


def book():
    k = rng.integers(1, 25)
    h, m = rng.uniform(0, 1, k), rng.exponential(rng.choice([0.02, 0.08]), k)
    return (np.round(h * 6) / 6 if rng.random() < 0.5 else h), m           # half the books have walls


# A: one radius for every horizon. B: thresholds and amounts both wrong.
badA = badB = nA = nB = 0
for _ in range(1200):
    h, m = book()
    z = rng.uniform(0, 0.05)
    h2, m2 = h + rng.uniform(-z, z, len(h)), np.maximum(m + rng.normal(0, 0.003, len(m)), 0)
    phi, L = impact()
    e = L * abs(m2 - m).sum()
    x = np.concatenate([g + s for g in (h, h2) for s in (0, -1e-9, 1e-9)])
    V = lambda H, M: ((H[None] <= x[:, None] + 1e-13) * M[None]).sum(1)
    c = L * abs(V(h, m) - V(h2, m2)).max()                                 # one-step output error, here the shock radius
    for d in np.linspace(0, 1, 6):
        for K in (1, 2, 3, 7, None):
            lo, t, hi = cascade(h2, m2, phi, d - c, K), cascade(h, m, phi, d, K), cascade(h2, m2, phi, d + c, K)
            badA += not (lo <= t + 1e-9 and t <= hi + 1e-9)
            nA += 1
        t = cascade(h, m, phi, d)
        badB += not (cascade(h2, m2, phi, d - z - e) + z <= t + 1e-9 and t <= cascade(h2, m2, phi, d + z + e) - z + 1e-9)
        nB += 1
report("Theorem A, horizons 1, 2, 3, 7 and infinity", badA, nA)
report("Theorem B, one asset", badB, nB)

bad = 0
for _ in range(600):                                                       # three assets, coupled impact
    A, W, h, m = rng.uniform(0, 0.3, (3, 3)), rng.dirichlet(np.ones(3), 12), rng.uniform(0, 1.2, 12), rng.exponential(0.12, 12)

    def run(H, d):
        x = d.copy()
        while True:
            N = d + A @ (W * m[:, None])[W @ x >= H - 1e-12].sum(0)
            if (N <= x + 1e-13).all():
                return x
            x = N

    z = rng.uniform(0, 0.05)
    H2, d = h + rng.uniform(-z, z, 12), rng.uniform(0, 0.6, 3)
    t = run(h, d)
    bad += not ((run(H2, d - z) + z <= t + 1e-9).all() and (t <= run(H2, d + z) - z + 1e-9).all())
report("Theorem B, three coupled assets", bad, 600)

# C: integrated error with threshold error only. The responses are step functions, so the integral is exact.
bad, tight = 0, []
for _ in range(400):
    h, m = book()
    L, z = rng.uniform(0.2, 3), rng.uniform(0.001, 0.05)
    h2 = h + (rng.uniform(-z, z, len(h)) if rng.random() < 0.7 else z)

    def steps(H):                                                          # closed form: position k falls once the shock passes A_k
        o = np.argsort(H, kind="stable")
        C = np.concatenate([[0], np.cumsum(m[o])]) * L
        return np.maximum.accumulate(H[o] - C[:-1]), C

    (A1, C1), (A2, C2) = steps(h), steps(h2)
    cut = np.unique(np.clip(np.concatenate([A1, A2, [0, 1.2]]), 0, 1.2))   # both responses are constant between cuts
    mid = (cut[1:] + cut[:-1]) / 2
    I = (np.diff(cut) * abs(C1[np.searchsorted(A1, mid, side="right")] - C2[np.searchsorted(A2, mid, side="right")])).sum()
    B = L * m.sum()
    bad += I > z * B * (1 + 1e-12)
    tight.append(I / (z * B))
report("Theorem C, threshold error, any criticality", bad, 400, f"largest ratio to the bound {max(tight):.3f}")

J, w, z = 0.4, 0.3, 0.02
g = (np.arange(200000) + 0.5) / 200000
I = (J * (g >= w) != J * (g >= w + z)).mean() * J
report("Theorem C is attained by one misplaced wall", int(abs(I / (z * J) - 1) > 1e-3), 1, f"ratio {I / (z * J):.4f}")

# D: the certificate's ends are possible truths; floors for continuous and for s-Lipschitz responses.
bad = 0
for _ in range(500):
    h, m = book()
    phi, L = impact()
    c, d = rng.uniform(0, 0.1), rng.uniform(0, 1)
    bad += abs(cascade(h, m, lambda v: phi(v) + c, d) - cascade(h, m, phi, d + c)) > 1e-9
report("Theorem D1, the upper end is attained", bad, 500)

bad, best = 0, 9.0
for _ in range(400):
    J, s, w = rng.uniform(0.1, 1), rng.uniform(1, 40), 0.5
    tau = J / (2 * s)
    x = np.linspace(w - tau, w + tau, 4001)
    truth = J * (x >= w) + rng.uniform(0, 0.5) * (x - x[0])
    if rng.random() < 0.3:
        f = np.clip(s * (x - w) + J / 2, 0, J)                             # the best possible ramp
        truth = J * (x >= w)
    else:                                                                  # random s-Lipschitz response
        f = np.cumsum(rng.uniform(-s, s, 4001) * 0.3 + 0.7 * s * rng.random()) * (x[1] - x[0])
        f += np.median(truth - f)
    I = abs(f - truth).mean() * 2 * tau
    bad += I < J**2 / (4 * s) * (1 - 2e-3)
    bad += abs(f - truth).max() < J / 2 - s * (x[1] - x[0])
    best = min(best, I / (J**2 / (4 * s)))
report("Theorem D2 and D3, floors for smooth responses", bad, 800, f"smallest ratio to the floor {best:.3f}")

# E: equality for linear systems, and the bound for random nonlinear ones.
bad = 0
for _ in range(1000):
    lam, b = rng.uniform(0, 0.6), rng.uniform(0, 0.3)
    a, u = rng.uniform(0, 0.2, 2)
    lh = lam + b
    bad += abs((u + a) / (1 - lh) - u / (1 - lam) - (a / (1 - lh) + b * u / ((1 - lam) * (1 - lh)))) > 1e-12
    p, q = rng.uniform(0, 1, 2)
    T = lambda x: 0.1 + u + lam * (p * x + (1 - p) * np.sin(x))            # slope at most lam
    M = lambda x: T(x) + a * np.cos(5 * x) * q + b * (x - 0.1) * np.sin(3 * x) / 4        # model error at most a + b * (x - d)
    D = Dh = 0.1
    for _k in range(400):
        D, Dh = T(D), M(Dh)
    slope = np.abs(np.diff(M(np.linspace(-1, 3, 4001)))).max() / 1e-3
    if slope < 1:
        bad += abs(Dh - D) > (abs(M(D) - T(D))) / (1 - slope) + 1e-9
report("Theorem E, linear equality and nonlinear bound", bad, 1000)

# F: borrowers who top up as prices fall. The step is increasing in the price drop through sales, decreasing through defence.
bad = 0
for _ in range(800):
    n = rng.integers(5, 40)
    h, m = rng.uniform(0.02, 1, n), rng.exponential(0.5 / n, n)
    L, r, c = rng.uniform(0.3, 1.5), rng.uniform(0, 0.8), rng.uniform(0, 0.05)
    defend = lambda y: r * np.maximum(y, 0)                                # extra distance bought when the price has fallen by y
    step = lambda x, y, u: u + L * m[h + defend(y) <= x].sum()
    u, err = rng.uniform(0, 0.8), rng.uniform(-c, c)
    lo = hi = x = 0.0
    for _t in range(12):
        x = step(x, x, u + err)                                            # the truth is the model with an absorbed error
        lo, hi = step(lo, hi, u - c), step(hi, lo, u + c)
        bad += not (lo <= x + 1e-12 and x <= hi + 1e-12)
report("Theorem F, defensive agents, 12 steps", bad, 800 * 12)

# G: coverage of the calibrated radius on exchangeable systems.
cover = []
for _ in range(150):
    S = []
    for _i in range(40):
        h, m = book()
        L, d = rng.uniform(0.2, 2), rng.uniform(0, 0.8)
        h2, phi = h + rng.normal(0, 0.03, len(h)), (lambda v, L=L: L * v)
        f, t = (lambda s, h2=h2, m=m, phi=phi, d=d: cascade(h2, m, phi, d + s)), cascade(h, m, phi, d)
        lo, hi = 0.0, 4.0
        for _b in range(24):
            c = (lo + hi) / 2
            lo, hi = (lo, c) if f(-c) <= t + 1e-9 and t <= f(c) + 1e-9 else (c, hi)
        S.append(hi)
    q = np.sort(S[:39])[int(np.ceil(40 * 0.9)) - 1]
    cover.append(S[39] <= q + 1e-9)
rate = np.mean(cover)
report("Theorem G, coverage at least 90% within sampling error", int(rate < 0.9 - 3 * np.sqrt(0.09 / 150)), 150, f"coverage {rate:.3f}")

print(f"{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
