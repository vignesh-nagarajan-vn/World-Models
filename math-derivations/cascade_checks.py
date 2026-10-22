"""Numerical checks for cascade-amplification.md.

Each check builds random liquidation books, computes cascades exactly, and
tests one stated result. Price impact is linear, phi(v) = L v, which makes the
least fixed point exactly computable. The results themselves hold for any
nondecreasing Lipschitz phi.

Run: python math-derivations/cascade_checks.py
"""

import sys

import numpy as np

TOL = 1e-9
rng = np.random.default_rng(20261022)


class Book:
    """Liquidation map: point masses plus piecewise-constant densities.

    atoms: liquidation drops x_i with masses m_i.
    bins: edges e_0 < ... < e_K with density f_k on [e_k, e_{k+1}).
    """

    def __init__(self, ax=(), am=(), edges=(), dens=()):
        self.ax = np.asarray(ax, float)
        self.am = np.asarray(am, float)
        self.edges = np.asarray(edges, float)
        self.dens = np.asarray(dens, float)

    def V(self, D, left=False):
        """Forced sales mu([.., D]); left=True gives the left limit."""
        D = np.atleast_1d(np.asarray(D, float))
        hit = self.ax[None, :] < D[:, None] if left else self.ax[None, :] <= D[:, None]
        out = (hit * self.am[None, :]).sum(1)
        if len(self.dens):
            lo, hi = self.edges[:-1], self.edges[1:]
            cover = np.clip(D[:, None] - lo[None, :], 0, (hi - lo)[None, :])
            out = out + (cover * self.dens[None, :]).sum(1)
        return out

    def breakpoints(self):
        return np.unique(np.concatenate([self.ax, self.edges]))

    def density_at(self, a, b):
        """Max density on [a, b], or inf if an atom lies in [a, b]."""
        if np.any((self.ax >= a) & (self.ax <= b) & (self.am > 0)):
            return np.inf
        if not len(self.dens):
            return 0.0
        lo, hi = self.edges[:-1], self.edges[1:]
        mask = (hi > a) & (lo <= b)
        return float(self.dens[mask].max()) if mask.any() else 0.0

    def shifted(self, s):
        return Book(self.ax + s, self.am, self.edges + s if len(self.edges) else (), self.dens)

    def scaled(self, k):
        return Book(self.ax, k * self.am, self.edges, k * self.dens)

    def plus(self, other):
        """Sum of two books (densities must share edges or one must be empty)."""
        if len(self.dens) and len(other.dens):
            assert np.array_equal(self.edges, other.edges)
            edges, dens = self.edges, self.dens + other.dens
        elif len(self.dens):
            edges, dens = self.edges, self.dens
        else:
            edges, dens = other.edges, other.dens
        return Book(np.concatenate([self.ax, other.ax]), np.concatenate([self.am, other.am]), edges, dens)


def lfp(book, delta, L):
    """Exact least fixed point of D -> delta + L V(D), by definition (1).

    D* = inf{D >= delta : G(D) >= delta} with G(D) = D - L V(D). G is
    piecewise linear with downward jumps at atoms, so walk the segments.
    """
    bps = book.breakpoints()
    pts = np.concatenate([[delta], bps[bps > delta], [np.inf]])
    for a, b in zip(pts[:-1], pts[1:]):
        Ga = a - L * book.V(a)[0]
        if Ga >= delta - 1e-15:
            return a
        mid = a + 1.0 if np.isinf(b) else 0.5 * (a + b)
        slope = 1 - L * book.density_at(mid, mid)
        if slope > 0:
            D = a + (delta - Ga) / slope
            if D < b:
                return D
    raise RuntimeError("no fixed point found")


def sup_gap(b1, b2, lo=-np.inf):
    """sup over D >= lo of |V_1(D) - V_2(D)|, using breakpoints and left limits."""
    pts = np.unique(np.concatenate([b1.breakpoints(), b2.breakpoints()]))
    pts = pts[pts >= lo] if np.isfinite(lo) else pts
    if np.isfinite(lo):
        pts = np.concatenate([[lo], pts])
    if not len(pts):
        return 0.0
    right = np.abs(b1.V(pts) - b2.V(pts))
    left = np.abs(b1.V(pts, left=True) - b2.V(pts, left=True))
    left[0] = right[0] if np.isfinite(lo) else left[0]
    tail = abs(b1.V(pts[-1] + 1e6)[0] - b2.V(pts[-1] + 1e6)[0])
    return float(max(right.max(), left.max(), tail))


def random_smooth_book(L, K=12, hi=4.0, lam_max=0.95):
    edges = np.sort(np.concatenate([[0.0, hi], rng.uniform(0, hi, K - 1)]))
    dens = rng.uniform(0.05, lam_max, K) / L
    return Book(edges=edges, dens=dens)


def random_perturbation(base, n_atoms=8, scale=0.05):
    """A nearby book: the base with mass moved around and atoms added."""
    k = 1 + rng.uniform(-scale, scale, len(base.dens))
    ax = rng.uniform(0, base.edges[-1] * 1.2, n_atoms)
    am = rng.exponential(scale, n_atoms)
    return Book(ax, am, base.edges, base.dens * k)


def theorem1_lambda(mu, delta, L, eta):
    """Smallest consistent lambda-bar on I = [delta, D* + r], or None if >= 1."""
    D = lfp(mu, delta, L)
    lam = L * mu.density_at(delta, D)
    for _ in range(100):
        if lam >= 1:
            return None, None
        r = L * eta / (1 - lam)
        new = L * mu.density_at(delta, D + r)
        if new <= lam:
            return lam, r
        lam = new
    return None, None


results = []


def report(name, ok, n, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {n} cases{', ' + detail if detail else ''}")


# Theorem 1 and Corollary 2 (liquidated volume). The negative control checks
# that the bound without the 1/(1 - lambda) factor is violated, so the test
# can fail.
used = 0
worst = worst_vol = worst_noamp = 0.0
for _ in range(3000):
    L = rng.uniform(0.5, 3)
    mu = random_smooth_book(L)
    nu = random_perturbation(mu)
    delta = rng.uniform(0.05, 1.0)
    eta = sup_gap(mu, nu, lo=delta)
    lam, r = theorem1_lambda(mu, delta, L, eta)
    if lam is None:
        continue
    used += 1
    d_mu, d_nu = lfp(mu, delta, L), lfp(nu, delta, L)
    worst = max(worst, abs(d_mu - d_nu) / r if r > 0 else 0)
    worst_noamp = max(worst_noamp, abs(d_mu - d_nu) / (L * eta) if eta > 0 else 0)
    vol_err = abs(mu.V(d_mu)[0] - nu.V(d_nu)[0])
    worst_vol = max(worst_vol, vol_err * (1 - lam) / eta if eta > 0 else 0)
report("Theorem 1 bound", worst <= 1 + TOL, used, f"max error/r = {worst:.4f}")
report("Corollary 2 volume bound", worst_vol <= 1 + TOL, used, f"max error/(eta/(1-lam)) = {worst_vol:.4f}")
report("Negative control: no amplification factor", worst_noamp > 1, used, f"max error/(L eta) = {worst_noamp:.2f}, must exceed 1")

# Proposition 2: the bound is attained.
ok = True
for _ in range(200):
    L, lam, d0, eps = rng.uniform(0.5, 3), rng.uniform(0.05, 0.98), rng.uniform(0.05, 1), rng.uniform(1e-4, 0.1)
    K = 2 * (d0 + L * eps) / (1 - lam)
    mu = Book(edges=[0, K], dens=[lam / L])
    nu = mu.plus(Book([rng.uniform(0, d0)], [eps]))
    gap = lfp(nu, d0, L) - lfp(mu, d0, L)
    ok &= abs(gap - L * eps / (1 - lam)) <= 1e-9 * max(1, gap)
report("Proposition 2 tightness", ok, 200)

# Proposition 3: order-one jumps as epsilon -> 0.
ok = True
for eps in [1e-1, 1e-3, 1e-6, 1e-9]:
    L, lam, d0, m = 1.5, 0.8, 0.3, 0.4
    s = d0 / (1 - lam)
    g = L * eps / (2 * (1 - lam))
    mu = Book([s + g], [m], [0, s + g], [lam / L])
    nu = mu.plus(Book([0.0], [eps]))
    ok &= lfp(nu, d0, L) - lfp(mu, d0, L) >= L * m - TOL
report("Proposition 3 jump", ok, 4, "eps from 1e-1 to 1e-9")

# Lemma 1 (sandwich) and Proposition 5 (critical shock), any two books.
ok_s = ok_c = True
n = 0
for _ in range(1500):
    L = rng.uniform(0.5, 3)
    mu = random_smooth_book(L, lam_max=1.6)
    mu = mu.plus(Book(rng.uniform(0, 4, 3), rng.exponential(0.2, 3)))
    nu = random_perturbation(mu)
    eta = sup_gap(mu, nu)
    c = L * eta
    delta = rng.uniform(0.0, 1.5)
    lo, mid, hi = lfp(mu, delta - c, L), lfp(nu, delta, L), lfp(mu, delta + c, L)
    ok_s &= lo - TOL <= mid <= hi + TOL
    w = rng.uniform(0.5, 4)

    def crit(b):
        a, z = 0.0, w
        for _ in range(80):
            x = 0.5 * (a + z)
            a, z = (a, x) if lfp(b, x, L) >= w else (x, z)
        return z

    ok_c &= abs(crit(mu) - crit(nu)) <= c + 1e-8
    n += 1
report("Lemma 1 sandwich", ok_s, n, "books include supercritical stretches and walls")
report("Proposition 5 critical shock", ok_c, n)

# Proposition 6: tail quantiles and CVaR are bracketed by shifted shocks.
ok = True
L = 1.2
mu = random_smooth_book(L, lam_max=1.3).plus(Book([2.0, 3.1], [0.3, 0.5]))
nu = random_perturbation(mu)
c = L * sup_gap(mu, nu)
shocks = rng.exponential(0.5, 4000)
X_lo = np.array([lfp(mu, d - c, L) for d in shocks])
Y = np.array([lfp(nu, d, L) for d in shocks])
X_hi = np.array([lfp(mu, d + c, L) for d in shocks])
for beta in [0.9, 0.95, 0.99]:
    q = lambda x: np.quantile(x, beta, method="inverted_cdf")
    cvar = lambda x: np.sort(x)[int(np.ceil(beta * len(x))):].mean()
    ok &= q(X_lo) - TOL <= q(Y) <= q(X_hi) + TOL
    ok &= cvar(X_lo) - TOL <= cvar(Y) <= cvar(X_hi) + TOL
report("Proposition 6 part 1 tail bracket", ok, 3, "VaR and CVaR at 90, 95, 99%")

# Proposition 6 part 2: a subcritical book everywhere, so r-bar covers all shocks.
ok = True
L = 1.2
mu = random_smooth_book(L, lam_max=0.9)
nu = random_perturbation(mu)
eta = sup_gap(mu, nu)
shocks = rng.exponential(0.5, 2000)
r_bar = max(theorem1_lambda(mu, d, L, sup_gap(mu, nu, lo=d))[1] for d in shocks)
X = np.array([lfp(mu, d, L) for d in shocks])
Y = np.array([lfp(nu, d, L) for d in shocks])
for beta in [0.9, 0.95, 0.99]:
    q = lambda x: np.quantile(x, beta, method="inverted_cdf")
    cvar = lambda x: np.sort(x)[int(np.ceil(beta * len(x))):].mean()
    ok &= abs(q(X) - q(Y)) <= r_bar + TOL and abs(cvar(X) - cvar(Y)) <= r_bar + TOL
report("Proposition 6 part 2 tail error", ok, 3, f"r-bar = {r_bar:.4f}")

# Proposition 7: liquidation-threshold change is an exact shock shift.
ok = True
for _ in range(500):
    L = rng.uniform(0.5, 3)
    mu = random_smooth_book(L, lam_max=1.5).plus(Book(rng.uniform(0, 4, 3), rng.exponential(0.2, 3)))
    s, delta = rng.uniform(-0.5, 0.5), rng.uniform(0, 1.5)
    ok &= abs(lfp(mu.shifted(s), delta, L) - (s + lfp(mu, delta - s, L))) <= 1e-9
report("Proposition 7 threshold identity", ok, 500)

# Proposition 7: first-order rates for threshold and bonus changes.
ok = True
worst = 0.0
n = 0
for _ in range(300):
    L = rng.uniform(0.5, 3)
    mu = random_smooth_book(L, lam_max=0.9)
    delta = rng.uniform(0.05, 0.8)
    D = lfp(mu, delta, L)
    lam = L * mu.density_at(D, D)
    h = 1e-7
    # Skip points within h of a density break, where the derivative jumps.
    if np.min(np.abs(mu.edges - D)) < 1e-4:
        continue
    d_s = (lfp(mu.shifted(-h), delta, L) - D) / h
    d_k = (lfp(mu.scaled(1 + h), delta, L) - D) / h
    e1 = abs(d_s - lam / (1 - lam)) / (1 + lam / (1 - lam))
    e2 = abs(d_k - L * mu.V(D)[0] / (1 - lam)) / (1 + L * mu.V(D)[0] / (1 - lam))
    worst = max(worst, e1, e2)
    n += 1
report("Proposition 7 first-order rates", worst < 1e-4, n, f"max relative error {worst:.2e}")

# Proposition 4: matched aggregates, different cascades.
ok = True
for k in [1, 2, 3, 4]:
    L, lam, d0, m, t = 1.0, 0.7, 0.3, 0.5, 0.05
    s = d0 / (1 - lam)
    g = L * t / (2 * (1 - lam))
    B = s + lam * g + L * (t + m) + 1.0
    funcs = [lambda x: np.ones_like(x)] + [lambda x, j=j: x ** j for j in range(1, k)] + [lambda x: np.exp(-x)]
    xs = B + np.arange(len(funcs), dtype=float)
    G = np.array([f(xs) for f in funcs])
    w_far = np.linalg.solve(G, -np.array([f(np.array([0.0]))[0] for f in funcs]))
    w = np.concatenate([[1.0], w_far])
    pts = np.concatenate([[0.0], xs])
    beta = Book([s + g], [m], [0, s + g], [lam / L])
    mu = beta.plus(Book(pts[w > 0], t * w[w > 0]))
    nu = beta.plus(Book(pts[w < 0], -t * w[w < 0]))
    # The density part of beta is shared by both books, so only atoms can differ.
    agg = lambda b: np.array([(f(b.ax) * b.am).sum() for f in funcs])
    ok &= np.allclose(agg(mu), agg(nu), rtol=1e-9, atol=1e-9)
    ok &= lfp(mu, d0, L) - lfp(nu, d0, L) >= L * m - TOL
report("Proposition 4 matched aggregates", ok, 4, "total mass, moments up to k-1, and an exp(-x) debt statistic")

# Theorem 8: several collateral assets.
ok = True
worst = 0.0
n = 0
for _ in range(2000):
    na = rng.integers(2, 5)
    cap = rng.uniform(0.5, 3, na)
    W = rng.exponential(1, (na, na))
    Kmat = np.diag(rng.uniform(0.2, 1, na)) + 0.1 * rng.exponential(1, (na, na))
    Lam = Kmat @ W
    Lam *= rng.uniform(0.3, 0.95) / max(abs(np.linalg.eigvals(Lam)))
    W = np.linalg.solve(Kmat, Lam)
    if (W < 0).any():
        continue
    Wn = W + rng.uniform(0, 0.05, W.shape)
    steps_x = rng.uniform(0, 3, (6, na))
    steps_m = rng.exponential(0.03, (6, na))
    steps_axis = rng.integers(0, na, 6)
    eta = np.abs(Wn - W) @ cap + steps_m.sum(0)
    delta = rng.uniform(0.05, 0.5, na)

    def Vmu(D):
        return W @ np.clip(D, 0, cap)

    def Vnu(D):
        hit = D[steps_axis] >= steps_x[np.arange(6), steps_axis]
        return Wn @ np.clip(D, 0, cap) + (steps_m * hit[:, None]).sum(0)

    def solve(V):
        D = delta.copy()
        for _ in range(20000):
            new = delta + Kmat @ V(D)
            if np.max(np.abs(new - D)) < 1e-13:
                return new
            D = new
        return D

    r = np.linalg.solve(np.eye(na) - Lam, Kmat @ eta)
    Dm, Dn = solve(Vmu), solve(Vnu)
    ok &= np.all(Dm - r - 1e-8 <= Dn) and np.all(Dn <= Dm + r + 1e-8)
    worst = max(worst, float(np.max(np.abs(Dn - Dm) / np.maximum(r, 1e-15))))
    n += 1
report("Theorem 8 multi-asset bound", ok, n, f"max componentwise error/r = {worst:.4f}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
