"""Numerical checks for math-derivations/model-layer-guarantees.md (M3).

Part 1 checks S1 to S4 (smoothing the liquidation threshold). Part 2 checks
P1 to P4 (price impact from the pool, arbitrage and the liquidator), using an
exact constant-product pool written here, independent of the wmcredit package.

Each check prints PASS or FAIL with its worst ratio, and the script exits
nonzero on any failure. Negative controls must fail their weakened bound, so
the checks are not vacuous. numpy only; about 10 seconds.

    python math-derivations/model_layer_checks.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

RESULTS = []


def report(name, ok, detail):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def softplus(z):
    z = np.asarray(z, float)
    return np.where(z > 30, z, np.log1p(np.exp(np.minimum(z, 30))))


# ---------------------------------------------------------------- part 1

def s1_error(x, w, h):
    """|sum w 1[x<0] - sum w sigmoid(-x/h)|."""
    return abs((w * (x < 0)).sum() - (w * sig(-x / h)).sum())


def s1_bound(x, w, h, d):
    """Proposition S1: half the weight within d of the threshold, plus W sigmoid(-d/h)."""
    return 0.5 * w[np.abs(x) < d].sum() + w.sum() * sig(-d / h)


def check_s1(rng):
    worst, worst_ctrl = 0.0, np.inf
    for _ in range(400):
        n = int(rng.integers(20, 500))
        h = 10 ** rng.uniform(-3, -0.5)
        x = rng.normal(rng.uniform(-0.2, 0.2), rng.uniform(0.01, 0.5), n)
        if rng.random() < 0.2:
            x[: n // 10] = 0.0                      # a wall exactly at the threshold
        w = rng.exponential(1.0, n)
        d = h * rng.uniform(0.2, 10)
        err = s1_error(x, w, h)
        worst = max(worst, err / s1_bound(x, w, h, d))
        # negative control: dropping the near-threshold term must fail somewhere
        tail_only = w.sum() * sig(-d / h)
        if err > 0:
            worst_ctrl = min(worst_ctrl, tail_only / err)
    report("S1 outcome error <= half near weight + W sigmoid(-d/h)", worst <= 1 + 1e-12, f"max error/bound {worst:.3f}")
    report("S1 negative control (tail term alone)", worst_ctrl < 1, f"min bound/error {worst_ctrl:.3g} (< 1 means it fails, as it should)")


def check_s1_rate(rng):
    """Density at most rho near the threshold: error <= rho h (1 + log(W / (rho h)))."""
    worst = 0.0
    for _ in range(200):
        rho = rng.uniform(5, 200)
        h = 10 ** rng.uniform(-4, -2)
        # uniform density rho on [-a, b], resolved finely, plus far mass
        a, b = rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.3)
        spacing = h / 50
        x_near = np.arange(-a, b, spacing) + spacing / 2
        w_near = np.full(len(x_near), rho * spacing)
        x_far = rng.uniform(0.5, 2, 50) * rng.choice([-1, 1], 50)
        w_far = rng.exponential(1.0, 50)
        x, w = np.concatenate([x_near, x_far]), np.concatenate([w_near, w_far])
        W = w.sum()
        bound = rho * h * (1 + math.log(W / (rho * h)))
        worst = max(worst, s1_error(x, w, h) / bound)
    report("S1 rate rho h (1 + log(W/(rho h))) under a density bound", worst <= 1 + 1e-9, f"max error/bound {worst:.3f}")


def V_exact_pc(D, edges, dens):
    """Forced-sale curve of a piecewise-constant density."""
    D = np.atleast_1d(D)[:, None]
    lo, hi = edges[:-1][None, :], edges[1:][None, :]
    return (dens[None, :] * (np.clip(D, lo, hi) - lo)).sum(1)


def V_smooth_pc(D, edges, dens, h):
    """int sigmoid((D - x)/h) f(x) dx, exact for piecewise-constant f."""
    D = np.atleast_1d(D)[:, None]
    lo, hi = edges[:-1][None, :], edges[1:][None, :]
    return (dens[None, :] * h * (softplus((D - lo) / h) - softplus((D - hi) / h))).sum(1)


def check_s2(rng):
    worst, sharp_min, worst_ctrl = 0.0, np.inf, np.inf
    for _ in range(300):
        k = int(rng.integers(1, 8))
        edges = np.sort(rng.uniform(-1, 1, k + 1))
        rho = rng.uniform(0.1, 5)
        dens = rng.uniform(0, rho, k)
        dens[rng.integers(k)] = rho
        h = 10 ** rng.uniform(-3, -1)
        grid = np.concatenate([np.linspace(-1.5, 1.5, 4000), edges, edges + 1e-9, edges - 1e-9])
        eta = np.max(np.abs(V_exact_pc(grid, edges, dens) - V_smooth_pc(grid, edges, dens, h)))
        worst = max(worst, eta / (rho * h * math.log(2)))
        worst_ctrl = min(worst_ctrl, (0.5 * rho * h * math.log(2)) / eta if eta > 0 else np.inf)
        # sharpness: one block of density rho, wide relative to h, attains the bound at its edge
        e1 = np.array([0.0, 200 * h])
        eta1 = np.max(np.abs(V_exact_pc(e1, e1, np.array([rho])) - V_smooth_pc(e1, e1, np.array([rho]), h)))
        sharp_min = min(sharp_min, eta1 / (rho * h * math.log(2)))
    report("S2 eta_h <= rho h log 2 for density <= rho", worst <= 1 + 1e-9, f"max eta/bound {worst:.4f}")
    report("S2 sharp: uniform block attains rho h log 2 at its edge", sharp_min >= 1 - 1e-6, f"min eta/bound {sharp_min:.6f}")
    report("S2 negative control (half the bound)", worst_ctrl < 1, f"min (bound/2)/eta {worst_ctrl:.3f} (< 1 means it fails, as it should)")


def check_atom_floor(rng):
    """Any atomic book: sup |V - V^h| >= m_max / 2 for every h."""
    worst = np.inf
    for _ in range(200):
        n = int(rng.integers(1, 40))
        drops = np.sort(rng.uniform(-1, 1, n))
        masses = rng.exponential(1, n)
        h = 10 ** rng.uniform(-3, 0.5)
        i = int(np.argmax(masses))
        x0 = drops[i]
        pts = np.array([x0, np.nextafter(x0, -np.inf)])
        V = ((drops[None, :] <= pts[:, None]) * masses).sum(1)
        Vh = (masses * sig((pts[:, None] - drops[None, :]) / h)).sum(1)
        worst = min(worst, np.max(np.abs(V - Vh)) / (masses[i] / 2))
    report("Atom floor: eta_h >= m_max / 2 at every h", worst >= 1 - 1e-9, f"min eta/(m_max/2) {worst:.6f}")


def lfp_atomic(drops, masses, delta, phi):
    """Least fixed point of D = delta + phi(V(D)) for a finite book (exact)."""
    D = delta
    for _ in range(len(drops) + 2):
        Dn = delta + phi(masses[drops <= D].sum())
        if Dn <= D:
            return D
        D = Dn
    raise RuntimeError("no convergence")


def lfp_smooth(drops, masses, delta, phi, h, hi):
    """Least fixed point of the smoothed map: the smallest root of T^h(D) - D on
    [delta, hi], found on a fine grid and refined by bisection."""
    T = lambda D: delta + phi((masses[None, :] * sig((np.atleast_1d(D)[:, None] - drops[None, :]) / h)).sum(1))
    near_atoms = np.clip(drops[None, :] + np.linspace(-20 * h, 20 * h, 81)[:, None], delta, hi).ravel()
    grid = np.unique(np.concatenate([np.linspace(delta, hi, 20001), near_atoms]))
    g = T(grid) - grid
    idx = np.argmax(g <= 0)
    if g[idx] > 0:
        raise RuntimeError("no root")
    if idx == 0:
        return delta
    a, b = grid[idx - 1], grid[idx]
    for _ in range(80):
        m = 0.5 * (a + b)
        if T(m)[0] - m > 0:
            a = m
        else:
            b = m
    return b


def check_s3(rng):
    """Strictly increasing phi: smoothed cascades converge to the exact one for
    every shock, including shocks where the exact cascade is tangent at an atom."""
    worst = worst_coarse = 0.0
    tangent_cases = 0
    for trial in range(60):
        n = int(rng.integers(3, 15))
        drops = np.sort(rng.uniform(0, 1, n))
        masses = rng.exponential(1, n) / n
        L = rng.uniform(0.2, 2.0)
        phi = lambda v, L=L: L * v
        if trial % 3 == 0:
            # tangent case: choose delta so that T(x_i^-) = x_i at some atom i
            i = int(rng.integers(1, n))
            delta = drops[i] - L * masses[:i].sum()
            if delta < 0 or lfp_atomic(drops, masses, delta, phi) <= drops[i]:
                continue
            tangent_cases += 1
        else:
            delta = rng.uniform(0, 0.8)
        Dstar = lfp_atomic(drops, masses, delta, phi)
        hi = delta + L * masses.sum() + 0.1
        errs = [abs(lfp_smooth(drops, masses, delta, phi, h, hi) - Dstar) for h in (1e-3, 1e-4, 1e-5)]
        gap = np.min(np.abs(drops - Dstar))
        # converging: the error at the smallest h is tiny relative to the distance to the nearest atom
        worst = max(worst, errs[-1] / max(gap, 1e-12))
        worst_coarse = max(worst_coarse, errs[0])
    report("S3 smoothed cascade -> exact cascade (strictly increasing phi)", worst < 0.05 and tangent_cases >= 5,
           f"max |D*_h - D*| {worst_coarse:.2e} at h=1e-3, max error/(distance to nearest atom) {worst:.1e} at h=1e-5; "
           f"{tangent_cases} tangent cases")


# ---------------------------------------------------------------- part 2

class Pool:
    def __init__(self, x, y, f):
        self.x, self.y, self.f = float(x), float(y), float(f)

    @property
    def price(self):
        return self.y / self.x

    def sell(self, v):
        vin = v * (1 - self.f)
        out = self.y * vin / (self.x + vin)
        self.x += v
        self.y -= out
        return out

    def buy_to_price(self, target):
        """Pay numeraire until the price rises to target; returns collateral bought."""
        if target <= self.price:
            return 0.0
        a, b, c = 1 - self.f, self.y * (2 - self.f), self.y ** 2 - self.x * self.y * target
        q = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
        qin = q * (1 - self.f)
        out = self.x * qin / (self.y + qin)
        self.y += q
        self.x -= out
        return out

    def sell_to_price(self, target):
        """Sell collateral until the price falls to target; returns collateral sold."""
        if target >= self.price:
            return 0.0
        a, b, c = 1 - self.f, self.x * (2 - self.f), self.x ** 2 - self.x * self.y / target
        v = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
        self.sell(v)
        return v

    def marginal_sell_price(self, v):
        """d(proceeds)/dv after selling v."""
        return self.x * self.y * (1 - self.f) / (self.x + (1 - self.f) * v) ** 2


def phi_dex(X, f, v):
    return math.log(X + v) + math.log(X + (1 - f) * v) - 2 * math.log(X)


def check_amm(rng):
    worst_formula = worst_concave = worst_lip = worst_cap = 0.0
    for _ in range(300):
        X = 10 ** rng.uniform(2, 5)
        p = rng.uniform(100, 4000)
        f = rng.choice([0.0005, 0.003, 0.01])
        v = X * 10 ** rng.uniform(-5, 0)
        pool = Pool(X, X * p, f)
        p0 = pool.price
        pool.sell(v)
        worst_formula = max(worst_formula, abs(-math.log(pool.price / p0) - phi_dex(X, f, v)))
        vs = np.sort(X * 10 ** rng.uniform(-5, 0, 3))
        s1 = (phi_dex(X, f, vs[1]) - phi_dex(X, f, vs[0])) / (vs[1] - vs[0])
        s2 = (phi_dex(X, f, vs[2]) - phi_dex(X, f, vs[1])) / (vs[2] - vs[1])
        worst_concave = max(worst_concave, s2 - s1)                       # concave: slopes fall
        worst_lip = max(worst_lip, s1 / ((2 - f) / X))                     # slope <= (2 - f)/X
        b = rng.uniform(0.02, 0.15)
        pool2 = Pool(X, X * p, f)
        oracle = p * rng.uniform(0.9, 1.0)
        cstar = (math.sqrt(X * X * p * (1 - f) * (1 + b) / oracle) - X) / (1 - f)
        if cstar > 0:
            worst_cap = max(worst_cap, abs(pool2.marginal_sell_price(cstar) * (1 + b) / oracle - 1))
    report("AMM log impact matches the pool exactly", worst_formula < 1e-9, f"max abs diff {worst_formula:.2e}")
    report("AMM impact concave with slope <= (2 - f)/X", worst_concave <= 1e-12 and worst_lip <= 1 + 1e-9,
           f"max slope increase {worst_concave:.1e}, max slope/L_dex {worst_lip:.6f}")
    report("Liquidator capacity c*: marginal price = oracle/(1 + b)", worst_cap < 1e-9, f"max rel diff {worst_cap:.2e}")


def resolve(X, X0, p, f, psi, a, tau, v, steps=2000):
    """Liquidator sells v on the DEX; the arbitrageur closes a fraction a of the log
    gap each step while it exceeds tau, and the exchange moves by psi * (collateral
    sold there) / X0. When a (1 + k) > 1 the gap overshoots and changes sign, and
    the arbitrageur then trades the other way, as `_trade_for_fraction` does.
    Returns the resolved exchange log drop."""
    pool = Pool(X, X * p, f)
    cex = math.log(p)
    pool.sell(v)
    for _ in range(steps):
        gap = math.log(pool.price) - cex
        if abs(gap) <= tau or abs(gap) < 1e-15:
            break
        target = pool.price * math.exp(-a * gap)
        if gap < 0:            # DEX below the exchange: buy on the DEX, sell on the exchange
            cex -= psi * pool.buy_to_price(target) / X0
        else:                  # DEX above: sell on the DEX, buy on the exchange
            cex += psi * pool.sell_to_price(target) / X0
    return math.log(p) - cex


def check_transmission(rng):
    worst_slope = worst_old = worst_dead = worst_a = worst_lip = 0.0
    for _ in range(80):
        X0 = 10 ** rng.uniform(3, 5)
        X = X0 * rng.uniform(0.6, 1.4)
        p, f = rng.uniform(500, 3000), 0.003
        psi = rng.uniform(0.1, 1.0)
        kx = psi * (1 - f) * X / ((2 - f) * X0)
        L_new = psi * (1 - f) / (X0 * (1 + kx))
        k0 = psi * (1 - f) / (2 - f)
        L_old = (k0 / (1 + k0)) * (2 - f) / X0                        # the pre-fix code's slope
        v = X * 1e-6
        D = resolve(X, X0, p, f, psi, a=0.8, tau=0.0, v=v)
        worst_slope = max(worst_slope, abs(D / v / L_new - 1))
        worst_old = max(worst_old, abs(D / v / L_old - 1))
        # speed independence: a different closing fraction gives the same resolved move
        D2 = resolve(X, X0, p, f, psi, a=0.3, tau=0.0, v=v)
        worst_a = max(worst_a, abs(D2 / D - 1))
        # dead zone: with threshold tau the resolved move falls short by at most k tau / (1 + k)
        vbig = X * rng.uniform(0.001, 0.05)
        tau = rng.uniform(0.001, 0.01)
        full = resolve(X, X0, p, f, psi, a=0.8, tau=0.0, v=vbig)
        dz = resolve(X, X0, p, f, psi, a=0.8, tau=tau, v=vbig)
        kpost = psi * (1 - f) * (X + vbig) / ((2 - f) * X0)
        worst_dead = max(worst_dead, abs(full - dz) / (kpost * tau / (1 + kpost)))
        # global Lipschitz: the resolved map never rises faster than L_phi
        vs = np.linspace(0, X * 0.05, 30)
        Ds = np.array([resolve(X, X0, p, f, psi, a=0.8, tau=0.0, v=float(u)) for u in vs])
        worst_lip = max(worst_lip, np.max(np.diff(Ds) / np.diff(vs)) / L_new)
    report("Transmitted impact slope at 0 = psi (1-f) / (X0 (1 + k)), k at the current reserve", worst_slope < 2e-3,
           f"max rel diff {worst_slope:.2e}")
    report("Pre-fix formula (k at the fitted reserve) misses when X != X0", worst_old > 0.01,
           f"max rel diff {worst_old:.3f} (> 0.01 confirms the fix matters)")
    report("Resolved impact independent of the closing fraction", worst_a < 2e-3, f"max rel diff {worst_a:.2e}")
    report("Arbitrage dead zone shifts the move by at most k tau / (1 + k)", worst_dead <= 1 + 1e-2, f"max |shift|/bound {worst_dead:.3f}")
    report("Resolved impact is L_phi-Lipschitz", worst_lip <= 1 + 2e-3, f"max slope/L_phi {worst_lip:.4f}")


def check_s5(rng):
    """S5: moments and scaling of the one-drop error for a Poisson book."""
    c1, c2, c4 = 2 * np.log(2), 2 * np.log(2) - 1, 2 * np.log(2) - 4 / 3
    # the constants, by quadrature
    v = np.linspace(0, 60, 600001)
    quad = [2 * np.trapezoid(sig(-v) ** p, v) for p in (1, 2, 4)]
    report("S5 constants c1, c2, c4", max(abs(a - b) for a, b in zip(quad, (c1, c2, c4))) < 1e-6,
           f"quadrature {quad[0]:.6f} {quad[1]:.6f} {quad[2]:.6f}")
    ok_m2, ok_mean, ok_bounds, slopes = True, True, True, {}
    worst_m2 = 0.0
    for nh in (0.02, 0.2, 2.0, 20.0):
        h, B = 0.01, 25.0                      # window of +-B h; sigma(-25) ~ 1e-11
        n = nh / h
        errs, Em, Em2, Em4 = [], 1.0, 2.0, 24.0  # exponential masses with mean 1
        for _ in range(4000):
            k = rng.poisson(2 * B * h * n)
            u = rng.uniform(-B * h, B * h, k)
            m = rng.exponential(1.0, k)
            errs.append(float((np.where(u <= 0, 1.0, -1.0) * m * sig(-np.abs(u) / h)).sum()))
        e = np.asarray(errs)
        m2 = c2 * n * Em2 * h
        se_m2 = np.std(e ** 2) / np.sqrt(len(e))
        worst_m2 = max(worst_m2, abs(np.mean(e ** 2) - m2) / max(se_m2, 1e-12))
        ok_m2 &= abs(np.mean(e ** 2) - m2) <= 4 * se_m2
        ok_mean &= abs(e.mean()) <= 4 * e.std() / np.sqrt(len(e)) + 1e-12
        up = min(c1 * n * Em * h, np.sqrt(m2))
        lo = np.sqrt(m2) / np.sqrt(3 + c4 * Em4 / (c2 ** 2 * n * Em2 ** 2 * h))
        mabs, se_abs = np.mean(np.abs(e)), np.std(np.abs(e)) / np.sqrt(len(e))
        ok_bounds &= (mabs <= up + 4 * se_abs) and (mabs >= lo - 4 * se_abs)
    report("S5 mean zero and E err^2 = c2 n E[m^2] h", ok_m2 and ok_mean, f"worst |m2 - formula| / se {worst_m2:.2f}")
    report("S5 E|err| between the lower and upper bounds", ok_bounds, "nh from 0.02 to 20")
    # scaling: slope of E|err| in h at fixed intensity, sparse and dense
    for n, lab, reps in ((5.0, "sparse", 60000), (20000.0, "dense", 3000)):
        hs = np.array([0.004, 0.002, 0.001])
        means = []
        for h in hs:
            vals = []
            for _ in range(reps):
                k = rng.poisson(2 * 25 * h * n)
                u = rng.uniform(-25 * h, 25 * h, k)
                m = rng.exponential(1.0, k)
                vals.append(abs(float((np.where(u <= 0, 1.0, -1.0) * m * sig(-np.abs(u) / h)).sum())))
            means.append(np.mean(vals))
        slopes[lab] = np.polyfit(np.log(hs), np.log(means), 1)[0]
    report("S5 slope near 1 when sparse, near 1/2 when dense", abs(slopes["sparse"] - 1) < 0.1 and abs(slopes["dense"] - 0.5) < 0.1,
           f"sparse {slopes['sparse']:.3f}, dense {slopes['dense']:.3f}")


def main():
    rng = np.random.default_rng(20261113)
    check_s1(rng)
    check_s1_rate(rng)
    check_s2(rng)
    check_atom_floor(rng)
    check_s3(rng)
    check_s5(np.random.default_rng(20261119))
    check_amm(rng)
    check_transmission(rng)
    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
