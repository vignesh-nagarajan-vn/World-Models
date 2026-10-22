"""Numerical checks for intervention-evaluation.md.

Each check builds a small system where the true quantities are computable
exactly (by enumeration or in closed form) and tests one stated result.

Run: python math-derivations/intervention_checks.py
"""

import itertools
import sys

import numpy as np

TOL = 1e-9
rng = np.random.default_rng(20261022)
results = []


def report(name, ok, n, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {n} cases{', ' + detail if detail else ''}")


# ---------------------------------------------------------------------------
# A small multi-agent system with an exact protocol layer.
# State s in {0..S-1}. Each agent i sees o_i = Z[theta][i, s] (the protocol
# quantity z). Agents act independently given s. The protocol transition is
# deterministic given (s, joint action, exogenous x_t); x is a fixed realized
# path, so only agent actions are random.
# ---------------------------------------------------------------------------
S, N_AG, N_ACT, N_OBS, H = 4, 2, 2, 3, 4
JOINT = list(itertools.product(range(N_ACT), repeat=N_AG))


def random_system():
    Z = {th: rng.integers(0, N_OBS, (N_AG, S)) for th in (0, 1)}
    F = {th: rng.integers(0, S, (S, len(JOINT), 2)) for th in (0, 1)}
    x = rng.integers(0, 2, H)
    return Z, F, x


def random_policy():
    p = rng.dirichlet(np.ones(N_ACT), N_OBS)
    return p


def perturb(pi, scale):
    q = pi + rng.uniform(0, scale, pi.shape)
    return q / q.sum(1, keepdims=True)


def trajectories(th, pols, Z, F, x, s0):
    """Exact law of joint-action sequences: list of (prob, states, actions)."""
    out = []
    for seq in itertools.product(range(len(JOINT)), repeat=H):
        p, s, states = 1.0, s0, [s0]
        for t, j in enumerate(seq):
            for i in range(N_AG):
                p *= pols[i][Z[th][i, s], JOINT[j][i]]
            s = F[th][s, j, x[t]]
            states.append(s)
        out.append((p, tuple(states), seq))
    return out


def occupancy(traj, th, Z):
    """Per-step distribution of agent observations, pooled over agents."""
    d = np.zeros((H, N_OBS))
    for p, states, _ in traj:
        for t in range(H):
            for i in range(N_AG):
                d[t, Z[th][i, states[t]]] += p / N_AG
    return d


def delta(pi, pih):
    return 0.5 * np.abs(pi - pih).sum(1)


# Lemma 2 (multi-agent simulation lemma), both orderings, and the
# trajectory TV bound.
ok = True
worst = 0.0
n = 0
for _ in range(300):
    Z, F, x = random_system()
    th = rng.integers(0, 2)
    pi = [random_policy() for _ in range(N_AG)]
    pih = [perturb(p, rng.uniform(0.05, 1.0)) for p in pi]
    s0 = rng.integers(0, S)
    T_true = trajectories(th, pi, Z, F, x, s0)
    T_hat = trajectories(th, pih, Z, F, x, s0)
    Yfun = rng.normal(size=(len(T_true),))
    span = Yfun.max() - Yfun.min()
    p_true = np.array([t[0] for t in T_true])
    p_hat = np.array([t[0] for t in T_hat])
    gap = abs(p_true @ Yfun - p_hat @ Yfun)
    tv = 0.5 * np.abs(p_true - p_hat).sum()
    for T_ref in (T_true, T_hat):
        # Right side: sum over steps of E[sum_i delta_i(o_i)] under the
        # reference rollout, computed exactly.
        rhs = 0.0
        for p, states, _ in T_ref:
            for t in range(H):
                for i in range(N_AG):
                    rhs += p * delta(pi[i], pih[i])[Z[th][i, states[t]]]
        ok &= tv <= rhs + TOL and gap <= span * rhs + TOL
        worst = max(worst, tv / rhs if rhs > 0 else 0)
    n += 1
report("Lemma 2 simulation lemma (both orderings)", ok, n, f"max TV/bound = {worst:.3f}")

# Proposition 3: chi-square change of measure, and the TV alternative.
ok = True
worst = 0.0
for _ in range(5000):
    k = rng.integers(2, 30)
    d_obs = rng.dirichlet(np.ones(k))
    d_new = rng.dirichlet(np.ones(k) * rng.uniform(0.2, 3))
    dl = rng.uniform(0, 1, k) ** rng.uniform(0.3, 3)
    chi2 = np.sum(d_new**2 / d_obs) - 1
    lhs = d_new @ dl
    rhs_chi = np.sqrt(1 + chi2) * np.sqrt(d_obs @ dl**2)
    rhs_tv = d_obs @ dl + 0.5 * np.abs(d_new - d_obs).sum()
    ok &= lhs <= rhs_chi + TOL and lhs <= rhs_tv + TOL
    worst = max(worst, lhs / min(rhs_chi, rhs_tv))
report("Proposition 3 change of measure", ok, 5000, f"max lhs/min(bounds) = {worst:.3f}")

# Proposition 3 end to end: model error under new parameters is bounded by
# span * sum_t n_t sqrt(1 + chi2_t) eps, with d_t from simulated (pi-hat)
# rollouts under the new parameters and d_obs from training rollouts.
ok = True
worst = worst_noshift = 0.0
n = 0
for _ in range(300):
    Z, F, x = random_system()
    pi0 = random_policy()
    pi = [pi0] * N_AG                      # one agent type
    pih = [perturb(pi0, rng.uniform(0.05, 0.6))] * N_AG
    s0 = rng.integers(0, S)
    T_obs = trajectories(0, pi, Z, F, x, s0)
    d_obs = occupancy(T_obs, 0, Z).mean(0)
    if np.any(d_obs <= 0):
        d_obs = 0.99 * d_obs + 0.01 / N_OBS   # training data covers every o
    T_new_true = trajectories(1, pi, Z, F, x, s0)
    T_new_hat = trajectories(1, pih, Z, F, x, s0)
    Yfun = rng.normal(size=(len(T_new_true),))
    span = Yfun.max() - Yfun.min()
    err = abs(np.array([t[0] for t in T_new_true]) @ Yfun - np.array([t[0] for t in T_new_hat]) @ Yfun)
    dl = delta(pi0, pih[0])
    eps = np.sqrt(d_obs @ dl**2)
    d_new = occupancy(T_new_hat, 1, Z)
    chi2 = [np.sum(d_new[t] ** 2 / d_obs) - 1 for t in range(H)]
    bound = span * sum(N_AG * np.sqrt(1 + c) * eps for c in chi2)
    ok &= err <= bound + TOL
    worst = max(worst, err / bound)
    # Negative control: the bound with the overlap term removed. A small Y
    # span relative to the error makes violations visible, so use the TV
    # form directly: trajectory TV against sum_t n_t eps.
    tv = 0.5 * np.abs(np.array([t[0] for t in T_new_true]) - np.array([t[0] for t in T_new_hat])).sum()
    worst_noshift = max(worst_noshift, tv / (H * N_AG * eps))
    n += 1
report("Proposition 3 end-to-end error bound", ok, n, f"max error/bound = {worst:.3f}")
report("Negative control: no overlap term", worst_noshift > 1, n, f"max TV/(sum_t n_t eps) = {worst_noshift:.2f}, must exceed 1")


# Proposition 4: classifier-based chi-square estimate, Gaussian case where
# chi2(N(m1, I) || N(m0, I)) = exp(|m1 - m0|^2) - 1 and the log ratio is
# linear, so logistic regression is well specified.
def logistic_fit(X, y, iters=50):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y)
        Hm = (Xb * (p * (1 - p))[:, None]).T @ Xb + 1e-8 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


ok = True
rows = []
for dist in [0.3, 0.6, 0.9]:
    for dim in [1, 3]:
        m = np.zeros(dim)
        m[0] = dist
        n_tr, n_te = 40000, 40000
        X_obs, X_new = rng.normal(size=(n_tr, dim)), rng.normal(size=(n_tr, dim)) + m
        w = logistic_fit(np.vstack([X_obs, X_new]), np.r_[np.zeros(n_tr), np.ones(n_tr)])
        X_te = rng.normal(size=(n_te, dim)) + m
        ratio = np.exp(np.hstack([X_te, np.ones((n_te, 1))]) @ w)   # prior ratio is 1
        est, true = ratio.mean() - 1, np.exp(dist**2) - 1
        rel = abs(est - true) / true
        rows.append(f"d={dist},dim={dim}: {est:.3f} vs {true:.3f}")
        ok &= rel < 0.15
report("Proposition 4 chi-square estimate", ok, len(rows), "; ".join(rows))

# Proposition 5: placebo rank test has size at most alpha under
# exchangeability, here with heavy-tailed residuals.
n_plac, alpha, reps = 19, 0.05, 40000
R = rng.standard_t(3, size=(reps, n_plac + 1))
pval = (1 + (np.abs(R[:, 1:]) >= np.abs(R[:, :1])).sum(1)) / (n_plac + 1)
size = (pval <= alpha).mean()
se = np.sqrt(alpha * (1 - alpha) / reps)
R[:, 0] += 4.0
power = ((1 + (np.abs(R[:, 1:]) >= np.abs(R[:, :1])).sum(1)) / (n_plac + 1) <= alpha).mean()
report("Proposition 5 placebo test size", size <= alpha + 3 * se, reps, f"size {size:.4f} at alpha {alpha}, power {power:.2f} at a 4-scale effect")

# Proposition 6: bias of the behavioral estimate is within the two model
# errors. Here behavior truly changes, and the estimate is checked exactly.
ok = True
n = 0
for _ in range(200):
    Z, F, x = random_system()
    pi0 = random_policy()
    pi_new = perturb(pi0, 0.8)              # behavior after the event
    pih = perturb(pi0, 0.3)                 # learned policy
    s0 = rng.integers(0, S)
    Yfun = rng.normal(size=(len(JOINT) ** H,))

    def mu(th, p):
        return np.array([t[0] for t in trajectories(th, [p] * N_AG, Z, F, x, s0)]) @ Yfun

    B = mu(1, pi_new) - mu(1, pi0)
    E_e = mu(1, pih) - mu(1, pi0)
    E_p = mu(0, pih) - mu(0, pi0)
    # Expected residuals (outcome noise has mean zero given x).
    R_e = mu(1, pi_new) - mu(1, pih)
    R_p = mu(0, pi0) - mu(0, pih)
    B_hat = R_e - R_p
    ok &= abs((B_hat - B) - (-E_e + E_p)) < 1e-9 and abs(B_hat - B) <= abs(E_e) + abs(E_p) + TOL
    n += 1
report("Proposition 6 behavioral bias identity", ok, n)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
