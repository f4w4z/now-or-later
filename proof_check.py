"""Numerical checks of the theorems, written from the paper's statements only. Run: python proof_check.py"""
import numpy as np

rng = np.random.default_rng(0)
best = lambda q: q >= q.max(-1, keepdims=True) - 1e-8 * np.ptp(q, axis=-1, keepdims=True) - 1e-15


def later(M, r1, r):
    """Optimal sets for the now-or-later task (r1, r): first step, last step."""
    last = M @ r
    return best(M @ (r1 + last.max(1))), best(last)


def scores(M, r, T):
    out, V = [], r
    for _ in range(T):
        out.append(M @ V); V = out[-1].max(1)
    return out


def deadline(M, r, T):
    out, V = [], r
    for _ in range(T):
        Q = M @ V
        out.append(best(Q)); V = Q.max(1)
    return out


def world(n, A):
    return rng.dirichlet(np.ones(n), (n, A))


# Theorem 9 needs more than C1, C2 and impossible transitions: jump-anywhere worlds.
for n in (2, 3, 5):
    P = np.tile(np.eye(n), (n, 1, 1))                     # action j leads to state j, from everywhere
    D = np.array([P[s, a] - P[s, b] for s in range(n) for a in range(n) for b in range(a)])
    assert np.linalg.matrix_rank(D) == n - 1              # C2; C1 holds since the rows are unit vectors
    assert (P == 0).any((0, 1)).all()                     # every state has an impossible transition
    F = 0.1 * P + 0.9 / n
    for _ in range(5000):
        r1, r = rng.normal(size=(2, n))
        if rng.random() < 0.3:                            # include exact ties
            r1[0] = r1[1]; r[0] = r[-1]
        assert all((x == y).all() for x, y in zip(later(P, r1, r), later(F, r1, r)))
    print(f"jump-anywhere, n={n}: a model with error {0.5 * np.abs(F - P).sum(2).mean():.2f} passes every now-or-later task tried")

# Theorem 2 and the converse of Theorem 8.
for _ in range(300):
    n, A = rng.integers(2, 7), rng.integers(2, 5)
    P, k = world(n, A), rng.uniform(0.02, 3)
    w = rng.normal(size=n)
    r = rng.normal(size=n)
    for t, (qP, qF) in enumerate(zip(scores(P, r, 4), scores(k * P + w, r, 4)), 1):
        shift = qF - k ** t * qP                          # the proof says: one constant for all states and actions
        assert np.ptp(shift) < 1e-12 * (1 + np.abs(qF).max() + np.abs(k ** t * qP).max())
    w -= w.mean()
    r1, r = rng.normal(size=(2, n))
    assert all((x == y).all() for x, y in zip(later(P, r1, r), later(P + w, r1, r)))

# Theorem 3.
for _ in range(300):
    n, A = rng.integers(2, 7), rng.integers(2, 5)
    u = rng.dirichlet(np.ones(n)) * 0.95 + 0.05 / n
    acts = max(n, A)
    P = np.zeros((n, acts, n))
    P[0] = np.eye(n)[np.arange(acts) % n]
    for s in range(1, n):
        P[s, 0] = 0.1 * u; P[s, 0, 0] += 0.9
        P[s, 1:] = 0.1 * u + 0.9 * rng.dirichlet(np.ones(n), acts - 1) * 0.999 + 0.0009 / n
    k = rng.uniform(0.2, 1, n); k[0] = 1
    F = k[:, None, None] * P + (1 - k)[:, None, None] * rng.dirichlet(np.ones(n), n)[:, None]
    r = rng.normal(size=n)
    assert all((x == y).all() for x, y in zip(deadline(P, r, 4), deadline(F, r, 4)))

# Theorem 10: value bound 6 * eps.
worst = 0
for _ in range(20000):
    n, A = rng.integers(2, 5), rng.integers(2, 4)
    P = world(n, A); F = P + rng.uniform(0, 1) * (np.eye(n)[rng.integers(n, size=(n, A))] - P)
    eps = 0.5 * np.abs(F - P).sum(2).max()
    r1, r = rng.choice([-1., 1.], (2, n))
    gap = np.abs(F @ (r1 + (F @ r).max(1)) - P @ (r1 + (P @ r).max(1))).max()
    worst = max(worst, gap / eps)
assert worst <= 6 + 1e-9
print(f"Theorem 10: largest value change is {worst:.2f} eps, bound 6 eps")

# Theorem 11: a noisy correct answer does not show that the noise-free choice is correct.
lead, noise = -0.02, 0.05
share = (lead + noise * (rng.normal(size=100000) - rng.normal(size=100000)) > 0).mean()
print(f"Theorem 11: the action the model rates worse is picked {100 * share:.0f}% of the time under noise")
# Unbiasedness, at a non-zero switch point and with kappa != 1.
Z, zs, kappa = 2.0, 0.37, 0.6
z = rng.uniform(-Z, Z, 4_000_000)
xi = rng.normal(size=(2, z.size)) * 0.05
est = Z * (1 - 2 * (kappa * (z - zs) + xi[0] - xi[1] > 0).mean())
assert abs(est - zs) < 5 * Z / np.sqrt(z.size)
print(f"Theorem 11: estimate {est:.4f}, true switch point {zs}")

# The worked example of Figure 1. States: start, N, M, goal. Action 0 goes to N, action 1 heads for the goal.
example = np.zeros((4, 2, 4))
example[0, 0, 1] = example[0, 1, 2] = example[1, :, 1] = example[2, :, 3] = example[3, :, 3] = 1
goal = np.eye(4)[3]
for M, want in ((example, (0, 1)), (0.5 * example + 0.125, (0.25, 0.5))):
    assert np.allclose(scores(M, goal, 2)[1][0], want)
print("Figure 1: all four values match; a sure 0.6 is refused at 1 and taken at 0.5")

# Theorem 4, with independent code: average reward over a fine grid of payments.
z = (np.arange(100_000) + 0.5) / 100_000
for v, x, y in rng.random((50, 3)):
    w, w_best = min(x, y), max(x, y)
    lost = np.maximum(z, w_best).mean() - np.where(v > z, w, z).mean()
    assert abs(lost - (w_best ** 2 - w ** 2) / 2 - (v - w) ** 2 / 2) < 1e-4

# Theorems 5 and 6 and Proposition 7 in small random worlds.
worst = 0
for _ in range(300):
    n, A = rng.integers(2, 6), rng.integers(2, 4)
    P, r = world(n, A), rng.random((20_000, n))
    F = P + rng.uniform(0, 1) * (world(n, A) - P)
    q = r @ F[0].T
    a = q.argmax(1)
    gap = q.max(1) - (r @ P[0].T)[np.arange(len(a)), a]
    loss, p = (gap ** 2).mean() / 2, np.bincount(a, minlength=A) / len(a)
    tv = 0.5 * np.abs(F[0] - P[0]).sum(1)
    ok = p > 0.01
    worst = max(worst, (tv[ok] / (3 * np.sqrt(3 * n * loss / p[ok] ** 3))).max())
    k, nu, T, r = rng.uniform(0.1, 0.9), rng.dirichlet(np.ones(n)), rng.integers(1, 5), rng.random(n)
    V, W = scores(k * P + (1 - k) * nu, r, T)[-1].max(1), scores(P, r, T)[-1].max(1)
    assert ((V - W) ** 2).mean() / 2 >= (1 - k ** T) ** 2 * W.var() / 2 - 1e-12
assert worst <= 1
print(f"Theorem 6: the true error is at most {worst:.2f} of the bound")
print("all checks passed")
