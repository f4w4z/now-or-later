"""What do a planner's choices reveal about its world model? (CPU, numpy only)

Tasks: reward r(s_T) paid only at the deadline T. The planner may re-decide at every step.
Fog model: F = k * P + (1 - k) * nu, the same k and nu for every state and action.
1) Invariance: F makes exactly the true model's choices on every deadline task, at every T.
2) Uniqueness: from choices alone at T = 1 and T = 2, recover every model that fits.
   Claim: only k * P + (constant row w) fits, which is n + 1 free numbers.
3) Adding "now or later" tasks (pay r1 at step 1 and r at step 2) fixes k. If each state is
   unreachable from somewhere in one step, w is fixed too and P is recovered exactly.

Limit: part 2 uses two actions and noiseless choices; add noise before claiming a practical test.
"""
import numpy as np


def choices(M, r, T, r1=None):
    """Q-values at the first step; r1, if given, is paid on arrival at step 1."""
    V = r
    for _ in range(T - 1):
        V = (M @ V).max(1)
    return M @ (V if r1 is None else V + r1)


def world(n, A, rng, zeros):
    P = rng.dirichlet(np.ones(n), size=(n, A))
    if zeros:  # each state is unreachable from a few state-action pairs
        keep = rng.random(P.shape) > 0.35
        while (keep.sum(2) < 2).any() or keep.all((0, 1)).any():
            keep = rng.random(P.shape) > 0.35
        P *= keep
        P /= P.sum(2, keepdims=True)
    return P


def invariance(rng):
    flips = tests = 0
    tv = []
    for _ in range(100):
        n, A = rng.integers(4, 10), rng.integers(2, 5)
        P, nu = world(n, A, rng, True), rng.dirichlet(np.ones(n))
        F = 0.05 * P + 0.95 * nu
        tv.append(0.5 * np.abs(F - P).sum(2).mean())
        for T in (1, 2, 3, 5):
            for r in rng.normal(size=(50, n)):
                q, f = choices(P, r, T), choices(F, r, T)
                flips += (q.argmax(1) != f.argmax(1)).sum()
                tests += n
    print(f"1) fog k=0.05: error {np.mean(tv):.3f}, different choices {flips} of {tests}")
    assert flips == 0


def tie(sign, lo, hi):
    """Bisect between two tasks with opposite choices to one where the planner is indifferent."""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sign(mid) == sign(lo) else (lo, mid)
    return (lo + hi) / 2


def tie_tasks(sign, dim, m, rng):
    out = []
    for _ in range(200 * m):
        a, b = rng.normal(size=(2, dim))
        if sign(a) != sign(b):
            out.append(tie(sign, a, b))
            if len(out) == m:
                break
    return np.array(out)


def recover(P, rng):
    """Uses P only through the sign of its choices. Returns (free dimensions left, recovered P)."""
    n = len(P)

    def chooser(s, T, timed=False):
        def sign(x):
            q = choices(P, x[:n], T, x[n:] if timed else None)[s]
            return q[0] > q[1]
        return sign
    # T = 1: direction of P(.|s,0) - P(.|s,1) is orthogonal to every indifferent task.
    D = np.zeros((n, n))
    for s in range(n):
        R = tie_tasks(chooser(s, 1), n, 2 * n, rng)
        D[s] = np.linalg.svd(R)[2][-1]
        probe = D[s] if chooser(s, 1)(D[s]) else -D[s]
        D[s] = probe
    # T = 2: value(x) = B[x] r + k_x * max(D[x] r, 0); each indifferent task is linear in (B, k).
    m = 3 * (n + 2)

    def row(s, r):
        return np.concatenate([np.outer(D[s], r).ravel(), D[s] * np.maximum(D @ r, 0)])
    X = np.array([row(s, r) for s in range(n) for r in tie_tasks(chooser(s, 2), n, m, rng)])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sv = np.linalg.svd(X, compute_uv=False)
    left = X.shape[1] - int((sv > 1e-9 * sv[0]).sum())
    # "Now or later" tasks add equations with a known right-hand side.
    Y, y = [], []
    for s in range(n):
        for x in tie_tasks(chooser(s, 2, True), 2 * n, m, rng):
            Y.append(row(s, x[:n])); y.append(-D[s] @ x[n:])
    sol = np.linalg.lstsq(np.vstack([X, Y]), np.concatenate([np.zeros(len(X)), y]), rcond=1e-9)[0]
    B, k = sol[:n * n].reshape(n, n), sol[n * n:]
    est = np.stack([B + k[:, None] * D, B], axis=1)
    return left, est - est.min((0, 1))  # the remaining constant row: every column of P has a zero


def main():
    rng = np.random.default_rng(0)
    invariance(rng)
    for n in (4, 5, 6):
        good, errs = 0, []
        for _ in range(20):
            P = world(n, 2, rng, True)
            left, est = recover(P, rng)
            good += left == n + 1
            errs.append(np.abs(est - P).max())
        print(f"2) n={n}: exactly n+1={n + 1} free numbers left in {good}/20 worlds")
        print(f"3) n={n}: largest error of recovered P: median {np.median(errs):.1e}, max {max(errs):.1e}")


if __name__ == "__main__":
    main()
