"""A false model that passes every single-goal task (Proposition 1). It says "you stay where you are".

F(g | s, a) = c * Q*_g(s, a) for every g != s; all remaining mass stays on s.
An episode ends on reaching a rewarded state (a goal, or a hazard with reward -1).
Claim: for small c, planning in F at ANY depth is optimal for EVERY single goal.

Limit: F is built from exact Q*, so this shows existence, not that training finds it.
"""
import numpy as np
from worlds import G, grid, random_world

C = 1e-6


def backup(M, r, W):
    return M @ (r + G * np.where(r != 0, 0, W))  # rewarded states end the episode


def q_star(P, r):
    Q = np.zeros(P.shape[:2])
    for _ in range(1000):
        Q = backup(P, r, Q.max(1))
    return Q


def frozen_model(P):
    n = len(P)
    F = np.stack([C * q_star(P, np.eye(n)[g]) for g in range(n)], axis=2)
    i = np.arange(n)
    F[i, :, i] = 0
    F[i, :, i] = 1 - F.sum(2)
    assert F.min() >= 0 and np.allclose(F.sum(2), 1)
    return F


def value(P, r, pi):
    Pp = np.einsum("sa,sax->sx", pi, P)
    return np.linalg.solve(np.eye(len(r)) - G * Pp * (r == 0), Pp @ r)


def score(P, M, r, H):
    """1 = optimal, 0 = random behaviour, in the true world, from states where the episode is not over."""
    W = np.zeros(len(r))
    for _ in range(H):
        Q = backup(M, r, W)
        W = Q.max(1)
    top = Q.max(1, keepdims=True)
    pi = (Q >= top - 1e-10 * np.abs(top)).astype(float)
    pi /= pi.sum(1, keepdims=True)
    live = r == 0
    best = q_star(P, r).max(1)[live].mean()
    rand = value(P, r, np.full(P.shape[:2], 1 / P.shape[1]))[live].mean()
    return (value(P, r, pi)[live].mean() - rand) / (best - rand)


def main():
    rng = np.random.default_rng(0)
    suites = {"7x7 grid": [grid(7)], "20 random worlds": [random_world(12, 3, rng) for _ in range(20)]}
    for name, worlds in suites.items():
        n = len(worlds[0])
        Fs = [frozen_model(P) for P in worlds]
        tv = [0.5 * np.abs(F - P).sum(2).mean() for P, F in zip(worlds, Fs)]
        stay = [np.eye(n)[:, None] for _ in worlds]
        base = [0.5 * np.abs(S - P).sum(2).mean() for P, S in zip(worlds, stay)]
        print(f"{name}: one-step error {np.mean(tv):.4f}; 'nothing ever moves' scores {np.mean(base):.4f}")

        def pair():
            return np.eye(n)[rng.choice(n, 2, replace=False)]
        tasks = {
            "every single goal": lambda: list(np.eye(n)),
            "goal, avoid hazard": lambda: [a - b for a, b in (pair() for _ in range(40))],
            "two goals, 1 : 0.5": lambda: [a + 0.5 * b for a, b in (pair() for _ in range(40))],
        }
        for t, make in tasks.items():
            rs = [(P, F, r) for P, F in zip(worlds, Fs) for r in make()]
            for H in (1, 4, 12, 100):
                a = [score(P, P, r, H) for P, _, r in rs]
                b = [score(P, F, r, H) for P, F, r in rs]
                print(f"   {t:19s} H={H:<3d} true {np.mean(a):+.3f}  false {np.mean(b):+.3f}  worst false {min(b):+.3f}")
                if t == "every single goal":
                    assert min(b) > 1 - 1e-6
    print("self-check passed: the frozen model is optimal for every single goal at every tested depth")


if __name__ == "__main__":
    main()
