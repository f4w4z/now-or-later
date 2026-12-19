"""Attack the fog theorem: which models survive each kind of exam? (CPU, numpy only)

After one-step tasks, a surviving model must be F(.|s,a) = k_s P(.|s,a) + w_s. Each two-step task
where the true planner is indifferent gives a linear equation on (k, w). We count what stays free.
  deadline exam (pay r at step 2):                  fog only     <=> n + 1 free numbers
  now-or-later exam (pay r1 at step 1, r at step 2): k = 1, w shared <=> n free numbers
Then we build an explicit non-fog model that passes every deadline task in a "crossroads" world.
"""
import numpy as np
from fog_check import choices, world
from worlds import grid

TOL = 1e-9


def free_numbers(P, rng, timed, m=60):
    n, A, _ = P.shape
    rows = []

    def add(s, D, r):
        sig = (P @ r).argmax(1)
        Vr = P[np.arange(n), sig] @ r
        rows.append(np.concatenate([D * Vr, np.outer(D, r).ravel()]))
        return D @ Vr
    for s in range(n):
        acts = P[s][np.unique(P[s].round(12), axis=0, return_index=True)[1]]  # drop duplicate actions
        if timed:  # r1 can make any two actions tie for best, at any r
            for D in acts[1:] - acts[0]:
                for r in rng.normal(size=(m, n)):
                    v = add(s, D, r)
                    rows[-1] = np.append(rows[-1], -v)
            continue

        def top(r):
            q = acts @ (P @ r).max(1)
            return q, int(q.argmax())
        for _ in range(m * len(acts) ** 2):
            lo, hi = rng.normal(size=(2, n))
            for r in (lo,):  # ties that hold on a whole region
                q, a = top(r)
                for b in np.flatnonzero(q > q[a] - TOL):
                    if b != a:
                        add(s, acts[a] - acts[b], r)
            if top(lo)[1] == top(hi)[1]:
                continue
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if top(mid)[1] == top(lo)[1] else (lo, mid)
            q, a = top(mid)
            for b in np.flatnonzero(q > q[a] - TOL):
                if b != a:
                    add(s, acts[a] - acts[b], mid)
    total = n + n * n
    if not rows:
        return total
    X = np.array(rows)
    if timed:
        # unknown (k, w) against a known right-hand side: count free directions, check k=1, w=0 solves it
        X, y = X[:, :-1], -X[:, -1]
        assert np.abs(X @ np.concatenate([np.ones(n), np.zeros(n * n)]) - y).max() < 1e-9
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
    return total - int((np.linalg.svd(X, compute_uv=False) > 1e-8).sum())


def crossroads(n, rng):
    """State 0 can reach any state at once. Elsewhere action 0 gets there 90% of the time, the rest wander."""
    P = np.zeros((n, n, n))
    P[0] = np.eye(n)
    wander = 0.5 / n + 0.5 * rng.dirichlet(np.ones(n), size=(n, n))
    P[1:] = wander[1:]
    P[1:, 0] = 0.9 * np.eye(n)[0] + 0.1 / n
    return P


def main():
    rng = np.random.default_rng(0)
    cases = {}
    for n in (2, 3, 4, 5, 6):
        cases[f"random, {n} states, 2 actions"] = [world(n, 2, rng, False) for _ in range(20)]
    cases["random, 6 states, 4 actions"] = [world(6, 4, rng, False) for _ in range(20)]
    cases["grid 3x3"] = [grid(3)]
    cases["grid 4x4"] = [grid(4)]
    cases["crossroads, 5 states"] = [crossroads(5, rng) for _ in range(20)]
    print(f"{'world':30s} deadline: free (fog = n+1)   now-or-later: free (ideal = n)")
    for name, Ps in cases.items():
        n = len(Ps[0])
        d, t = ([free_numbers(P, rng, x) for P in Ps] for x in (False, True))
        print(f"{name:30s} {min(d)}-{max(d)} vs {n + 1:<3d} ok {np.mean(np.array(d) == n + 1):4.0%}"
              f"        {min(t)}-{max(t)} vs {n:<3d} ok {np.mean(np.array(t) == n):4.0%}")

    n, bad, tests, tv, late = 5, 0, 0, [], 0
    for _ in range(20):
        P = crossroads(n, rng)
        k = rng.uniform(0.02, 0.1, size=n)  # heavy fog, different in every state, none at the crossroads
        k[0] = 1
        F = k[:, None, None] * P + (1 - k)[:, None, None] * rng.dirichlet(np.ones(n), size=n)[:, None]
        tv.append(0.5 * np.abs(F - P).sum(2).mean())
        for T in (1, 2, 3, 4, 5):
            for r in rng.normal(size=(500, n)):
                bad += (choices(P, r, T).argmax(1) != choices(F, r, T).argmax(1)).sum()
                tests += n
        for x in rng.normal(size=(500, 2 * n)):
            late += (choices(P, x[:n], 2, x[n:]).argmax(1) != choices(F, x[:n], 2, x[n:]).argmax(1)).sum()
    assert bad == 0 and late > 0
    print(f"uneven fog in crossroads worlds (error {np.mean(tv):.3f}): {bad} different choices of {tests} "
          f"on deadline tasks; {late} of {20 * 500 * n} on random now-or-later tasks")


if __name__ == "__main__":
    main()
