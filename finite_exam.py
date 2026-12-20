"""A finite now-or-later exam with a proven error bound (CPU; numpy, and scipy for the adversary).

The examiner knows P. Every question is "from state s, with reward r1 at step 1 and r at step 2,
which action first?". Questions come in three kinds (names follow the proof of Theorem 9):
  A) tie probes: one-step rewards y +- eta * D^, where actions a, b tie for best at y
  B) plain one-step questions: does the model pick sigma(x) at x for reward r_j?
  C) value probes: r1 = -V_P(r_j) + q +- eta * D^, then r_j
Claim: passing all of them gives TV(F, P) <= 22 n^2 eta / (mu tau) in every row.

Limit: noiseless choices and a fully known P; handle wrong answers before using it on a benchmark.
"""
import numpy as np
from scipy.optimize import linprog
from fog_check import world
from worlds import grid
from stress_check import crossroads


def zero_sum_basis(M, n):
    """Orthonormal basis of the vectors orthogonal to 1 and to the rows of M."""
    X = np.vstack([np.ones(n), M]) if len(M) else np.ones((1, n))
    u, s, vt = np.linalg.svd(X)
    return vt[(s > 1e-10).sum():]


def build(P, eta, rng):
    n = len(P)
    acts = [P[s][np.sort(np.unique(P[s].round(12), axis=0, return_index=True)[1])] for s in range(n)]
    # n - 1 action differences that span the zero-sum vectors, chosen greedily
    pairs = [(s, a, b) for s in range(n) for a in range(len(acts[s])) for b in range(a)]
    unit = {p: (d := acts[p[0]][p[1]] - acts[p[0]][p[2]]) / np.linalg.norm(d) for p in pairs}
    basis, left = [], zero_sum_basis([], n)
    while len(basis) < n - 1:
        p = max(pairs, key=lambda p: np.linalg.norm(left @ unit[p]))
        basis.append(p)
        left = zero_sum_basis(np.array([unit[b] for b in basis]), n)
    mu = np.linalg.svd(np.array([unit[p] for p in basis]) @ zero_sum_basis([], n).T, compute_uv=False)[-1]
    probes, qs = [], {}
    for p in basis:
        s, a, b = p
        others = [c for c in range(len(acts[s])) if c not in (a, b)]
        # q: a and b tie at 0, every other action is worth -1
        q = np.linalg.lstsq(acts[s][[a, b] + others], np.array([0, 0] + [-1.0] * len(others)), rcond=None)[0]
        assert np.allclose(acts[s][[a, b] + others] @ q, [0, 0] + [-1] * len(others)), "C1 fails"
        qs[p] = q
        for u in [np.zeros(n)] + list(0.25 * zero_sum_basis(np.array([unit[p]]), n)):
            probes.append((p, q + u))
    # policies that cover every action, each sharing a state's choice with the first one
    assert all((np.vstack(acts)[:, g] == 0).any() for g in range(n)), "some state is reachable from everywhere"
    need = {(s, a) for s in range(n) for a in range(len(acts[s]))}
    cells, tau = [], np.inf
    for _ in range(400):
        if not need:
            break
        best = None
        for r in rng.uniform(-1, 1, size=(300, n)):
            r = r / np.abs(r).max()
            v = [A @ r for A in acts]
            sig = [int(x.argmax()) for x in v]
            if cells and not any(a == b for a, b in zip(sig, cells[0][0])):
                continue
            room = min(((v[s][sig[s]] - v[s][c]) / np.linalg.norm(acts[s][sig[s]] - acts[s][c])
                        for s in range(n) for c in range(len(v[s])) if c != sig[s]))
            key = (len(need & set(enumerate(sig))), room)
            if room > 1e-3 and (best is None or key > best[0]):
                best = key, r, sig, room
        if best is None or best[0][0] == 0:
            continue
        _, r, sig, room = best
        R = np.vstack([r, r + 0.9 * room * zero_sum_basis([], n)])
        R /= np.abs(R).max()
        tau = min(tau, np.linalg.svd(R @ zero_sum_basis([], n).T, compute_uv=False)[-1])
        cells.append((sig, R))
        need -= set(enumerate(sig))
    if need:
        return None
    count = 2 * len(probes) + len(cells) * (n * n + 2 * n * (n - 1))
    bound = 22 * n ** 2 * eta / (mu * tau)
    return dict(acts=acts, basis=basis, unit=unit, probes=probes, qs=qs, cells=cells, eta=eta,
                mu=mu, tau=tau, count=count, bound=bound, small=eta <= mu / (16 * n))


def picks(M, s, r1):
    return int((M[s] @ r1).argmax())


def grade(ex, F):
    """Number of wrong answers. F is a list of action-row arrays, like ex['acts']."""
    eta, P, wrong = ex["eta"], ex["acts"], 0

    def pair(p, y_of):
        s, a, b = p
        return sum(picks(F, s, y_of(sign)) != want for sign, want in ((1, a), (-1, b)))
    for p, y in ex["probes"]:
        wrong += pair(p, lambda sg: y + sg * eta * ex["unit"][p])
    for sig, R in ex["cells"]:
        for r in R:
            wrong += sum(picks(F, s, r) != sig[s] for s in range(len(P)))
            VP, VF = (np.array([(A @ r).max() for A in M]) for M in (P, F))
            for p in ex["basis"]:
                wrong += pair(p, lambda sg: -VP + ex["qs"][p] + sg * eta * ex["unit"][p] + VF)
    return wrong


def worst_cheat(ex, rng, tries=6):
    """Largest-error model that still passes, by linear programming on F = P + eta * z."""
    P, n = ex["acts"], len(ex["acts"])
    start = np.cumsum([0] + [len(A) * n for A in P])
    N = start[-1]

    def put(v, s, a, x):
        v[start[s] + a * n:start[s] + (a + 1) * n] += x
    rows, rhs = [], []

    def two_sided(v, p):
        s, a, b = p
        size = np.linalg.norm(P[s][a] - P[s][b])
        rows.extend([v, -v]); rhs.extend([size, size])
    for p, y in ex["probes"]:
        v = np.zeros(N); put(v, p[0], p[1], y); put(v, p[0], p[2], -y); two_sided(v, p)
    for sig, R in ex["cells"]:
        for r in R:
            for p in ex["basis"]:
                s, a, b = p
                v = np.zeros(N); put(v, s, a, ex["qs"][p]); put(v, s, b, -ex["qs"][p])
                D = P[s][a] - P[s][b]
                for x in range(n):
                    put(v, x, sig[x], D[x] * r)
                two_sided(v, p)
    Aeq = np.zeros((N // n, N))
    for i in range(N // n):
        Aeq[i, i * n:(i + 1) * n] = 1
    flat = np.concatenate([A.ravel() for A in P])
    bounds = [(-f / ex["eta"], None) for f in flat]
    best, zbest = 0, None
    for _ in range(tries):
        i = rng.integers(N // n)
        sgn = rng.choice([-1.0, 1.0], n)
        for _ in range(5):
            c = np.zeros(N); c[i * n:(i + 1) * n] = -sgn
            z = linprog(c, A_ub=np.array(rows), b_ub=rhs, A_eq=Aeq, b_eq=np.zeros(N // n), bounds=bounds).x
            sgn = np.where(z[i * n:(i + 1) * n] >= 0, 1.0, -1.0)
        tv = 0.5 * np.abs(z.reshape(-1, n)).sum(1).max()
        if tv > best:
            best, zbest = tv, z
    f = flat + 0.95 * ex["eta"] * zbest
    return [f[start[s]:start[s + 1]].reshape(-1, n) for s in range(n)]


def tv(F, P):
    return max(0.5 * np.abs(f - p).sum(1).max() for f, p in zip(F, P))


def main():
    rng = np.random.default_rng(0)
    local = lambda n, A: world(n, A, rng, True)
    cases = {"random local, 4 states, 2 actions": [local(4, 2) for _ in range(10)],
             "random local, 6 states, 2 actions": [local(6, 2) for _ in range(10)],
             "random local, 6 states, 3 actions": [local(6, 3) for _ in range(10)],
             "grid 3x3": [grid(3)]}
    for name, Ps in cases.items():
        for eta in (1e-5, 1e-6):
            out = []
            for P in Ps:
                ex = build(P, eta, np.random.default_rng(1))
                if ex is None:
                    continue
                assert grade(ex, ex["acts"]) == 0, "the true model must pass"
                F = worst_cheat(ex, rng)
                miss = grade(ex, F)
                fog = [0.99 * A + 0.01 / len(P) for A in ex["acts"]]
                assert grade(ex, fog) > 0
                if ex["small"] and miss == 0:
                    assert tv(F, ex["acts"]) <= ex["bound"]
                out.append((ex["count"], len(ex["cells"]), tv(F, ex["acts"]), ex["bound"], miss, ex["small"]))
            o = np.array(out, float)
            print(f"{name:34s} eta={eta:.0e} worlds {len(o)}/{len(Ps)}  questions {o[:,0].min():.0f}-{o[:,0].max():.0f}"
                  f"  policies {o[:,1].min():.0f}-{o[:,1].max():.0f}  best cheat's error {np.median(o[:,2]):.1e}"
                  f"  proven bound {np.median(o[:,3]):.1e}  cheats that passed {int((o[:,4]==0).sum())}  eta small enough {int(o[:,5].sum())}")


if __name__ == "__main__":
    main()
