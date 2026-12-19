"""Estimate a world model's error from its planner's choices, wrong answers included (CPU, numpy only).

Probe: "a or b first?" with the first reward shifted by z * D^, z spread evenly over [-Z, Z]. The true
model switches from b to a at z = 0; the tested model switches at some z*. The share of "a" answers
gives z* directly, whatever symmetric noise the planner has. All questions are fixed in advance.
The switch points then give the tested model itself, up to one shared row w that no choice reveals.

    python gauge.py [WORLD_SEED]      (no argument: slippery 4x4 grid)
Limit: noise is added to first-step scores only, and repeated (equal) actions are removed.
"""
import sys
import numpy as np
WORLD = sys.argv[1:]
sys.argv = [sys.argv[0], "1"] + WORLD  # learned_check picks its world from argv
from learned_check import P, SETTINGS, n, train
from finite_exam import zero_sum_basis

Z, PUSH = 2.0, 3.0  # range of shifts; how strongly the other actions are discouraged
IDX = [np.sort(np.unique(P[s].round(12), axis=0, return_index=True)[1]) for s in range(n)]


def pairs():
    out = []
    for s in range(n):
        rows = P[s][IDX[s]]
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                D = rows[a] - rows[b]
                want = np.full(len(rows), -1.0); want[[a, b]] = 0
                out.append((s, a, b, D / np.linalg.norm(D), PUSH * np.linalg.lstsq(rows, want, rcond=None)[0]))
    return out


PAIRS = pairs()


class Planner:
    """Only its choices are visible to the examiner."""
    def __init__(self, F, noise, m, rng):
        self.F = [F[s][IDX[s]] for s in range(n)]
        self.noise, self.m, self.rng = noise, m, rng
        self.asked = self.wrong = self.other = self.stuck = self.probes = 0

    def switch(self, p, base, r=None):
        """Estimated z* for first reward base + z * D^ (then r, if given)."""
        s, a, b, D, _ = p
        z = (np.arange(self.m) + self.rng.random(self.m)) / self.m * 2 * Z - Z
        v = base if r is None else base + np.array([(A @ r).max() for A in self.F])
        score = self.F[s] @ (v[:, None] + D[:, None] * z)
        pick = (score + self.noise * self.rng.normal(size=score.shape)).argmax(0)
        ok = (pick == a) | (pick == b)
        self.asked += self.m; self.other += (~ok).sum(); self.probes += 1
        self.wrong += (pick != np.where(z > 0, a, b)).sum()
        share = (pick == a)[ok].mean() if ok.any() else 0.5
        self.stuck += share in (0, 1)
        return Z * (1 - 2 * share)


def estimate(pl, rng, J=40):
    one = np.ones(n)
    E = {}
    for p in PAIRS:
        s, a, b, D, q = p
        ys = [q] + [q + 0.5 * u for u in zero_sum_basis(D[None], n)]
        M = np.array([y + pl.switch(p, y) * D for y in ys])
        M = np.vstack([M - M.mean(1, keepdims=True), one])
        e = np.linalg.svd(M)[2][-1]
        E[s, a, b] = e * np.sign(e @ D)
    L = []
    for s in range(n):  # relative sizes of the differences at one state
        m = len(IDX[s])
        ps = [(a, b) for a in range(m) for b in range(a + 1, m)]
        rows = []
        for a in range(m):
            for b in range(a + 1, m):
                for c in range(b + 1, m):
                    X = np.zeros((n, len(ps)))
                    X[:, ps.index((a, b))], X[:, ps.index((b, c))], X[:, ps.index((a, c))] = E[s, a, b], E[s, b, c], -E[s, a, c]
                    rows.append(X)
        c = np.linalg.svd(np.vstack(rows))[2][-1] if rows else np.ones(1)
        c = c * np.sign(c.sum())
        L.append(np.array([0 * one] + [-c[ps.index((0, a))] * E[s, 0, a] for a in range(1, m)]))
    EM = np.array([E[p[:3]] for p in PAIRS])
    R = rng.uniform(-1, 1, size=(J, n))
    X, y = [], []
    for j, r in enumerate(R):
        VP = np.array([(P[s] @ r).max() for s in range(n)])
        rhs = [-E[p[:3]] @ (p[4] - VP + pl.switch(p, p[4] - VP, r) * p[3]) for p in PAIRS]
        V = np.linalg.lstsq(EM, np.array(rhs), rcond=None)[0]  # the model's values for r, up to a constant
        for x in range(n):
            row = np.zeros(n * n + n + J)
            row[x * n:(x + 1) * n], row[n * n + x], row[n * n + n + j] = r, (L[x] @ r).max(), -1
            X.append(row); y.append(V[x])
    sol = np.linalg.lstsq(np.array(X), np.array(y), rcond=1e-8)[0]
    B, k = sol[:n * n].reshape(n, n), sol[n * n:n * n + n]
    return [B[s] + k[s] * L[s] for s in range(n)]


def visible_error(F):
    """Mean one-step error after the best shared row w, which no choice can reveal, is removed."""
    G = np.vstack([F[s] - P[s][IDX[s]] for s in range(n)])
    return 0.5 * np.abs(G - np.median(G, axis=0)).sum(1).mean()


def main():
    print("world:", f"random {WORLD[0]}" if WORLD else "slippery 4x4 grid")
    runs = {"exact planner": (0.0, 400), "noisy planner": (0.05, 400), "noisy, 10x questions": (0.05, 4000)}
    print(f"{'':26s}   true error      estimated error (and % wrong answers)")
    print(f"{'model':26s} {'full':>6s} {'visible':>8s}" + "".join(f"{r:>24s}" for r in runs))
    models = {"the true world": P} | {k: train(*c, np.random.default_rng(0)) for k, c in SETTINGS.items()}
    table = []
    for name, F in models.items():
        sub = [F[s][IDX[s]] for s in range(n)]
        full = 0.5 * np.abs(np.vstack([sub[s] - P[s][IDX[s]] for s in range(n)])).sum(1).mean()
        row, txt = [full, visible_error(sub)], ""
        for noise, m in runs.values():
            pl = Planner(F, noise, m, np.random.default_rng(5))
            est = visible_error(estimate(pl, np.random.default_rng(6)))
            row.append(est)
            txt += f"{f'{est:.3f} ({100 * pl.wrong / pl.asked:.1f}%)':>24s}"
        table.append(row)
        print(f"{name:26s} {row[0]:6.3f} {row[1]:8.3f}{txt}", flush=True)
    print(f"questions: {pl.asked // 10} (first two), {pl.asked} (last); probes {pl.probes}")
    T = np.array(table)[1:]
    rk = lambda x: np.argsort(np.argsort(x))
    for i, r in enumerate(runs):
        print(f"{r:22s} rank correlation with true error {np.corrcoef(rk(T[:, 0]), rk(T[:, 2 + i]))[0, 1]:+.2f}, "
              f"estimate / visible error {np.min(T[:, 2 + i] / T[:, 1]):.2f} to {np.max(T[:, 2 + i] / T[:, 1]):.2f}")


if __name__ == "__main__":
    main()
