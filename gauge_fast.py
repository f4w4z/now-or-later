"""A cheaper error gauge without the noise floor (CPU, numpy only). Same questions as gauge.py.

1) Fit the tested model to every measured switch point at once (Gauss-Newton from the true world),
   instead of rebuilding it in stages.
2) Split the questions into two independent halves and multiply the two fitted errors. Independent
   noise averages out of the product, so a perfect model reads about zero.
Error here is the root-mean-square row error after removing the shared row w no choice can reveal.

    python gauge_fast.py [WORLD_SEED]
Limit: the fit is local; it has no guarantee for models very far from the true world.
"""
import numpy as np
from gauge import IDX, P, PAIRS, SETTINGS, WORLD, Planner, estimate, n, train, zero_sum_basis

OFF = np.cumsum([0] + [len(i) for i in IDX])  # first row of each state in the stacked model
P_ROWS = np.vstack([P[s][IDX[s]] for s in range(n)])


def measure(F, noise, m, R, rng):
    """All questions, fixed in advance, as arrays; `later` is the index of the later reward, or -1."""
    pl, out = Planner(F, noise, m, rng), []
    for p in PAIRS:
        s, a, b, D, q = p
        for u in [np.zeros(n)] + list(0.5 * zero_sum_basis(D[None], n)):
            out.append((OFF[s] + a, OFF[s] + b, D, q + u, -1, pl.switch(p, q + u)))
        for j, r in enumerate(R):
            base = q - np.array([(P[s] @ r).max() for s in range(n)])
            out.append((OFF[s] + a, OFF[s] + b, D, base, j, pl.switch(p, base, r)))
    return [np.array(c) for c in zip(*out)], pl.asked


def residuals(F, data, R, jac=True):
    """Predicted minus measured switch point, and its derivative in F."""
    ia, ib, D, base, later, z = data
    Q = F @ R.T
    sig = np.array([OFF[s] + Q[OFF[s]:OFF[s + 1]].argmax(0) for s in range(n)])  # state x reward
    V = np.take_along_axis(Q, sig, 0)
    two = later >= 0
    E, v = F[ia] - F[ib], base.copy()
    v[two] += V[:, later[two]].T
    top, bot = (E * v).sum(1), (E * D).sum(1)
    res = -top / bot - z
    if not jac:
        return res, None
    J, i = np.zeros((len(z), len(F), n)), np.arange(len(z))
    g = -v / bot[:, None] + (top / bot ** 2)[:, None] * D
    J[i, ia] += g; J[i, ib] -= g
    J[i[two][:, None], sig[:, later[two]].T] -= (E / bot[:, None])[two][:, :, None] * R[later[two]][:, None, :]
    return res, J


def fit(data, R, steps=12):
    F, H = P_ROWS.copy(), zero_sum_basis(np.zeros((0, n)), n)  # rows keep summing to 1
    res, J = residuals(F, data, R)
    for _ in range(steps):
        X = (J @ H.T).reshape(len(res), -1)
        step = np.linalg.solve(X.T @ X + 1e-6 * len(res) * np.eye(X.shape[1]), -X.T @ res).reshape(len(F), n - 1) @ H
        size = 1.0
        while size > 1e-3:
            new = residuals(F + size * step, data, R, jac=False)[0]
            if new @ new < res @ res:
                break
            size /= 2
        else:
            break
        gain = 1 - (new @ new) / (res @ res)
        F = F + size * step
        if gain < 1e-4:
            break
        res, J = residuals(F, data, R)
    return F


def centred(F):
    G = F - P_ROWS
    return G - G.mean(0)


def rms(A, B):
    return np.sqrt(max((A * B).sum(1).mean(), 0))


def read(F, noise, m, seed):
    """Gauge reading from m questions per probe."""
    R = np.random.default_rng(6).uniform(-1, 1, size=(20, n))
    fits, asked = [], 0
    for half in range(2):
        data, k = measure(F, noise, m // 2, R, np.random.default_rng([seed, half]))
        fits.append(centred(fit(data, R))); asked += k
    return rms(*fits), asked


def main(seeds=3):
    print("world:", f"random {WORLD[0]}" if WORLD else "slippery 4x4 grid")
    runs = {"new, exact": (0.0, 40), "new, noisy": (0.05, 40), "new, noisy, 10x": (0.05, 400)}
    models = [("the true world", P)] + [(k, train(*c, np.random.default_rng(sd))) for k, c in SETTINGS.items() for sd in range(seeds)]
    table, asked = [], {}
    for i, (name, F) in enumerate(models):
        rows = np.vstack([F[s][IDX[s]] for s in range(n)])
        line = [rms(centred(rows), centred(rows))]
        for key, (noise, m) in runs.items():
            x, asked[key] = read(F, noise, m, 1000 + i)
            line.append(x)
        pl = Planner(F, 0.05, 400, np.random.default_rng(5))
        old = centred(np.vstack(estimate(pl, np.random.default_rng(6))))
        line.append(rms(old, old)); asked["old, noisy"] = pl.asked
        table.append(line)
    cols = list(runs) + ["old, noisy"]
    print("questions per model: " + ", ".join(f"{c} {asked[c]:,}" for c in cols))
    print(f"{'model (mean over seeds)':28s} {'true':>7s}" + "".join(f"{c:>18s}" for c in cols))
    T = np.array(table)
    groups = [("the true world", T[:1])] + [(k, T[1 + i * seeds:1 + (i + 1) * seeds]) for i, k in enumerate(SETTINGS)]
    for k, g in groups:
        print(f"{k:28s} {g[:, 0].mean():7.3f}" + "".join(f"{x:18.3f}" for x in g[:, 1:].mean(0)))
    rk = lambda x: np.argsort(np.argsort(x))
    T = T[1:]
    for j, c in enumerate(cols):
        print(f"{c:18s} rank correlation {np.corrcoef(rk(T[:, 0]), rk(T[:, 1 + j]))[0, 1]:+.2f}; "
              f"typical miss {np.median(np.abs(T[:, 1 + j] - T[:, 0])):.3f}; worst {np.abs(T[:, 1 + j] - T[:, 0]).max():.3f}")


if __name__ == "__main__":
    main()
