"""Do trained world models fail the way the theory says? (CPU, numpy only)

World: 4x4 grid, 4 moves, 20% chance of a random move; or a random 16-state world:
    python learned_check.py SEEDS [WORLD_SEED]
Data: uniformly random (state, action) pairs.
Model: one-hidden-layer softmax network predicting the next state, trained with Adam.
Every model gets the same tasks, fixed in advance. Score = share of first-step choices that cost more
than 5% of the gap between the best and worst action in the true world.

Limit: tabular states and full data coverage; use pixels or latents before claiming it for Dreamer-style models.
"""
import sys
import numpy as np
from worlds import grid, random_world

N = 4
P0 = grid(N)
P = 0.8 * P0 + 0.2 * P0.mean(1, keepdims=True)
if len(sys.argv) > 2:
    P = random_world(16, 4, np.random.default_rng(int(sys.argv[2])))
n, A = P.shape[:2]
XIN = np.zeros((n, A, n + A))
for s in range(n):
    for a in range(A):
        XIN[s, a, s] = XIN[s, a, n + a] = 1


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def draw(samples, rng):
    s, a = rng.integers(n, size=samples), rng.integers(A, size=samples)
    return s, a, (P[s, a].cumsum(1) > rng.random((samples, 1))).argmax(1)


def train(samples, steps, smooth, decay, rng, hidden=64, batch=256, data=None):
    s, a, y = data if data is not None else draw(samples, rng)
    samples, X, eye = len(s), XIN[s, a], np.eye(n)
    w = [rng.normal(size=(XIN.shape[2], hidden)) / np.sqrt(2), np.zeros(hidden), rng.normal(size=(hidden, n)) * 0.01, np.zeros(n)]
    m, v = [0 * p for p in w], [0 * p for p in w]
    for t in range(1, steps + 1):
        i = rng.integers(samples, size=batch)
        h = np.tanh(X[i] @ w[0] + w[1])
        d = (softmax(h @ w[2] + w[3]) - (1 - smooth) * eye[y[i]] - smooth / n) / batch
        dh = (d @ w[2].T) * (1 - h * h)
        grads = [X[i].T @ dh, dh.sum(0), h.T @ d, d.sum(0)]
        lr = 3e-3 * (1 - t / steps) + 1e-5
        for j, g in enumerate(grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            w[j] -= lr * (m[j] / (1 - 0.9 ** t) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8) + decay * w[j])
    return softmax(np.tanh(XIN @ w[0] + w[1]) @ w[2] + w[3])


def q_first(M, r, T, r1):
    V = r
    for _ in range(T - 1):
        V = (M @ V).max(1)
    return M @ (V + r1) if T > 1 else M @ V


def wrong(F, tasks):
    out = []
    for r, T, r1 in tasks:
        q, pick = q_first(P, r, T, r1), q_first(F, r, T, r1).argmax(1)
        gap = np.ptp(q, axis=1)
        out.append(((q.max(1) - q[np.arange(n), pick]) / np.maximum(gap, 1e-12) > 0.05)[gap > 1e-9].mean())
    return np.mean(out)


def make_tasks(rng, count=200):
    zero = np.zeros(n)
    goals = [(np.eye(n)[g], T, zero) for g in range(n) for T in (2, 4, 8)]
    deadline = [(rng.normal(size=n), T, zero) for T in (2, 4, 8) for _ in range(count)]
    later = {T: [(rng.normal(size=n), T, rng.normal(size=n) * 10 ** rng.uniform(-1.5, 0)) for _ in range(count)]
             for T in (2, 4, 8)}
    return {"goal": goals, "deadline": deadline, "now/later T=2": later[2], "T=4": later[4], "T=8": later[8]}


def fog_fit(F):
    """Best k, w in F ~ k P + w; returns k and the share of squared error that such fog explains."""
    Pc, Fc = P - P.mean((0, 1)), F - F.mean((0, 1))
    k = (Pc * Fc).sum() / (Pc ** 2).sum()
    return k, 1 - ((Fc - k * Pc) ** 2).sum() / ((F - P) ** 2).sum()


def close_calls(F, eta, rng, count=40):
    """Share of two-step questions answered wrongly when the truth is eta away from a tie."""
    bad = total = 0
    for s in range(n):
        idx = np.sort(np.unique(P[s].round(12), axis=0, return_index=True)[1])
        rows = P[s][idx]
        for _ in range(count):
            a, b = rng.choice(len(idx), 2, replace=False)
            D = rows[a] - rows[b]
            want = np.full(len(idx), -1.0); want[[a, b]] = 0
            q = np.linalg.lstsq(rows, want, rcond=None)[0]
            r = rng.uniform(-1, 1, n)
            VP, VF = (P @ r).max(1), (F @ r).max(1)
            for sg, right in ((1, a), (-1, b)):
                r1 = q - VP + sg * eta * D / np.linalg.norm(D)
                bad += (F[s][idx] @ (r1 + VF)).argmax() != right
                total += 1
    return bad / total


SETTINGS = {  # name: (samples, steps, label smoothing, weight decay)
    "plain, 50k samples": (50_000, 6000, 0.0, 0.0),
    "plain, 5k samples": (5_000, 6000, 0.0, 0.0),
    "plain, 1k samples": (1_000, 6000, 0.0, 0.0),
    "undertrained, 50k": (50_000, 300, 0.0, 0.0),
    "weight decay, 50k": (50_000, 6000, 0.0, 0.1),
    "label smoothing 0.1, 50k": (50_000, 6000, 0.1, 0.0),
    "label smoothing 0.3, 50k": (50_000, 6000, 0.3, 0.0),
    "label smoothing 0.5, 50k": (50_000, 6000, 0.5, 0.0),
}


def main(seeds=5):
    tasks = make_tasks(np.random.default_rng(123))
    assert all(wrong(P, t) == 0 for t in tasks.values())
    fog = 0.5 * P + 0.5 / n
    assert wrong(fog, tasks["deadline"]) == 0 and wrong(fog, tasks["now/later T=2"]) > 0
    print("Wrong first choices, % (mean over seeds; +- is the standard deviation)")
    print(f"{'model':26s} {'error':>6s} {'k':>5s} {'fog%':>5s} " + "".join(f"{t:>15s}" for t in tasks))
    etas = (0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001)
    curves, every = {}, []
    for name, cfg in SETTINGS.items():
        rows, cur = [], []
        for seed in range(seeds):
            F = train(*cfg, np.random.default_rng(seed))
            k, share = fog_fit(F)
            row = [0.5 * np.abs(F - P).sum(2).mean(), k, 100 * share] + [100 * wrong(F, t) for t in tasks.values()]
            rows.append(row)
            cur.append([100 * close_calls(F, e, np.random.default_rng(7)) for e in etas])
        every += rows
        mu, sd = np.mean(rows, 0), np.std(rows, 0)
        curves[name] = np.mean(cur, 0)
        print(f"{name:26s} {mu[0]:6.3f} {mu[1]:5.2f} {mu[2]:5.0f} "
              + "".join(f"{f'{x:.1f} +- {y:.1f}':>15s}" for x, y in zip(mu[3:], sd[3:])), flush=True)
    E = np.array(every)
    rank = lambda x: np.argsort(np.argsort(x))
    print("rank correlation with one-step error over all models: "
          + ", ".join(f"{t} {np.corrcoef(rank(E[:, 0]), rank(E[:, 3 + i]))[0, 1]:+.2f}" for i, t in enumerate(tasks)))
    print("\nWrong answers on close calls, %, by distance from a tie")
    print(f"{'model':26s}" + "".join(f"{e:>8g}" for e in etas))
    for name, c in curves.items():
        print(f"{name:26s}" + "".join(f"{x:8.1f}" for x in c))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
