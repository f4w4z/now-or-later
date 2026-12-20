"""Larger trained-model test: 400 states, four rooms, even or uneven data. Run: python big_check.py [SEEDS]

World: 20x20 grid, thin walls with one door each, 4 moves, 20% chance of a random move.
Input: row, column and action (one-hot), so the network can generalize to places it has not seen.
Uneven data: an agent starts in the top-left room and heads for the bottom-right corner, 30% random actions.
Tasks, scoring and training code come from learned_check.py. Results go to big_check.json.

Limit: states are observed directly; use pixels or latents before claiming it for Dreamer-style models.
"""
import os
for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json
import sys
from collections import deque
from multiprocessing import Pool
import numpy as np
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
import learned_check as L
import price

N, SAMPLES, STEPS, HIDDEN = 20, 200_000, 10_000, 128

EXTRA = ("price loss", "plan loss", "failure")  # losses in units of 0.001, see price.py


def build():
    move = np.zeros((N * N, 4), int)
    for r in range(N):
        for c in range(N):
            for a, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                r2, c2 = min(max(r + dr, 0), N - 1), min(max(c + dc, 0), N - 1)
                wall = ({r, r2} == {9, 10} and c not in (4, 15)) or ({c, c2} == {9, 10} and r not in (4, 15))
                move[r * N + c, a] = r * N + c if wall else r2 * N + c2
    P0 = np.eye(N * N)[move]
    X = np.zeros((N * N, 4, 2 * N + 4))
    for s in range(N * N):
        for a in range(4):
            X[s, a, [s // N, N + s % N, 2 * N + a]] = 1
    return move, 0.8 * P0 + 0.2 * P0.mean(1, keepdims=True), X


MOVE, P, X = build()
L.P, L.XIN, L.n, L.A = P, X, N * N, 4
PRICED = price.make_tasks(N * N, count=50)
REFS = price.references(P, PRICED)


def to_goal(g):
    """Shortest-path action to g from every state."""
    dist = np.full(N * N, -1); dist[g] = 0
    queue = deque([g])
    while queue:
        x = queue.popleft()
        for s in np.flatnonzero((MOVE == x).any(1)):
            if dist[s] < 0:
                dist[s] = dist[x] + 1
                queue.append(s)
    assert (dist >= 0).all()
    return dist[MOVE].argmin(1)


def collect(kind, samples, rng):
    noisy = lambda s, a: np.where(rng.random(len(s)) < 0.2, MOVE[s, rng.integers(4, size=len(s))], MOVE[s, a])
    if kind == "even":
        s, a = rng.integers(N * N, size=samples), rng.integers(4, size=samples)
        return s, a, noisy(s, a)
    policy, length, out = to_goal(N * N - 1), 50, []
    s = rng.integers(10, size=samples // length) * N + rng.integers(10, size=samples // length)
    for _ in range(length):
        a = np.where(rng.random(len(s)) < 0.3, rng.integers(4, size=len(s)), policy[s])
        y = noisy(s, a)
        out.append((s, a, y)); s = y
    return tuple(np.concatenate(z) for z in zip(*out))


SETTINGS = [(kind, samples, smooth) for kind in ("even", "uneven")
            for samples, smooth in ((SAMPLES, 0.0), (SAMPLES, 0.1), (SAMPLES, 0.3), (SAMPLES, 0.5), (SAMPLES // 10, 0.0))]


def rest(F):
    """Error left after removing the best-fitting uniform noise k P + w. Deadline choices of F are exactly
    those of P + (F - k P - w) / k (uniform-noise theorem), so this is the error deadline tasks can see."""
    k, _ = L.fog_fit(F)
    R = (F - F.mean((0, 1)) - k * (P - P.mean((0, 1)))) / k
    return 0.5 * np.abs(R).sum(2).mean(), P + R


def with_split(tasks):
    return {**tasks, **{f"deadline T={T}": [x for x in tasks["deadline"] if x[1] == T] for T in (2, 4, 8)}}


def run(job):
    (kind, samples, smooth), seed = job
    tasks = with_split(L.make_tasks(np.random.default_rng(123)))
    rng = np.random.default_rng(seed)
    s, a, y = collect(kind, samples, rng)
    seen = np.bincount(s * 4 + a, minlength=N * N * 4).reshape(N * N, 4)
    F = L.train(samples, STEPS, smooth, 0.0, rng, hidden=HIDDEN, data=(s, a, y))
    tv = 0.5 * np.abs(F - P).sum(2)
    k, share = L.fog_fit(F)
    left, cleaned = rest(F)
    scores = {t: L.wrong(F, v) for t, v in tasks.items()}
    assert abs(L.wrong(cleaned, tasks["deadline"]) - scores["deadline"]) < 1e-3  # same choices, up to rounding
    loss, worse, success = price.measure(F, P, PRICED, REFS)
    return {"data": kind, "samples": samples, "smooth": smooth, "seed": seed, "error": tv.mean(),
            "error_on_data": (tv * seen).sum() / seen.sum(), "unseen": (seen == 0).mean(), "k": k, "fog": share, "rest": left, "price loss": 1000 * loss, "plan loss": 1000 * worse, "failure": 1 - success, **scores}


def main():
    tasks = with_split(L.make_tasks(np.random.default_rng(123)))
    assert np.allclose(P.sum(2), 1) and all(L.wrong(P, t) == 0 for t in tasks.values())
    fog = 0.5 * P + 0.5 / (N * N)
    assert L.wrong(fog, tasks["deadline"]) == 0 and L.wrong(fog, tasks["now/later T=2"]) > 0
    s, a, y = collect("even", 400_000, np.random.default_rng(0))
    count = np.zeros_like(P); np.add.at(count, (s, a, y), 1)
    assert np.abs(count.sum((0, 1)) / 400_000 - P.mean((0, 1))).max() < 1e-3  # sampler matches P
    with Pool(min(6, os.cpu_count())) as pool:
        res = pool.map(run, [(c, seed) for c in SETTINGS for seed in range(SEEDS)], chunksize=1)
    json.dump(res, open("big_check.json", "w"), indent=1, default=float)
    cols = ["error", "error_on_data", "unseen", "fog", "rest", *EXTRA, *tasks]
    print(f"{'data':8s}{'samples':>8s}{'smooth':>7s}" + "".join(f"{c:>18s}" for c in cols))
    for c in SETTINGS:
        rows = np.array([[r[x] for x in cols] for r in res if (r["data"], r["samples"], r["smooth"]) == c])
        print(f"{c[0]:8s}{c[1]:8d}{c[2]:7.1f}" + "".join(f"{f'{m:.3f} +- {d:.3f}':>18s}" for m, d in zip(rows.mean(0), rows.std(0))))
    rank = lambda x: np.argsort(np.argsort(x))
    for target in ("error", "rest"):
        for kind in ("even", "uneven", None):
            sub = [r for r in res if kind in (None, r["data"])]
            print(f"rank correlation with {target} ({kind or 'all'}, {len(sub)} models): " + ", ".join(
                f"{t} {np.corrcoef(rank([r[target] for r in sub]), rank([r[t] for r in sub]))[0, 1]:+.2f}" for t in (*EXTRA, *tasks)))


if __name__ == "__main__":
    main()
