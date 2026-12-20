"""Does a sure payment expose the errors that planning success misses? Run: python price_check.py [WORLD_SEED]

Same worlds, networks and planners as learned_check.py and planner_check.py (no argument: slippery 4x4 grid).
"""
import os
from multiprocessing import Pool
import numpy as np
import planner_check as C  # sets the world from the command line, also in worker processes
import learned_check as L
import price
from learned_check import P, A, n

SEEDS, NOISE, ATTEMPTS = 5, (0.0, 0.1, 0.3, 0.5, 0.8), (1_000, 10_000, 100_000)
TASKS = price.make_tasks(n)
REFS = price.references(P, TASKS)
spearman = lambda x, y: np.corrcoef(*(np.argsort(np.argsort(z)) for z in (x, y)))[0, 1]
tv = lambda F: 0.5 * np.abs(F - P).sum(2)


def attempts(F, count, rng):
    """Estimate the price loss without knowing P: (v - x)(v - y) / 2 for two real attempts x, y at each random task."""
    total = 0
    for r, T in TASKS:
        k = count // (2 * len(TASKS)) + 1
        policy = price.plan(F, r, T)
        s = rng.integers(n, size=k)
        x = np.stack([s, s])
        for a in policy[::-1]:
            x = (P[x, a[x]].cumsum(-1) > rng.random((2, k, 1))).argmax(-1)
        v = price.value(F, policy, r)[s]
        total += np.mean((v - r[x[0]]) * (v - r[x[1]])) / 2
    return total / len(TASKS)


def bound_ratio(F, count=20_000):
    """Largest (true error) / (bound from one-step tasks) over states and actions picked at least 1% of the time."""
    R = np.random.default_rng(5).random((count, n))
    worst = 0
    for s in range(n):
        q = R @ F[s].T
        a = q.argmax(1)
        v, w = q.max(1), (R @ P[s].T)[np.arange(count), a]
        loss, p = np.mean((v - w) ** 2) / 2, np.bincount(a, minlength=A) / count
        use = p > 0.01
        worst = max(worst, (tv(F)[s, use] / (3 * np.sqrt(3 * n * loss / p[use] ** 3))).max())
    return worst


def network(job):
    name, seed = job
    F = L.train(*L.SETTINGS[name], np.random.default_rng(seed))
    old = L.make_tasks(np.random.default_rng(123))
    return [tv(F).mean(), *price.measure(F, P, TASKS, REFS), L.wrong(F, old["deadline"]), L.wrong(F, old["now/later T=2"]),
            bound_ratio(F), *(attempts(F, c, np.random.default_rng([seed, c])) for c in ATTEMPTS)]


def planner(job):
    kind, level, seed = job
    F = (1 - level) * P + level / n
    tasks, zero, rng = [(r, T, np.zeros(n)) for r, T in TASKS], np.zeros(n), np.random.default_rng([seed, 99])
    policies = C.picks(F, tasks, kind, rng)
    honest = price.measure(F, P, TASKS, REFS, policies)
    if kind == "exact":
        raw = None
    elif kind == "sequences":
        raw = [C.sequence_values(F, r, T, zero)[-1].max((1, 2)) for r, T, _ in tasks]
    else:
        raw, sims = [], {}
        for i, (r, T, _) in enumerate(tasks):
            if i % 10 == 0:
                sims = {}
            if T not in sims:
                sims[T] = C.simulate(F, T, rng)
            raw.append((sims[T][2] @ r).max(1))
    return [*honest, price.measure(F, P, TASKS, REFS, policies, raw)[0]]


def check():
    rng = np.random.default_rng(0)
    z = (np.arange(200_000) + 0.5) / 200_000  # the split of lost reward, by brute force over payments
    for v, w, best in rng.random((20, 3)):
        w, best = min(w, best), max(w, best)
        lost = np.maximum(z, best).mean() - np.where(v > z, w, z).mean()
        assert abs(lost - (best ** 2 - w ** 2) / 2 - (v - w) ** 2 / 2) < 1e-4
    loss, worse, success = price.measure(P, P, TASKS, REFS)
    assert loss < 1e-20 and abs(worse) < 1e-12 and abs(success - 1) < 1e-9
    loss, worse, success = price.measure(0.5 * P + 0.5 / n, P, TASKS, REFS)
    assert loss > 1e-4 and abs(worse) < 1e-9 and abs(success - 1) < 1e-6  # blind spot of success, seen by the price
    F = L.softmax(np.log(P + 1e-3) + rng.normal(size=P.shape))
    exact = price.measure(F, P, TASKS, REFS)[0]
    got = [attempts(F, 20_000, np.random.default_rng(i)) for i in range(20)]
    assert abs(np.mean(got) - exact) < 4 * np.std(got) / np.sqrt(20)


def main():
    check()
    jobs = [(name, s) for name in L.SETTINGS for s in range(SEEDS)]
    plans = [(k, x, s) for k in C.PLANNERS for x in NOISE for s in range(SEEDS if k == "sampled" else 1)]
    with Pool(min(6, os.cpu_count())) as pool:
        assert all(pool.map(C.same_world, [P] * 12, chunksize=1))
        res = np.array(pool.map(network, jobs, chunksize=1))
        other = np.array(pool.map(planner, plans, chunksize=1))
    print("Losses are in units of 0.001; mean +- standard deviation over seeds")
    print(f"{'network':26s}{'error':>7s}{'price loss':>18s}{'plan loss':>18s}{'success %':>16s}{'wrong deadline %':>18s}{'wrong now/later %':>18s}")
    cell = lambda x, k, d: f"{k * x.mean():.{d}f} +- {k * x.std():.{d}f}"
    for name in L.SETTINGS:
        z = res[[j[0] == name for j in jobs]]
        print(f"{name:26s}{z[:, 0].mean():7.3f}{cell(z[:, 1], 1e3, 3):>18s}{cell(z[:, 2], 1e3, 3):>18s}{cell(z[:, 3], 100, 1):>16s}"
              f"{cell(z[:, 4], 100, 1):>18s}{cell(z[:, 5], 100, 1):>18s}")
    e = res[:, 0]
    print(f"rank correlation with one-step error, 40 networks: price loss {spearman(e, res[:, 1]):.2f}, success {spearman(e, -res[:, 3]):.2f}, "
          f"wrong deadline {spearman(e, res[:, 4]):.2f}, wrong now/later {spearman(e, res[:, 5]):.2f}, "
          f"total loss {spearman(e, res[:, 1] + res[:, 2]):.2f}")
    print("same for the price loss estimated from real attempts: "
          + ", ".join(f"{2 * len(TASKS) * (c // (2 * len(TASKS)) + 1):,}: {spearman(e, res[:, 7 + i]):.2f}" for i, c in enumerate(ATTEMPTS)))
    print(f"largest error / bound at T = 1: {res[:, 6].max():.3f}")
    assert res[:, 6].max() <= 1
    print(f"\n{'planner':12s}{'noise':>6s}{'success %':>16s}{'price loss':>18s}{'with raw score':>18s}")
    for k in C.PLANNERS:
        for x in NOISE:
            z = other[[j[:2] == (k, x) for j in plans]]
            print(f"{k:12s}{x:6.1f}{cell(z[:, 2], 100, 1):>16s}{cell(z[:, 0], 1e3, 3):>18s}{cell(z[:, 3], 1e3, 3):>18s}")


if __name__ == "__main__":
    main()
