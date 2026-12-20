"""Does the blind spot survive planners that do not plan exactly? (CPU, numpy only)

    python planner_check.py [WORLD_SEED]      (no argument: slippery 4x4 grid)
Same worlds, networks, tasks and 5% rule as learned_check.py. Three planners, all replanning at every step:
  exact      re-decides at every step inside its model
  sequences  picks the best fixed action sequence, using its exact expected reward in the model
  sampled    picks the best of 256 random sequences, each scored by 20 simulated rollouts in the model
Success = reward earned in the true world, rescaled so that 0 is random behaviour and 1 is optimal.

Limit: small tabular worlds and plain random sampling; test a tuned sampler such as CEM before claiming more.
"""
import os
for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
from multiprocessing import Pool
import numpy as np
WORLD = os.environ.setdefault("PLANNER_WORLD", " ".join(sys.argv[1:]))  # worker processes read it from here
sys.argv = [sys.argv[0], "1"] + WORLD.split()  # learned_check picks its world from argv
import learned_check as L
from learned_check import P, A, n

SEQS, ROLLOUTS, SEEDS = 256, 20, 5
PLANNERS = ("exact", "sequences", "sampled")
KINDS = ("deadline", "now/later T=2", "T=4")


def exact_q(M, r, T, r1):
    return [L.q_first(M, r, t, np.zeros(n)) for t in range(1, T)] + [L.q_first(M, r, T, r1)]


def sequence_values(M, r, T, r1):
    """[state, first action, rest of the sequence] -> expected reward, for 1..T steps left."""
    out, tail = [], r[:, None]
    for t in range(1, T + 1):
        q = M @ (tail + r1[:, None] if t == T and T > 1 else tail)
        out.append(q)
        tail = q.reshape(n, -1)
    return out


def simulate(M, T, rng):
    """First actions, and how often each sequence's rollouts are in each state at step 1 and at step T."""
    cdf = M.cumsum(2); cdf[:, :, -1] = 1
    acts = rng.integers(A, size=(n, SEQS, T))
    x = np.repeat(np.arange(n), SEQS * ROLLOUTS).reshape(n, SEQS, ROLLOUTS)
    share = lambda x: np.eye(n)[x].mean(2)
    for t in range(T):
        x = (cdf[x, acts[:, :, t, None]] > rng.random(x.shape + (1,))).argmax(-1)
        if t == 0:
            one = share(x)
    return acts[:, :, 0], one, share(x)


def picks(M, tasks, planner, rng):
    """For each task: the action chosen in every state, with 1..T steps left."""
    out, sims = [], {}
    for i, (r, T, r1) in enumerate(tasks):
        if planner == "sampled":
            if i % 10 == 0:
                sims = {}  # fresh rollouts for every tenth task
            policy = []
            for t in range(1, T + 1):
                if t not in sims:
                    sims[t] = simulate(M, t, rng)
                first, one, last = sims[t]
                score = last @ r + (one @ r1 if t == T and T > 1 else 0)
                policy.append(first[np.arange(n), score.argmax(1)])
        elif planner == "exact":
            policy = [q.argmax(1) for q in exact_q(M, r, T, r1)]
        else:
            policy = [q.max(2).argmax(1) for q in sequence_values(M, r, T, r1)]
        out.append(policy)
    return out


def grade(tasks, policies):
    """Share of wrong first choices, and success, both averaged over states and tasks."""
    wrong, success = [], []
    for (r, T, r1), policy in zip(tasks, policies):
        q = exact_q(P, r, T, r1)[-1]
        gap = np.ptp(q, axis=1)
        lost = q.max(1) - q[np.arange(n), policy[-1]]
        wrong.append((lost / np.maximum(gap, 1e-12) > 0.05)[gap > 1e-9].mean())
        V = R = r
        for t in range(1, T + 1):
            extra = r1 if t == T and T > 1 else 0
            V, R = P[np.arange(n), policy[t - 1]] @ (V + extra), P.mean(1) @ (R + extra)
        success.append((V.mean() - R.mean()) / (q.max(1).mean() - R.mean()))
    return 100 * np.mean(wrong), 100 * np.mean(success)


def run(job):
    kind, level, seed = job
    tasks = L.make_tasks(np.random.default_rng(123))
    if kind == "noise":
        F = (1 - level) * P + level / n
    else:
        F = L.train(50_000, 6000, level, 0.0, np.random.default_rng(seed))
    res = [grade(tasks[k], picks(F, tasks[k], p, np.random.default_rng([seed, 99]))) for p in PLANNERS for k in KINDS]
    return 0.5 * np.abs(F - P).sum(2).mean(), np.array(res).reshape(len(PLANNERS), len(KINDS), 2)


def same_world(Q):
    return np.array_equal(P, Q)


def check():
    rng = np.random.default_rng(0)
    r, r1, zero = rng.normal(size=n), rng.normal(size=n), np.zeros(n)
    for T in (1, 2, 3):  # sequence values against direct matrix products
        q = sequence_values(P, r, T, r1 if T > 1 else zero)[-1]
        for _ in range(20):
            s, seq = rng.integers(n), rng.integers(A, size=T)
            d = P[s, seq[0]]
            want = d @ r1 if T > 1 else 0
            for a in seq[1:]:
                d = d @ P[:, a]
            assert abs(q[s, seq[0]].reshape((A,) * (T - 1))[tuple(seq[1:])] - want - d @ r) < 1e-12
    _, one, last = simulate(P, 3, rng)
    assert np.allclose(one.sum(2), 1) and np.allclose(last.sum(2), 1)
    tasks = L.make_tasks(np.random.default_rng(123))
    for k in KINDS:
        w, s = grade(tasks[k], picks(P, tasks[k], "exact", rng))
        assert w == 0 and abs(s - 100) < 1e-6


def main():
    check()
    jobs = [("noise", x, s) for x in (0.0, 0.1, 0.3, 0.5, 0.8) for s in range(SEEDS)]
    jobs += [("smoothing", x, s) for x in (0.0, 0.1, 0.3, 0.5) for s in range(SEEDS)]
    with Pool(min(6, os.cpu_count())) as pool:
        assert all(pool.map(same_world, [P] * 12, chunksize=1))
        res = pool.map(run, jobs, chunksize=1)
    for m, title in enumerate(("Wrong first choices, %", "Success in the true world, %")):
        print(f"{title} (mean +- standard deviation over {SEEDS} seeds)")
        print(f"{'model':16s}{'error':>6s} " + "".join(f"{p + ' ' + k.split()[-1]:>20s}" for p in PLANNERS for k in KINDS))
        for kind, level in dict.fromkeys(j[:2] for j in jobs):
            got = [x for j, x in zip(jobs, res) if j[:2] == (kind, level)]
            z = np.array([g[1][:, :, m].ravel() for g in got])
            print(f"{kind + ' ' + str(level):16s}{np.mean([g[0] for g in got]):6.3f} "
                  + "".join(f"{f'{a:.1f} +- {b:.1f}':>20s}" for a, b in zip(z.mean(0), z.std(0))))
    noise = [x[1] for j, x in zip(jobs, res) if j[0] == "noise"]
    assert all(x[0, 0, 0] == 0 for x in noise)  # Theorem 2: the exact planner's deadline choices do not change


if __name__ == "__main__":
    main()
