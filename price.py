"""Sure-payment tasks: before each task the planner may take a payment z, uniform on [0, 1], and walk away.

It plays when its promise v is above z, and then earns w on average. With rewards in [0, 1], averaging over z gives
    reward lost against an ideal planner = (best^2 - w^2) / 2  (a worse plan)  +  (v - w)^2 / 2  (a wrong promise).
The second part is the price loss. A policy is a list of actions per state, for 1..T steps left.
"""
import numpy as np

HORIZONS = (1, 2, 4, 8)


def make_tasks(n, count=200, seed=321):
    rng = np.random.default_rng(seed)
    return [(rng.random(n), T) for T in HORIZONS for _ in range(count)]


def plan(M, r, T):
    policy, V = [], r
    for _ in range(T):
        q = M @ V
        policy.append(q.argmax(1)); V = q.max(1)
    return policy


def value(M, policy, r):
    for a in policy:
        r = M[np.arange(len(r)), a] @ r
    return r


def summary(v, w, best, chance):
    """Price loss, plan loss, and ordinary success (0 = random actions, 1 = optimal) for one task."""
    return np.mean((v - w) ** 2) / 2, np.mean(best ** 2 - w ** 2) / 2, (w.mean() - chance.mean()) / (best.mean() - chance.mean())


def references(P, tasks):
    """Value of optimal and of random behaviour in the true world, per task."""
    out = []
    for r, T in tasks:
        chance = r
        for _ in range(T):
            chance = P.mean(1) @ chance
        out.append((value(P, plan(P, r, T), r), chance))
    return out


def measure(F, P, tasks, refs, policies=None, promises=None):
    rows = []
    for i, (r, T) in enumerate(tasks):
        policy = policies[i] if policies else plan(F, r, T)
        v = promises[i] if promises else value(F, policy, r)
        rows.append(summary(v, value(P, policy, r), *refs[i]))
    return np.mean(rows, 0)
