"""Worlds shared by the experiments: P[s, a, x] = probability of state x after action a in state s."""
import numpy as np

G = 0.95  # discount


def grid(n):
    P = np.zeros((n * n, 4, n * n))
    for i in range(n):
        for j in range(n):
            for a, (di, dj) in enumerate([(0, 1), (0, -1), (1, 0), (-1, 0)]):
                x, y = min(max(i + di, 0), n - 1), min(max(j + dj, 0), n - 1)
                P[i * n + j, a, x * n + y] = 1
    return P


def random_world(S, A, rng):
    return rng.dirichlet(np.full(S, 0.3), size=(S, A))
