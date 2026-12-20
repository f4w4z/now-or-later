"""World models that learn their own latent states from noisy images. Run: python latent_check.py [SEEDS]

World: 5x5 grid, 4 moves, 20% chance of a random move. The model sees only 10x10 images: a blob with random
position jitter and brightness, plus pixel noise. Model: encoder network -> one categorical latent with K classes,
latent transition table, decoder image per class, trained on the evidence lower bound (summed exactly over latents).
Uniform mixing: each transition row is (1 - mix) * softmax + mix / K, as DreamerV3 does with mix = 0.01.
The planner works only in latent space. The examiner turns rewards on true states into rewards on latents, using
held-out labelled images. Tasks come from learned_check.py. Results go to latent_check.json.

Limit: one categorical latent, no recurrence, small images; use a real Dreamer before claiming it at scale.
"""
import os
for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json
import sys
from multiprocessing import Pool
import numpy as np
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
import learned_check as L
import price
from worlds import grid

N, PIX, K, HIDDEN, VAR = 5, 10, 50, 128, 0.15
P0 = grid(N)
P = 0.8 * P0 + 0.2 * P0.mean(1, keepdims=True)
n, A = P.shape[:2]
L.P, L.n, L.A = P, n, A
PRICED = price.make_tasks(n, count=100)
REFS = price.references(P, PRICED)
SETTINGS = [(50_000, 0.0), (50_000, 0.01), (50_000, 0.1), (50_000, 0.3), (50_000, 0.5), (2_000, 0.0)]


def render(s, rng):
    xy = np.stack([s // N, s % N], 1) * 2 + 0.5 + rng.uniform(-0.4, 0.4, (len(s), 2))
    g = np.exp(-(np.arange(PIX) - xy[..., None]) ** 2 / 1.2)
    img = g[:, 0, :, None] * g[:, 1, None, :] * rng.uniform(0.7, 1.3, len(s))[:, None, None]
    return (img.reshape(len(s), -1) + 0.2 * rng.normal(size=(len(s), PIX ** 2))).astype(np.float32)


def encode(w, o):
    h = np.tanh(o @ w[0] + w[1])
    return h, L.softmax(h @ w[2] + w[3])


def table(w, mix):
    return (1 - mix) * L.softmax(w[5]) + mix / K


def loss_grad(w, o, a, o2, mix):
    """Negative evidence lower bound per transition, and its gradient. w = encoder (4), decoder, transition logits."""
    B, x = len(o), np.concatenate([o, o2])
    h, q = encode(w, x)
    q1, q2 = q[:B], q[B:]
    soft, T = L.softmax(w[5]), table(w, mix)
    logT = np.log(T + 1e-12)
    sq = (x ** 2).sum(1)[:, None] - 2 * x @ w[4].T + (w[4] ** 2).sum(1)
    logq = np.log(q + 1e-12)
    dq = sq / (2 * VAR) + logq                             # d loss / d q, up to a constant per row
    loss = (q * dq).sum()
    count = np.zeros_like(T)                               # expected transition counts, indexed [latent, action]
    for c in range(A):
        i = np.flatnonzero(a == c)
        count[:, c] = q1[i].T @ q2[i]
        dq[i] -= q2[i] @ logT[:, c].T
        dq[B + i] -= q1[i] @ logT[:, c]
    loss -= (count * logT).sum()
    dlog = q * (dq - (q * dq).sum(1, keepdims=True))
    dh = (dlog @ w[2].T) * (1 - h * h)
    dT = -count / (T + 1e-12) * (1 - mix)
    grads = [x.T @ dh, dh.sum(0), h.T @ dlog, dlog.sum(0),
             (q.sum(0)[:, None] * w[4] - q.T @ x) / VAR, soft * (dT - (soft * dT).sum(-1, keepdims=True))]
    return loss / B, [g / B for g in grads]


def init(rng, images):
    return [rng.normal(size=(PIX ** 2, HIDDEN)) / PIX, np.zeros(HIDDEN), rng.normal(size=(HIDDEN, K)) * 0.1, np.zeros(K),
            images[rng.choice(len(images), K, replace=False)].astype(float), rng.normal(size=(K, A, K)) * 0.01]


def train(samples, mix, rng, steps=8000, batch=256):
    s, a, s2 = L.draw(samples, rng)
    o, o2 = render(s, rng), render(s2, rng)
    w = init(rng, o)
    m, v = [0 * p for p in w], [0 * p for p in w]
    for t in range(1, steps + 1):
        i = rng.integers(samples, size=batch)
        _, grads = loss_grad(w, o[i], a[i], o2[i], mix)
        lr = 1e-2 * (1 - t / steps) + 1e-5
        for j, g in enumerate(grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            w[j] -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    return w


def choices(q, T, read, task):
    """First action for each image; everything after the encoder happens in latent space."""
    r, steps, r1 = task
    V = read @ r
    for _ in range(steps - 1):
        V = (T @ V).max(1)
    return (q @ (T @ (V + read @ r1))).argmax(1)


def score(q, s, T, read, tasks):
    out = []
    for task in tasks:
        true = L.q_first(P, *task)[s]
        gap = np.ptp(true, axis=1)
        lost = true.max(1) - true[np.arange(len(s)), choices(q, T, read, task)]
        out.append((lost / np.maximum(gap, 1e-12) > 0.05)[gap > 1e-9].mean())
    return np.mean(out)


def priced(q, s, T, read):
    """price.measure for a planner that sees a fresh image at every step and plans in latent space."""
    rows, at = [], np.arange(len(s))
    for (r, steps), ref in zip(PRICED, REFS):
        V, W = read @ r, r
        for _ in range(steps):
            Q = T @ V
            z = q @ Q
            a = z.argmax(1)
            w = P[s, a] @ W                                # true value from each image
            W = np.array([w[s == x].mean() for x in range(n)])
            V = Q.max(1)
        rows.append(price.summary(z[at, a], w, ref[0][s], ref[1][s]))
    return np.mean(rows, 0) * (1000, 1000, 1)


def run(job):
    (samples, mix), seed = job
    rng = np.random.default_rng(seed)
    tasks = L.make_tasks(np.random.default_rng(123), count=100)
    w = train(samples, mix, rng)
    T = table(w, mix)
    s_fit, s = np.repeat(np.arange(n), 200), np.repeat(np.arange(n), 10)
    q_fit = encode(w, render(s_fit, rng))[1]
    mass = np.array([q_fit[s_fit == x].sum(0) for x in range(n)]).T + 1e-6
    read = mass / mass.sum(1, keepdims=True)               # chance of each true state given the latent
    by_state = np.array([q_fit[s_fit == x].mean(0) for x in range(n)])
    in_states = lambda T: np.einsum("sz,zay,yx->sax", by_state, T, read)
    error = lambda T: 0.5 * np.abs(in_states(T) - P).sum(2).mean()
    q = encode(w, render(s, rng))[1]
    noisy = 0.5 * T + 0.5 / K                              # extra noise after training
    changed = {t: np.mean([(choices(q, T, read, x) != choices(q, noisy, read, x)).mean() for x in v]) for t, v in tasks.items()}
    keys = ("price loss", "plan loss", "success")
    return {**dict(zip(keys, priced(q, s, T, read))), **dict(zip([k + " noisy" for k in keys], priced(q, s, noisy, read))),
            "samples": samples, "mix": mix, "seed": seed, "error": error(T), "error_noisy": error(noisy),
            "used": int((q_fit.mean(0) > 0.002).sum()), "state_known": (read[q_fit.argmax(1)].argmax(1) == s_fit).mean(),
            "fog": L.fog_fit(in_states(T))[1], **{t: score(q, s, T, read, v) for t, v in tasks.items()},
            **{"changed " + t: c for t, c in changed.items()}}


def check_gradient():
    rng = np.random.default_rng(0)
    s, a, s2 = L.draw(60, rng)
    o, o2 = render(s, rng).astype(float), render(s2, rng).astype(float)
    w = init(rng, o)
    for mix in (0.0, 0.3):
        _, grads = loss_grad(w, o, a, o2, mix)
        for p, g in zip(w, grads):
            d = rng.normal(size=p.shape); d /= np.linalg.norm(d)
            p += 1e-5 * d; up = loss_grad(w, o, a, o2, mix)[0]
            p -= 2e-5 * d; down = loss_grad(w, o, a, o2, mix)[0]
            p += 1e-5 * d
            assert abs((up - down) / 2e-5 - (g * d).sum()) < 1e-5 * (1 + abs((g * d).sum())), (mix, p.shape)


def main():
    check_gradient()
    with Pool(min(6, os.cpu_count())) as pool:
        res = pool.map(run, [(c, seed) for c in SETTINGS for seed in range(SEEDS)], chunksize=1)
    json.dump(res, open("latent_check.json", "w"), indent=1, default=float)
    cols = [k for k in res[0] if k not in ("samples", "mix", "seed")]
    for c in SETTINGS:
        rows = np.array([[r[k] for k in cols] for r in res if (r["samples"], r["mix"]) == c])
        print(f"samples {c[0]}, mix {c[1]}: " + ", ".join(f"{k} {m:.3f}+-{d:.3f}" for k, m, d in zip(cols, rows.mean(0), rows.std(0))))
    for r in res:
        r["failure"] = 1 - r["success"]
    rank = lambda x: np.argsort(np.argsort(x))
    print("rank correlation with one-step error: " + ", ".join(
        f"{t} {np.corrcoef(rank([r['error'] for r in res]), rank([r[t] for r in res]))[0, 1]:+.2f}"
        for t in ("price loss", "plan loss", "failure", *L.make_tasks(np.random.default_rng(0), 1))))
    assert all(r["changed deadline"] < 1e-3 and r["changed goal"] < 1e-3 for r in res)  # exact up to rounding ties


if __name__ == "__main__":
    main()
