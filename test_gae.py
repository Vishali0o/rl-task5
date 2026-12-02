"""Torch-free checks for ppo_scratch.build_next_values / compute_gae.  Run: python test_gae.py"""
import numpy as np
from ppo_scratch import build_next_values, compute_gae


def brute_force_adv(rewards, values, next_values, dones, gamma, lam):
    T, N = rewards.shape
    adv = np.zeros_like(rewards)
    for n in range(N):
        for t in range(T):
            a, coef = 0.0, 1.0
            for k in range(t, T):
                delta = rewards[k, n] + gamma * next_values[k, n] - values[k, n]
                a += coef * delta
                if dones[k, n]:
                    break
                coef *= gamma * lam
            adv[t, n] = a
    return adv


rng = np.random.default_rng(0)
T, N, g, l = 50, 3, 0.99, 0.95
rew = rng.normal(size=(T, N)).astype(np.float32)
val = rng.normal(size=(T, N)).astype(np.float32)
last = rng.normal(size=N).astype(np.float32)
term = rng.random((T, N)) < 0.05
trunc = (rng.random((T, N)) < 0.05) & ~term
boot = np.where(trunc, rng.normal(size=(T, N)), 0).astype(np.float32)

nv = build_next_values(val, last, term, trunc, boot)
# next-value rules
for t in range(T):
    for n in range(N):
        exp = 0.0 if term[t, n] else boot[t, n] if trunc[t, n] else (val[t + 1, n] if t < T - 1 else last[n])
        assert np.isclose(nv[t, n], exp), (t, n)

dones = (term | trunc).astype(np.float32)
adv, ret = compute_gae(rew, val, nv, dones, g, l)
assert np.allclose(adv, brute_force_adv(rew, val, nv, dones, g, l), atol=1e-4)
assert np.allclose(ret, adv + val)

# lam=1, no dones -> discounted return-to-go + gamma^k bootstrap
r1 = np.ones((4, 1), np.float32); v0 = np.zeros((4, 1), np.float32)
nv1 = build_next_values(v0, np.array([10.0]), np.zeros((4, 1), bool), np.zeros((4, 1), bool), np.zeros((4, 1)))
_, ret1 = compute_gae(r1, v0, nv1, np.zeros((4, 1)), 0.5, 1.0)
assert np.allclose(ret1[:, 0], [1 + .5 + .25 + .125 + .0625 * 10, 1 + .5 + .25 + .125 * 10, 1 + .5 + .25 * 10, 1 + .5 * 10])
print("all GAE / bootstrap tests passed")
