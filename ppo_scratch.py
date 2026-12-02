#!/usr/bin/env python3
"""
From-scratch PPO (Schulman et al., 2017) for Gymnasium CarRacing-v3.

No Stable-Baselines3: actor-critic CNN, Gaussian policy, GAE(lambda),
clipped surrogate objective, value loss, entropy bonus -- all written here.

Outputs (in --out):
  config.json    all hyperparameters
  updates.csv    one row per PPO update (losses, KL, clip fraction, ...)
  episodes.csv   one row per finished episode (return, length)
  model.pt       final weights

Quick test:   python ppo_scratch.py --steps 4096 --rollout 1024 --out test
Real run:     python ppo_scratch.py --steps 1000000 --envs 4 --async-envs --out runs/ppo_scratch
"""
import argparse
import csv
import functools
import json
import os
import random
import time

import numpy as np


# ----------------------------------------------------------------------------
# Pure-numpy pieces (kept torch-free so they can be unit-tested anywhere)
# ----------------------------------------------------------------------------
def build_next_values(values, last_values, terminated, truncated, boot_values):
    """V(s_{t+1}) for every transition in a rollout of shape [T, N].

    - normal step:        values[t+1]  (last step: V(obs after rollout))
    - terminated episode: 0            (no future reward)
    - truncated episode:  V(final_obs) (time limit, NOT a real terminal state)
    With same-step autoreset, values[t+1] of a finished env belongs to the
    *new* episode, so it must be overridden -- a classic from-scratch bug.
    """
    nv = np.empty_like(values)
    nv[:-1] = values[1:]
    nv[-1] = last_values
    nv = np.where(truncated & ~terminated, boot_values, nv)
    nv = np.where(terminated, 0.0, nv)
    return nv


def compute_gae(rewards, values, next_values, dones, gamma, lam):
    """Generalized Advantage Estimation. All arrays [T, N]; dones = term|trunc."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros_like(rewards[0])
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * (1.0 - dones[t]) * last
        adv[t] = last
    return adv, adv + values


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
def make_env(seed, frame_skip, frame_stack):
    import gymnasium as gym

    class ActionRepeat(gym.Wrapper):
        def __init__(self, env, k):
            super().__init__(env)
            self.k = k

        def step(self, action):
            total = 0.0
            for _ in range(self.k):
                obs, r, term, trunc, info = self.env.step(action)
                total += r
                if term or trunc:
                    break
            return obs, total, term, trunc, info

    env = gym.make("CarRacing-v3", continuous=True)
    if frame_skip > 1:
        env = ActionRepeat(env, frame_skip)
    env = gym.wrappers.GrayscaleObservation(env, keep_dim=False)      # (96, 96)
    env = gym.wrappers.FrameStackObservation(env, stack_size=frame_stack)  # (k, 96, 96)
    env.action_space.seed(seed)
    return env


def make_vec_env(args):
    import gymnasium as gym

    if not hasattr(gym.vector, "AutoresetMode"):
        raise RuntimeError(
            f"gymnasium {gym.__version__} has no AutoresetMode; "
            "upgrade with: pip install -U 'gymnasium[box2d]>=1.1'"
        )
    fns = [functools.partial(make_env, args.seed + i, args.frame_skip, args.frame_stack)
           for i in range(args.envs)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if args.async_envs and args.envs > 1:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode)
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
def build_model(in_ch, obs_hw, act_dim, init_log_std, hidden):
    import torch
    import torch.nn as nn

    def layer(m, gain):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.constant_(m.bias, 0.0)
        return m

    g = np.sqrt(2)

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                layer(nn.Conv2d(in_ch, 32, 8, stride=4), g), nn.ReLU(),
                layer(nn.Conv2d(32, 64, 4, stride=2), g), nn.ReLU(),
                layer(nn.Conv2d(64, 64, 3, stride=1), g), nn.ReLU(),
                nn.Flatten(),
            )
            with torch.no_grad():
                n = self.cnn(torch.zeros(1, in_ch, *obs_hw)).shape[1]
            self.fc = nn.Sequential(layer(nn.Linear(n, hidden), g), nn.ReLU())
            self.mu = layer(nn.Linear(hidden, act_dim), 0.01)
            self.v = layer(nn.Linear(hidden, 1), 1.0)
            self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

        def features(self, obs_uint8):
            return self.fc(self.cnn(obs_uint8.float() / 255.0))

        def value(self, obs):
            return self.v(self.features(obs)).squeeze(-1)

        def dist_and_value(self, obs):
            h = self.features(obs)
            mu = self.mu(h)
            std = self.log_std.clamp(-5, 2).exp().expand_as(mu)
            return torch.distributions.Normal(mu, std), self.v(h).squeeze(-1)

    return ActorCritic()


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="From-scratch PPO on CarRacing-v3")
    p.add_argument("--steps", type=int, default=1_000_000, help="total agent steps (all envs)")
    p.add_argument("--rollout", type=int, default=1024, help="steps per env per update")
    p.add_argument("--envs", type=int, default=1)
    p.add_argument("--async-envs", action="store_true", help="one process per env (faster)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None, help="early-stop epochs above this KL")
    p.add_argument("--init-log-std", type=float, default=-0.5)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--frame-skip", type=int, default=1)
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto|cpu|cuda|mps")
    p.add_argument("--out", default="runs/ppo_scratch")
    return p.parse_args(argv)


def pick_device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")  # MPS is opt-in (--device mps); it is often not faster for small CNNs


def train(args):
    import torch

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    envs = make_vec_env(args)
    obs_shape = envs.single_observation_space.shape          # (k, 96, 96)
    act_low = envs.single_action_space.low.astype(np.float32)
    act_high = envs.single_action_space.high.astype(np.float32)
    act_dim = envs.single_action_space.shape[0]

    model = build_model(obs_shape[0], obs_shape[1:], act_dim, args.init_log_std, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    N, T = args.envs, args.rollout
    batch = N * T
    n_updates = max(1, args.steps // batch)
    mb = min(args.minibatch, batch)

    obs_buf = torch.zeros((T, N) + obs_shape, dtype=torch.uint8, device=device)
    act_buf = torch.zeros((T, N, act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew = np.zeros((T, N), np.float32)
    val = np.zeros((T, N), np.float32)
    term = np.zeros((T, N), bool)
    trunc = np.zeros((T, N), bool)
    boot = np.zeros((T, N), np.float32)

    upd_f = open(os.path.join(args.out, "updates.csv"), "w", newline="")
    ep_f = open(os.path.join(args.out, "episodes.csv"), "w", newline="")
    upd_w = csv.writer(upd_f)
    ep_w = csv.writer(ep_f)
    upd_w.writerow(["update", "global_step", "policy_loss", "value_loss", "entropy",
                    "approx_kl", "clipfrac", "explained_var", "lr", "std_mean", "sps"])
    ep_w.writerow(["global_step", "episode_return", "episode_length"])

    obs, _ = envs.reset(seed=args.seed)
    ep_ret = np.zeros(N)
    ep_len = np.zeros(N, int)
    global_step = 0
    t0 = time.time()
    warned_boot = False

    print(f"device={device} envs={N} rollout={T} batch={batch} updates={n_updates} obs={obs_shape}")

    for update in range(1, n_updates + 1):
        lr_now = args.lr if args.no_anneal_lr else args.lr * (1 - (update - 1) / n_updates)
        for g in opt.param_groups:
            g["lr"] = lr_now

        # ---------------- collect rollout ----------------
        for t in range(T):
            o = torch.as_tensor(obs, device=device)
            obs_buf[t] = o
            with torch.no_grad():
                dist, v = model.dist_and_value(o)
                a = dist.sample()
                logp_buf[t] = dist.log_prob(a).sum(-1)
            act_buf[t] = a                                  # store UNclipped sample (matches log-prob)
            env_a = np.clip(a.cpu().numpy(), act_low, act_high)
            val[t] = v.cpu().numpy()

            obs, r, te, tr, infos = envs.step(env_a)
            rew[t], term[t], trunc[t] = r, te, tr
            boot[t] = 0.0
            global_step += N

            # bootstrap from the real final observation on time-limit truncation
            only_trunc = np.where(tr & ~te)[0]
            if len(only_trunc):
                fo = infos.get("final_obs")
                mask = infos.get("_final_obs")
                for i in only_trunc:
                    if fo is not None and (mask is None or mask[i]) and fo[i] is not None:
                        with torch.no_grad():
                            fo_t = torch.as_tensor(np.asarray(fo[i])[None], device=device)
                            boot[t, i] = model.value(fo_t).item()
                    elif not warned_boot:
                        print("warning: no final_obs in info; truncated episodes bootstrap with 0")
                        warned_boot = True

            ep_ret += r
            ep_len += 1
            for i in np.where(te | tr)[0]:
                ep_w.writerow([global_step, round(float(ep_ret[i]), 3), int(ep_len[i])])
                ep_f.flush()
                print(f"step {global_step:>8}  episode return {ep_ret[i]:8.1f}  len {ep_len[i]}")
                ep_ret[i] = 0.0
                ep_len[i] = 0

        with torch.no_grad():
            last_v = model.value(torch.as_tensor(obs, device=device)).cpu().numpy()

        next_v = build_next_values(val, last_v, term, trunc, boot)
        adv, ret = compute_gae(rew, val, next_v, (term | trunc).astype(np.float32), args.gamma, args.lam)

        # ---------------- PPO update ----------------
        b_obs = obs_buf.reshape((batch,) + obs_shape)
        b_act = act_buf.reshape(batch, act_dim)
        b_logp = logp_buf.reshape(batch)
        b_adv = torch.as_tensor(adv.reshape(batch), device=device)
        b_ret = torch.as_tensor(ret.reshape(batch), device=device)
        b_val = torch.as_tensor(val.reshape(batch), device=device)

        stats = {"pl": [], "vl": [], "ent": [], "kl": [], "cf": []}
        stop = False
        for epoch in range(args.epochs):
            perm = torch.randperm(batch, device=device)
            for s in range(0, batch, mb):
                idx = perm[s:s + mb]
                dist, v = model.dist_and_value(b_obs[idx])
                new_logp = dist.log_prob(b_act[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                log_ratio = new_logp - b_logp[idx]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1).abs() > args.clip).float().mean().item()

                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = torch.max(-a_mb * ratio,
                                    -a_mb * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()

                # clipped value loss (as in the reference PPO implementation)
                v_clipped = b_val[idx] + (v - b_val[idx]).clamp(-args.clip, args.clip)
                v_loss = 0.5 * torch.max((v - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()

                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()

                stats["pl"].append(pg_loss.item())
                stats["vl"].append(v_loss.item())
                stats["ent"].append(entropy.item())
                stats["kl"].append(approx_kl)
                stats["cf"].append(clipfrac)
            if args.target_kl is not None and np.mean(stats["kl"][-(batch // mb):]) > args.target_kl:
                stop = True
                break

        y_true = ret.reshape(-1)
        var_y = np.var(y_true)
        ev = float("nan") if var_y == 0 else 1 - np.var(y_true - val.reshape(-1)) / var_y
        sps = int(global_step / (time.time() - t0))
        upd_w.writerow([update, global_step,
                        *(round(float(np.mean(stats[k])), 6) for k in ("pl", "vl", "ent", "kl", "cf")),
                        round(float(ev), 4), lr_now, round(model.log_std.exp().mean().item(), 4), sps])
        upd_f.flush()
        print(f"update {update}/{n_updates}  step {global_step}  "
              f"pl {np.mean(stats['pl']):+.4f}  vl {np.mean(stats['vl']):.3f}  "
              f"kl {np.mean(stats['kl']):.4f}  clip {np.mean(stats['cf']):.3f}  ev {ev:.3f}  "
              f"sps {sps}{'  (early stop: KL)' if stop else ''}")

        if update % 50 == 0:
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    envs.close()
    upd_f.close()
    ep_f.close()
    print(f"done: {global_step} steps in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":   # guard required for --async-envs on macOS (spawn)
    train(parse_args())
