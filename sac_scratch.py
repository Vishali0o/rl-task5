#!/usr/bin/env python3
"""
From-scratch Soft Actor-Critic (Haarnoja et al., 2018) for the gym-carla 'carla-v0' env.

No Stable-Baselines3: replay buffer, CNN encoder, tanh-Gaussian actor, twin Q critics,
target networks, automatic entropy temperature -- all written here.
Written for the carla37 conda env (Python 3.7, torch 1.13).

Observation handling: carla-v0 returns a flat float32 vector of 786,532 values =
4 cameras x 256 x 256 x 3 (786,432) + 100 extra state values. Stored raw, a 20k
replay buffer would need ~126 GB. Here each camera is converted to grayscale and
average-pooled to 64x64 and stored as uint8 (16 KB per observation instead of 3 MB).

Run from ~/persistent/carla-gym-env (the env reads lidar_temp_img.png from the
current folder), with CARLA already running on port 4000:

  python sac_scratch.py --inspect                 # 50 random steps: check obs layout + rewards
  python sac_scratch.py --steps 2000 --out runs/sac_test     # short test
  python sac_scratch.py --steps 20000 --out runs/sac_carla   # Task 7 run

Outputs in --out: config.json, episodes.csv, updates.csv, model.pt
(same CSV format as ppo_scratch.py, so plot_scratch.py works on it).
"""
import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CAM, CAM_HW, CAM_C = 4, 256, 3
CAM_LEN = N_CAM * CAM_HW * CAM_HW * CAM_C          # 786,432

CARLA_PARAMS = {
    'number_of_vehicles': 1,
    'number_of_walkers': 0,
    'display_size': 256,
    'max_past_step': 1,
    'dt': 0.1,
    'discrete': False,
    'discrete_acc': [-3.0, 0.0, 3.0],
    'discrete_steer': [-0.2, 0.0, 0.2],
    'continuous_accel_range': [-3.0, 3.0],
    'continuous_steer_range': [-0.3, 0.3],
    'ego_vehicle_filter': 'vehicle.lincoln*',
    'port': 4000,
    'town': 'Town03',
    'max_time_episode': 1000,
    'max_waypt': 12,
    'obs_range': 32,
    'lidar_bin': 0.125,
    'd_behind': 12,
    'out_lane_thres': 2.0,
    'desired_speed': 8,
    'max_ego_spawn_times': 200,
    'display_route': True,
}


# ----------------------------------------------------------------------------
# Environment helpers (handle both gym 4-tuple and gymnasium 5-tuple APIs)
# ----------------------------------------------------------------------------
def make_env(port, max_ep_len):
    try:
        import gymnasium as gym
    except ImportError:
        import gym
    import gym_carla  # noqa: F401  (registers carla-v0)
    params = dict(CARLA_PARAMS)
    params['port'] = port
    params['max_time_episode'] = max_ep_len
    return gym.make('carla-v0', params=params)


def env_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        return out[0]
    return out


def env_step(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, r, term, trunc, info = out
    else:
        obs, r, done, info = out
        term, trunc = done, False
    return obs, float(r), bool(term), bool(trunc), info


class ObsProcessor(object):
    """Flat 786,532-vector -> (uint8 image [C,H,W], float32 extras)."""

    def __init__(self, size=64, rgb=False, cam_first=True):
        assert CAM_HW % size == 0, "size must divide 256 (e.g. 32, 64, 128)"
        self.k = CAM_HW // size
        self.size = size
        self.rgb = rgb
        self.cam_first = cam_first
        self.channels = N_CAM * (3 if rgb else 1)

    def __call__(self, flat):
        flat = np.asarray(flat, dtype=np.float32).reshape(-1)
        if self.cam_first:
            cam, extra = flat[:CAM_LEN], flat[CAM_LEN:]
        else:
            cam, extra = flat[-CAM_LEN:], flat[:-CAM_LEN]
        cam = cam.reshape(N_CAM, CAM_HW, CAM_HW, CAM_C)
        if not self.rgb:
            cam = cam @ np.array([0.299, 0.587, 0.114], np.float32)      # (4,256,256)
            cam = cam.reshape(N_CAM, self.size, self.k, self.size, self.k).mean(axis=(2, 4))
        else:
            cam = cam.reshape(N_CAM, self.size, self.k, self.size, self.k, 3).mean(axis=(2, 4))
            cam = cam.transpose(0, 3, 1, 2).reshape(N_CAM * 3, self.size, self.size)
        img = np.clip(cam, 0, 255).astype(np.uint8)
        return img, extra.astype(np.float32)


# ----------------------------------------------------------------------------
# Replay buffer (uint8 images)
# ----------------------------------------------------------------------------
class ReplayBuffer(object):
    def __init__(self, cap, img_shape, extra_dim, act_dim):
        self.cap, self.n, self.i = cap, 0, 0
        self.img = np.zeros((cap,) + img_shape, np.uint8)
        self.img2 = np.zeros((cap,) + img_shape, np.uint8)
        self.ext = np.zeros((cap, extra_dim), np.float32)
        self.ext2 = np.zeros((cap, extra_dim), np.float32)
        self.act = np.zeros((cap, act_dim), np.float32)
        self.rew = np.zeros((cap,), np.float32)
        self.done = np.zeros((cap,), np.float32)    # 1 only for true terminal states

    def add(self, img, ext, a, r, img2, ext2, done):
        j = self.i
        self.img[j], self.ext[j], self.act[j], self.rew[j] = img, ext, a, r
        self.img2[j], self.ext2[j], self.done[j] = img2, ext2, float(done)
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs, device):
        idx = np.random.randint(0, self.n, size=bs)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.img), t(self.ext), t(self.act), t(self.rew), t(self.img2), t(self.ext2), t(self.done)


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------
class Encoder(nn.Module):
    """CNN over the stacked camera images + MLP over the extra state values."""

    def __init__(self, in_ch, size, extra_dim, feat=256):
        super(Encoder, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, in_ch, size, size)).shape[1]
        self.img_fc = nn.Sequential(nn.Linear(n, feat), nn.LayerNorm(feat), nn.Tanh())
        self.extra_dim = extra_dim
        if extra_dim > 0:
            self.ext_fc = nn.Sequential(nn.LayerNorm(extra_dim), nn.Linear(extra_dim, 64), nn.ReLU())
            self.out_dim = feat + 64
        else:
            self.out_dim = feat

    def forward(self, img, ext):
        h = self.img_fc(self.cnn(img.float() / 255.0))
        if self.extra_dim > 0:
            h = torch.cat([h, self.ext_fc(ext)], dim=-1)
        return h


def mlp(i, o, hidden=256):
    return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o))


class Critic(nn.Module):
    """Shared encoder + twin Q heads. The encoder is trained by the critic loss only."""

    def __init__(self, enc, act_dim):
        super(Critic, self).__init__()
        self.enc = enc
        self.q1 = mlp(enc.out_dim + act_dim, 1)
        self.q2 = mlp(enc.out_dim + act_dim, 1)

    def forward(self, img, ext, a, h=None):
        if h is None:
            h = self.enc(img, ext)
        x = torch.cat([h, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Actor(nn.Module):
    """Tanh-squashed Gaussian policy on top of (detached) encoder features."""

    def __init__(self, feat_dim, act_dim, low, high):
        super(Actor, self).__init__()
        self.net = mlp(feat_dim, 2 * act_dim)
        self.register_buffer('scale', torch.as_tensor((high - low) / 2.0, dtype=torch.float32))
        self.register_buffer('bias', torch.as_tensor((high + low) / 2.0, dtype=torch.float32))

    def forward(self, h, deterministic=False):
        mu, log_std = self.net(h).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 2)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        # log pi(a|s) with the tanh change-of-variables correction
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1) - torch.log(self.scale).sum()
        return a * self.scale + self.bias, logp


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), source.parameters()):
            tp.mul_(1 - tau).add_(tau * p)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="From-scratch SAC on gym-carla carla-v0")
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--buffer', type=int, default=20000)
    p.add_argument('--warmup', type=int, default=1000, help='random-action steps before learning')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--updates-per-step', type=int, default=1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--tau', type=float, default=0.005)
    p.add_argument('--init-alpha', type=float, default=0.1)
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--rgb', action='store_true', help='keep colour (12 channels) instead of grayscale')
    p.add_argument('--cam-last', action='store_true', help='camera values are at the END of the obs vector')
    p.add_argument('--max-ep-len', type=int, default=1000)
    p.add_argument('--port', type=int, default=4000)
    p.add_argument('--log-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default='runs/sac_carla')
    p.add_argument('--inspect', action='store_true', help='print obs layout and 50 random steps, then exit')
    return p.parse_args()


def inspect(args):
    env = make_env(args.port, args.max_ep_len)
    print('action space:', env.action_space)
    print('observation space:', env.observation_space)
    o = np.asarray(env_reset(env), dtype=np.float32).reshape(-1)
    print('obs length:', o.size, '(expected 786532)')
    print('first 8 values :', np.round(o[:8], 3))
    print('last 100 values: min %.3f max %.3f' % (o[-100:].min(), o[-100:].max()))
    print('last 12 values :', np.round(o[-12:], 3))
    print('camera block if FIRST: min %.1f max %.1f mean %.1f' % (o[:CAM_LEN].min(), o[:CAM_LEN].max(), o[:CAM_LEN].mean()))
    rs = []
    for t in range(50):
        o, r, te, tr, info = env_step(env, env.action_space.sample())
        rs.append(r)
        if te or tr:
            print('episode ended at step', t + 1, 'terminated', te, 'truncated', tr, 'info keys', list(info.keys()))
            o = env_reset(env)
    print('50 random-step rewards: min %.3f max %.3f mean %.3f' % (min(rs), max(rs), float(np.mean(rs))))


def train(args):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    env = make_env(args.port, args.max_ep_len)
    low = env.action_space.low.astype(np.float32)
    high = env.action_space.high.astype(np.float32)
    act_dim = low.shape[0]
    proc = ObsProcessor(args.img_size, args.rgb, cam_first=not args.cam_last)

    img, ext = proc(env_reset(env))
    print('device=%s image=%s extras=%d action low=%s high=%s' % (dev, img.shape, ext.size, low, high))

    enc = Encoder(proc.channels, args.img_size, ext.size)
    critic = Critic(enc, act_dim).to(dev)
    critic_t = copy.deepcopy(critic)
    for p_ in critic_t.parameters():
        p_.requires_grad_(False)
    actor = Actor(enc.out_dim, act_dim, low, high).to(dev)
    log_alpha = torch.tensor(np.log(args.init_alpha), device=dev, requires_grad=True)
    target_ent = -float(act_dim)

    q_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    a_opt = torch.optim.Adam([log_alpha], lr=args.lr)

    buf = ReplayBuffer(args.buffer, img.shape, ext.size, act_dim)

    upd_f = open(os.path.join(args.out, 'updates.csv'), 'w', newline='')
    ep_f = open(os.path.join(args.out, 'episodes.csv'), 'w', newline='')
    upd_w, ep_w = csv.writer(upd_f), csv.writer(ep_f)
    upd_w.writerow(['update', 'global_step', 'critic_loss', 'actor_loss', 'alpha', 'entropy', 'q_mean', 'sps'])
    ep_w.writerow(['global_step', 'episode_return', 'episode_length'])

    stats = {'cl': [], 'al': [], 'alpha': [], 'ent': [], 'q': []}
    ep_ret, ep_len, n_upd = 0.0, 0, 0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # ---------------- act ----------------
        if step <= args.warmup:
            a = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                h = critic.enc(torch.as_tensor(img[None], device=dev), torch.as_tensor(ext[None], device=dev))
                a = actor(h)[0][0].cpu().numpy()
        obs2, r, term, trunc, _ = env_step(env, a)
        ep_ret += r
        ep_len += 1
        if ep_len >= args.max_ep_len and not term:
            trunc = True                       # time limit: not a real terminal state
        img2, ext2 = proc(obs2)
        buf.add(img, ext, a, r, img2, ext2, done=term)
        img, ext = img2, ext2

        if term or trunc:
            ep_w.writerow([step, round(ep_ret, 3), ep_len])
            ep_f.flush()
            print('step %7d  episode return %9.2f  len %d' % (step, ep_ret, ep_len))
            ep_ret, ep_len = 0.0, 0
            img, ext = proc(env_reset(env))

        # ---------------- learn ----------------
        if step > args.warmup and buf.n >= args.batch:
            for _ in range(args.updates_per_step):
                bi, be, ba, br, bi2, be2, bd = buf.sample(args.batch, dev)
                alpha = log_alpha.exp().detach()

                with torch.no_grad():
                    h2 = critic_t.enc(bi2, be2)
                    a2, logp2 = actor(critic.enc(bi2, be2))
                    tq1, tq2 = critic_t(None, None, a2, h=h2)
                    target = br + args.gamma * (1 - bd) * (torch.min(tq1, tq2) - alpha * logp2)
                q1, q2 = critic(bi, be, ba)
                q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                q_opt.zero_grad()
                q_loss.backward()
                q_opt.step()

                h = critic.enc(bi, be).detach()          # actor does not train the encoder
                a_pi, logp = actor(h)
                q1p, q2p = critic(None, None, a_pi, h=h)
                pi_loss = (alpha * logp - torch.min(q1p, q2p)).mean()
                pi_opt.zero_grad()
                pi_loss.backward()
                pi_opt.step()

                alpha_loss = -(log_alpha * (logp.detach() + target_ent)).mean()
                a_opt.zero_grad()
                alpha_loss.backward()
                a_opt.step()

                soft_update(critic_t, critic, args.tau)
                n_upd += 1
                stats['cl'].append(q_loss.item())
                stats['al'].append(pi_loss.item())
                stats['alpha'].append(alpha.item())
                stats['ent'].append(-logp.mean().item())
                stats['q'].append(q1.mean().item())

        if step % args.log_every == 0 and stats['cl']:
            sps = int(step / (time.time() - t0))
            row = [round(float(np.mean(stats[k])), 5) for k in ('cl', 'al', 'alpha', 'ent', 'q')]
            upd_w.writerow([n_upd, step] + row + [sps])
            upd_f.flush()
            print('step %7d  critic %.4f  actor %.4f  alpha %.4f  entropy %.3f  Q %.2f  sps %d'
                  % tuple([step] + row + [sps]))
            stats = {k: [] for k in stats}
            torch.save({'actor': actor.state_dict(), 'critic': critic.state_dict()},
                       os.path.join(args.out, 'model.pt'))

    torch.save({'actor': actor.state_dict(), 'critic': critic.state_dict()}, os.path.join(args.out, 'model.pt'))
    upd_f.close()
    ep_f.close()
    print('done: %d steps in %.0fs -> %s' % (args.steps, time.time() - t0, args.out))


if __name__ == '__main__':
    a = parse_args()
    inspect(a) if a.inspect else train(a)
