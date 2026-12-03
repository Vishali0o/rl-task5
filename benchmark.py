#!/usr/bin/env python3
"""
One-click RL benchmark (Task 9).

    python benchmark.py                      # PPO, A2C, SAC, TD3 on Pendulum-v1, 2 seeds, plots
    python benchmark.py --algos PPO,SAC --env LunarLanderContinuous-v3 --steps 200000
    python benchmark.py --plot-only --out bench   # re-draw plots from an earlier run

Trains every algorithm x seed with Stable-Baselines3, logs episode rewards (Monitor) and
training losses (SB3 CSV logger), then writes to --out:
    rewards.png     mean episode return vs steps per algorithm (band = min..max over seeds)
    losses.png      every training loss / coefficient SB3 logged, one panel each
    policies.png    the learned policies: action heat-maps over the state space for
                    Pendulum, otherwise action histograms from evaluation episodes
    summary.csv     final return (mean of last 10 episodes), best return, wall-clock time
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ALGO_ORDER = ["PPO", "A2C", "SAC", "TD3", "DDPG"]
OFF_POLICY = {"SAC", "TD3", "DDPG"}
LOSS_TITLES = {
    "train/loss": "Total loss (PPO / A2C)", "train/value_loss": "Value loss",
    "train/policy_gradient_loss": "Policy-gradient loss", "train/policy_loss": "Policy loss (A2C)",
    "train/entropy_loss": "Entropy loss", "train/approx_kl": "Approx. KL (PPO)",
    "train/actor_loss": "Actor loss", "train/critic_loss": "Critic loss",
    "train/ent_coef": "Entropy temperature α (SAC)",
}


# ----------------------------------------------------------------------------- training
def train_all(args):
    import gymnasium as gym
    from stable_baselines3 import PPO, A2C, SAC, TD3, DDPG
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.noise import NormalActionNoise

    classes = {"PPO": PPO, "A2C": A2C, "SAC": SAC, "TD3": TD3, "DDPG": DDPG}
    os.makedirs(args.out, exist_ok=True)
    probe = gym.make(args.env)
    continuous = isinstance(probe.action_space, gym.spaces.Box)
    act_dim = probe.action_space.shape[0] if continuous else None
    probe.close()

    timing = {}
    for algo in args.algos:
        if algo in OFF_POLICY and not continuous:
            print(f"skip {algo}: {args.env} has a discrete action space")
            continue
        for seed in range(args.seeds):
            tag = f"{algo}_s{seed}"
            print(f"\n=== {tag} on {args.env} for {args.steps} steps ===")
            env = Monitor(gym.make(args.env), os.path.join(args.out, tag))
            kw = dict(seed=seed, verbose=0, device=args.device)
            if algo in ("TD3", "DDPG"):
                kw["action_noise"] = NormalActionNoise(np.zeros(act_dim), 0.1 * np.ones(act_dim))
            model = classes[algo]("MlpPolicy", env, **kw)
            model.set_logger(configure(os.path.join(args.out, tag + "_log"), ["csv"]))
            t0 = time.time()
            log_every = 20 if algo == "A2C" else 1
            model.learn(total_timesteps=args.steps, log_interval=log_every)
            timing[tag] = round(time.time() - t0, 1)
            print(f"{tag} done in {timing[tag]} s")
            model.save(os.path.join(args.out, tag + "_model"))
            env.close()
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump({"env": args.env, "steps": args.steps, "seeds": args.seeds,
                   "algos": args.algos, "seconds": timing}, f, indent=2)


# ----------------------------------------------------------------------------- loading
def load_rewards(out):
    """{algo: [DataFrame(step, ret) per seed]} from SB3 Monitor files."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(out, "*_s*.monitor.csv"))):
        tag = os.path.basename(path).replace(".monitor.csv", "")
        algo = tag.rsplit("_s", 1)[0]
        df = pd.read_csv(path, skiprows=1)          # first line is a JSON header
        if df.empty:
            continue
        runs.setdefault(algo, []).append(pd.DataFrame({"step": df["l"].cumsum(), "ret": df["r"]}))
    return runs


def load_losses(out):
    """{algo: [progress DataFrame per seed]} from SB3 CSV logs."""
    logs = {}
    for path in sorted(glob.glob(os.path.join(out, "*_s*_log", "progress.csv"))):
        tag = os.path.basename(os.path.dirname(path)).replace("_log", "")
        algo = tag.rsplit("_s", 1)[0]
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if "time/total_timesteps" in df:
            logs.setdefault(algo, []).append(df)
    return logs


def ordered(keys):
    return [a for a in ALGO_ORDER if a in keys] + sorted(k for k in keys if k not in ALGO_ORDER)


def color_of(algo):
    return SERIES[ALGO_ORDER.index(algo)] if algo in ALGO_ORDER else SERIES[-1]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)
    ax.title.set_color(TEXT)


def kfmt(x, _):
    return f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k" if x >= 1e3 else f"{x:.0f}"


# ----------------------------------------------------------------------------- plots
def plot_rewards(runs, out, env, window):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    rows = []
    for algo in ordered(runs):
        seeds = runs[algo]
        end = min(s["step"].iloc[-1] for s in seeds)
        grid = np.linspace(0, end, 200)
        curves = []
        for s in seeds:
            smooth = s["ret"].rolling(window, min_periods=1).mean()
            curves.append(np.interp(grid, s["step"], smooth))
        curves = np.array(curves)
        c = color_of(algo)
        if len(seeds) > 1:
            ax.fill_between(grid, curves.min(0), curves.max(0), color=c, alpha=0.18, linewidth=0)
        ax.plot(grid, curves.mean(0), color=c, linewidth=2, label=f"{algo} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})")
        finals = [s["ret"].tail(10).mean() for s in seeds]
        rows.append({"algo": algo, "seeds": len(seeds), "final_return_mean": round(float(np.mean(finals)), 1),
                     "final_return_std": round(float(np.std(finals)), 1),
                     "best_episode": round(float(max(s["ret"].max() for s in seeds)), 1)})
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(kfmt))
    ax.set_title(f"{env}: episode return ({window}-episode mean; band = min–max over seeds)", fontsize=11, loc="left")
    style(ax)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rewards.png"))
    plt.close(fig)
    return rows


def plot_losses(logs, out):
    keys = [k for k in LOSS_TITLES if any(k in df for dfs in logs.values() for df in dfs)]
    if not keys:
        return
    n = len(keys)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.3 * rows), dpi=150, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    handles = {}
    for ax, key in zip(axes.flat, keys):
        for algo in ordered(logs):
            for i, df in enumerate(logs[algo]):
                if key not in df:
                    continue
                d = df[["time/total_timesteps", key]].dropna()
                if d.empty:
                    continue
                line, = ax.plot(d["time/total_timesteps"], d[key], color=color_of(algo),
                                linewidth=1.6, alpha=1.0 if i == 0 else 0.45)
                handles.setdefault(algo, line)
        ax.set_title(LOSS_TITLES[key], fontsize=10, loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(kfmt))
        style(ax)
    leg = fig.legend(list(handles.values()), list(handles.keys()), loc="upper center",
                     ncol=len(handles), frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (3.3 * rows)))
    fig.savefig(os.path.join(out, "losses.png"))
    plt.close(fig)


def plot_policies(out, env_id, algos, device):
    try:
        import gymnasium as gym
        from stable_baselines3 import PPO, A2C, SAC, TD3, DDPG
    except ImportError:
        print("policies.png skipped (stable-baselines3 not importable)")
        return
    classes = {"PPO": PPO, "A2C": A2C, "SAC": SAC, "TD3": TD3, "DDPG": DDPG}
    models = {a: classes[a].load(os.path.join(out, f"{a}_s0_model"), device=device)
              for a in ordered(algos) if a in classes and os.path.exists(os.path.join(out, f"{a}_s0_model.zip"))}
    if not models:
        return
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), dpi=150, squeeze=False)
    if env_id.startswith("Pendulum"):
        th = np.linspace(-np.pi, np.pi, 81)
        thd = np.linspace(-8, 8, 81)
        T, TD = np.meshgrid(th, thd)
        obs = np.stack([np.cos(T).ravel(), np.sin(T).ravel(), TD.ravel()], 1).astype(np.float32)
        for ax, (algo, m) in zip(axes[0], models.items()):
            act, _ = m.predict(obs, deterministic=True)
            im = ax.imshow(act.reshape(T.shape), origin="lower", aspect="auto", cmap="RdBu_r",
                           vmin=-2, vmax=2, extent=[-np.pi, np.pi, -8, 8])
            ax.set_title(f"{algo}: torque", fontsize=10, loc="left", color=TEXT)
            ax.set_xlabel("Angle θ (0 = upright)")
            ax.set_ylabel("Angular velocity")
            ax.tick_params(colors=TEXT2, labelsize=8)
        cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.85)
        cb.set_label("Torque (−2 … +2)", color=TEXT2)
        fig.suptitle("Learned policies: action chosen in each state", color=TEXT, fontsize=11, x=0.01, ha="left")
    else:
        env = gym.make(env_id)
        for ax, (algo, m) in zip(axes[0], models.items()):
            acts = []
            for ep in range(3):
                o, _ = env.reset(seed=100 + ep)
                done = False
                while not done:
                    a, _ = m.predict(o, deterministic=True)
                    acts.append(np.atleast_1d(a))
                    o, r, te, tr, _ = env.step(a)
                    done = te or tr
            acts = np.array(acts)
            for d in range(acts.shape[1]):
                ax.hist(acts[:, d], bins=30, color=SERIES[d % len(SERIES)], alpha=0.7, label=f"action {d}")
            ax.set_title(f"{algo}: actions in 3 eval episodes", fontsize=10, loc="left", color=TEXT)
            style(ax)
            ax.legend(frameon=False, fontsize=8)
        env.close()
        fig.tight_layout()
    fig.savefig(os.path.join(out, "policies.png"), bbox_inches="tight")
    plt.close(fig)


def make_report(args):
    runs = load_rewards(args.out)
    if not runs:
        raise SystemExit(f"no *.monitor.csv files in {args.out}")
    meta_path = os.path.join(args.out, "run.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"env": args.env, "seconds": {}}
    rows = plot_rewards(runs, args.out, meta["env"], args.window)
    plot_losses(load_losses(args.out), args.out)
    plot_policies(args.out, meta["env"], list(runs), args.device)
    for r in rows:
        secs = [v for k, v in meta.get("seconds", {}).items() if k.rsplit("_s", 1)[0] == r["algo"]]
        r["train_seconds_per_seed"] = round(float(np.mean(secs)), 1) if secs else None
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print("\n" + s.to_string(index=False))
    print(f"\nplots written to {args.out}/ (rewards.png, losses.png, policies.png)")


def main():
    p = argparse.ArgumentParser(description="One-click RL benchmark")
    p.add_argument("--env", default="Pendulum-v1")
    p.add_argument("--algos", default="PPO,A2C,SAC,TD3", help="comma list from PPO,A2C,SAC,TD3,DDPG")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--window", type=int, default=10, help="smoothing window in episodes")
    p.add_argument("--device", default="cpu", help="cpu is usually fastest for these small MLPs")
    p.add_argument("--out", default="bench")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    args.algos = [a.strip().upper() for a in args.algos.split(",") if a.strip()]
    if not args.plot_only:
        train_all(args)
    make_report(args)


if __name__ == "__main__":
    main()
