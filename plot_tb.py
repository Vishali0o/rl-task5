#!/usr/bin/env python3
"""
Plot Stable-Baselines3 TensorBoard logs (Task 5, CARLA SAC run).

  python plot_tb.py ~/persistent/carla-gym-env/tensorboard_task5 --out results_task5_carla

Finds the newest run folder under the given log dir, reads every scalar SB3 wrote
(rollout/ep_rew_mean, train/actor_loss, train/critic_loss, train/ent_coef, ...) and writes
  reward.png   mean episode reward vs timesteps
  training.png one panel per training scalar
  scalars.csv  all scalars in one long table
Run it in the 'rl' conda env (it has tensorboard + matplotlib).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BLUE, TEXT, TEXT2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLES = {"rollout/ep_rew_mean": "Mean episode reward", "rollout/ep_len_mean": "Mean episode length",
          "train/actor_loss": "Actor loss", "train/critic_loss": "Critic loss",
          "train/ent_coef": "Entropy temperature α", "train/ent_coef_loss": "Temperature loss"}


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logdir")
    p.add_argument("--out", default="results_task5_carla")
    p.add_argument("--title", default="Stable-Baselines3 SAC on CARLA (carla-v0, Town03)")
    a = p.parse_args()

    runs = sorted(glob.glob(os.path.join(os.path.expanduser(a.logdir), "*")), key=os.path.getmtime)
    runs = [r for r in runs if os.path.isdir(r)]
    if not runs:
        raise SystemExit(f"no run folders under {a.logdir}")
    run = runs[-1]
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for t in tags:
        for e in ea.Scalars(t):
            rows.append({"tag": t, "step": e.step, "value": e.value})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "scalars.csv"), index=False)
    print(f"read {len(tags)} scalars from {run}")

    if "rollout/ep_rew_mean" in tags:
        d = df[df.tag == "rollout/ep_rew_mean"]
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
        ax.plot(d.step, d.value, color=BLUE, linewidth=2)
        ax.annotate(f"{d.value.iloc[-1]:.1f}", (d.step.iloc[-1], d.value.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Mean episode reward (last 100 episodes)")
        ax.set_title(a.title, fontsize=11, loc="left", color=TEXT)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "reward.png"))
        plt.close(fig)
        print(f"final mean episode reward: {d.value.iloc[-1]:.2f} at step {d.step.iloc[-1]}")

    train = [t for t in TITLES if t in tags and t.startswith("train/")]
    if train:
        n = len(train)
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.4), dpi=150, squeeze=False)
        for ax, t in zip(axes[0], train):
            d = df[df.tag == t]
            ax.plot(d.step, d.value, color=BLUE, linewidth=1.6)
            ax.set_title(TITLES[t], fontsize=10, loc="left", color=TEXT)
            ax.set_xlabel("Timesteps")
            style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "training.png"))
        plt.close(fig)
    print(f"plots written to {a.out}/")


if __name__ == "__main__":
    main()
