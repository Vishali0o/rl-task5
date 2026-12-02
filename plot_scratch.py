#!/usr/bin/env python3
"""
Plot learning curves + PPO diagnostics from one or more ppo_scratch.py run folders.

  python plot_scratch.py runs/ppo_scratch                       # one run
  python plot_scratch.py runs/lr3e-4 runs/lr1e-4 --labels "lr 3e-4" "lr 1e-4" --out plots/task8

Writes: learning_curve.png, diagnostics.png, summary.csv
Works with any folder that has episodes.csv (+ optional updates.csv), so Task 8/9 reuse it.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLES = {"policy_loss": "Policy (clipped surrogate) loss", "value_loss": "Value loss",
          "entropy": "Policy entropy", "approx_kl": "Approx. KL (old || new)",
          "clipfrac": "Fraction of ratios clipped", "explained_var": "Value explained variance",
          "critic_loss": "Critic (twin Q) loss", "actor_loss": "Actor loss",
          "alpha": "Entropy temperature α", "q_mean": "Mean Q-value"}
SKIP = {"update", "global_step", "lr", "sps", "std_mean"}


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run folders containing episodes.csv / updates.csv")
    p.add_argument("--labels", nargs="*", help="legend names (default: folder names)")
    p.add_argument("--out", default=None, help="output folder (default: first run folder)")
    p.add_argument("--window", type=int, default=20, help="rolling-mean window in episodes")
    p.add_argument("--title", default="From-scratch PPO on CarRacing-v3")
    p.add_argument("--solved", type=float, default=900, help="reference line (CarRacing = 900)")
    p.add_argument("--no-solved", dest="solved", action="store_const", const=None, help="no reference line")
    a = p.parse_args()

    if len(a.runs) > len(SERIES):
        raise SystemExit(f"max {len(SERIES)} runs per figure; split into several figures")
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    out = a.out or a.runs[0]
    os.makedirs(out, exist_ok=True)
    multi = len(a.runs) > 1
    fmt = matplotlib.ticker.FuncFormatter(kfmt)

    # ---------- learning curve ----------
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    rows = []
    for run, lab, c in zip(a.runs, labels, SERIES):
        ep_path = os.path.join(run, "episodes.csv")
        if not os.path.exists(ep_path):
            print(f"skip {run}: no episodes.csv")
            continue
        ep = pd.read_csv(ep_path)
        if ep.empty:
            print(f"skip {run}: no finished episodes yet")
            continue
        roll = ep["episode_return"].rolling(a.window, min_periods=1).mean()
        ax.scatter(ep["global_step"], ep["episode_return"], s=8, color=c, alpha=0.25, linewidths=0)
        ax.plot(ep["global_step"], roll, color=c, linewidth=2, label=lab)
        if not multi:
            ax.annotate(f"{roll.iloc[-1]:.0f}", (ep["global_step"].iloc[-1], roll.iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        last = ep["episode_return"].tail(10)
        rows.append({"run": lab, "episodes": len(ep), "steps": int(ep["global_step"].iloc[-1]),
                     "mean_return_last10": round(last.mean(), 1), "std_last10": round(last.std(ddof=0), 1),
                     "best_return": round(ep["episode_return"].max(), 1)})
    if a.solved is not None:
        ax.axhline(a.solved, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(ax.get_xlim()[1], a.solved, f"'solved' = {a.solved:g}  ", ha="right", va="top", color=TEXT2, fontsize=8)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return")
    ax.xaxis.set_major_formatter(fmt)
    ax.set_title(f"{a.title}: episode return (dots) and {a.window}-episode mean (line)",
                 fontsize=11, loc="left")
    style(ax)
    if multi:
        leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
        for t in leg.get_texts():
            t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curve.png"))
    plt.close(fig)

    # ---------- diagnostics (small multiples, one y-scale each) ----------
    ups = {lab: pd.read_csv(os.path.join(r, "updates.csv"))
           for r, lab in zip(a.runs, labels) if os.path.exists(os.path.join(r, "updates.csv"))}
    if ups:
        cols = []
        for df in ups.values():
            cols += [c for c in df.columns if c not in SKIP and c not in cols]
        cols = cols[:6]
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), dpi=150)
        for ax in list(axes.flat)[len(cols):]:
            ax.set_visible(False)
        for ax, col in zip(axes.flat, cols):
            title = TITLES.get(col, col)
            for (lab, df), c in zip(ups.items(), SERIES):
                if col in df:
                    ax.plot(df["global_step"], df[col], color=c, linewidth=2, label=lab,
                            marker="o" if len(df) < 15 else None, markersize=4)
            ax.set_title(title, fontsize=10, loc="left")
            ax.xaxis.set_major_formatter(fmt)
            style(ax)
        for ax in axes[1]:
            ax.set_xlabel("Environment steps")
        if multi:
            h, l = axes.flat[0].get_legend_handles_labels()
            leg = fig.legend(h, l, loc="upper center", ncol=min(len(l), 4), frameon=False, fontsize=9)
            for t in leg.get_texts():
                t.set_color(TEXT)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
        else:
            fig.tight_layout()
        fig.savefig(os.path.join(out, "diagnostics.png"))
        plt.close(fig)

    if rows:
        s = pd.DataFrame(rows)
        s.to_csv(os.path.join(out, "summary.csv"), index=False)
        print(s.to_string(index=False))
    print(f"plots written to {out}/")


if __name__ == "__main__":
    main()
