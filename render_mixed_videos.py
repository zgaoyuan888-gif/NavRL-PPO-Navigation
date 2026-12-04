#!/usr/bin/env python3
"""Render the three reference-style mixed videos.

Each clip: 3 goal-seeking robots, 8 gray static circles, 8-10 orange moving
obstacles.  The HUD mirrors the reference clip:
    step N - Time: X.XXs - reached k/3

Outputs (overwritten):
    videos/mixed_scene1.mp4 / .gif
    videos/mixed_scene2.mp4 / .gif
    videos/mixed_scene3.mp4 / .gif
"""
import argparse
import json
import os
import sys

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(THIS_DIR, "src", "scripts"),
           os.path.join(THIS_DIR, "src", "quick-demos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mixed_scenarios import MIXED_SCENARIOS, DEFAULT_MIXED_ORDER, run_mixed_episode  # noqa: E402
from agent import Agent  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
ROBOT_COLORS = ["#1565C0", "#C62828", "#2E7D32", "#6A1B9A", "#EF6C00"]
ACTOR_COLOR = "#FB8C00"
STATIC_COLOR = "#9E9E9E"
GOAL_COLOR = "#C62828"


def _draw_frame(ax, result, k, fps, n_frames):
    ax.clear()
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_aspect("equal")
    ax.set_facecolor("#FAFAFA")
    ax.grid(True, color="#E0E0E0", linewidth=0.5)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")

    trajs = [np.array(t) for t in result["robot_trajectories"]]
    actors = [np.array(t) for t in result["actor_trajectories"]]
    goals = [np.array(g) for g in result["goals"]]
    def idx_for(traj):
        return min(k, len(traj) - 1)

    reached = sum(1 for i, t in enumerate(trajs)
                  if np.linalg.norm(t[idx_for(t)] - goals[i]) < 0.3)
    t = k / fps
    ax.set_title(
        f"Mixed dynamic & static obstacles — step {k} — "
        f"Time: {t:.2f}s — reached {reached}/{result['num_robots']}",
        fontsize=11, fontweight="bold")

    for ox, oy, orad in result["obstacles"]:
        ax.add_patch(Circle((ox, oy), orad, facecolor=STATIC_COLOR, alpha=0.75,
                            edgecolor="none", zorder=1))

    for i, traj in enumerate(actors):
        aidx = min(k, len(traj) - 1)
        lo = max(0, aidx - 12)
        ax.plot(traj[lo:aidx + 1, 0], traj[lo:aidx + 1, 1], "--", lw=0.8,
                color=ACTOR_COLOR, alpha=0.5, zorder=2)
        p = traj[aidx]
        ax.add_patch(Circle(p, 0.30, facecolor=ACTOR_COLOR, edgecolor="black",
                            lw=0.6, zorder=5))
        ax.annotate("", xy=(p[0] + 0.8, p[1]), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
                    zorder=6)

    for i, traj in enumerate(trajs):
        color = ROBOT_COLORS[i % len(ROBOT_COLORS)]
        idx = idx_for(traj)
        ax.plot(traj[:idx + 1, 0], traj[:idx + 1, 1], "-", lw=1.8, color=color,
                alpha=0.9, zorder=3)
        ax.plot(traj[idx, 0], traj[idx, 1], "o", ms=8, color=color,
                markeredgecolor="white", zorder=7)
        ax.plot(goals[i][0], goals[i][1], "*", ms=13, color=color, zorder=4)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=ROBOT_COLORS[i], marker="o", lw=1.5,
                      label=f"Robot {i + 1}") for i in range(result["num_robots"])]
    handles.append(Line2D([0], [0], color=ACTOR_COLOR, marker="o", lw=0,
                          label="Dynamic obstacle"))
    handles.append(Line2D([0], [0], color=STATIC_COLOR, marker="o", lw=0,
                          label="Static obstacle"))
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.9)


def render(key, agent, fps=10):
    result = run_mixed_episode(agent, MIXED_SCENARIOS[key], device="cpu")
    trajs = [np.array(t) for t in result["robot_trajectories"]]
    actors = [np.array(t) for t in result["actor_trajectories"]]
    n = max(len(t) for t in trajs)

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#FAFAFA")
    frames = []
    for k in range(n):
        _draw_frame(ax, result, k, fps, n)
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)

    mp4 = os.path.join(VID_DIR, f"mixed_{key}.mp4")
    gif = os.path.join(VID_DIR, f"mixed_{key}.gif")
    with imageio.get_writer(mp4, fps=fps, codec="libx264", quality=8,
                            pixelformat="yuv420p") as writer:
        for frame in frames:
            writer.append_data(frame)
    imageio.mimsave(gif, frames, fps=fps, loop=0)

    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("robot_trajectories", "actor_trajectories",
                                   "obstacles", "starts", "goals")}, indent=2))
    print(f"  -> {mp4}\n  -> {gif}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DEFAULT_MIXED_ORDER), default=None)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(VID_DIR, exist_ok=True)
    agent = Agent(device=torch.device("cpu"))
    keys = [args.only] if args.only else list(DEFAULT_MIXED_ORDER)
    records = []
    for key in keys:
        print(f"\n=== {key} ===")
        r = render(key, agent, fps=args.fps)
        records.append({k: v for k, v in r.items()
                        if k not in ("robot_trajectories", "actor_trajectories",
                                     "obstacles", "starts", "goals")})
    out = os.path.join(THIS_DIR, "mixed_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"scenes": records}, f, indent=2)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
