#!/usr/bin/env python3
"""Render the two 3-robot videos: pure dynamic and mixed static+dynamic.

The static-only video is the existing ``videos/scenario_A_static_single.gif``.
These two clips use the same reference-style layout for the multi-robot scenes:

    videos/multi_dynamic.gif  3 robots, 0 static, 6 moving obstacles
    videos/multi_mixed.gif    3 robots, 8 static, 8 moving obstacles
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
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(THIS_DIR, "src", "scripts"),
           os.path.join(THIS_DIR, "src", "quick-demos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from multi_scene import SCENES, DEFAULT_ORDER, run_scene  # noqa: E402
from agent import Agent  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
ROBOT_COLORS = ["#1565C0", "#C62828", "#2E7D32"]
ACTOR_COLOR = "#FB8C00"
STATIC_COLOR = "#9E9E9E"


def _idx(traj, k):
    return min(k, len(traj) - 1)


def _draw(ax, result, k, fps):
    ax.clear()
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_aspect("equal")
    ax.set_facecolor("#FAFAFA")
    ax.grid(True, color="#E0E0E0", linewidth=0.5)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")

    robots = [np.array(t) for t in result["robot_trajectories"]]
    actors = [np.array(t) for t in result["actor_trajectories"]]
    goals = [np.array(g) for g in result["goals"]]
    reached = sum(1 for i, t in enumerate(robots)
                  if np.linalg.norm(t[_idx(t, k)] - goals[i]) < 0.3)
    ax.set_title(
        f"{result['title']} — step {k} — Time: {k / fps:.2f}s — reached {reached}/3",
        fontsize=10.5, fontweight="bold")

    for ox, oy, orad in result["obstacles"]:
        ax.add_patch(Circle((ox, oy), orad, facecolor=STATIC_COLOR, alpha=0.75,
                            edgecolor="none", zorder=1))

    for traj in actors:
        aidx = _idx(traj, k)
        lo = max(0, aidx - 12)
        ax.plot(traj[lo:aidx + 1, 0], traj[lo:aidx + 1, 1], "--", lw=0.8,
                color=ACTOR_COLOR, alpha=0.5, zorder=2)
        p = traj[aidx]
        ax.add_patch(Circle(p, 0.30, facecolor=ACTOR_COLOR, edgecolor="black",
                            lw=0.6, zorder=5))
        ax.annotate("", xy=(p[0] + 0.8, p[1]), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
                    zorder=6)

    for i, traj in enumerate(robots):
        color = ROBOT_COLORS[i % len(ROBOT_COLORS)]
        idx = _idx(traj, k)
        ax.plot(traj[:idx + 1, 0], traj[:idx + 1, 1], "-", lw=1.8, color=color,
                alpha=0.9, zorder=3)
        ax.plot(traj[idx, 0], traj[idx, 1], "o", ms=8, color=color,
                markeredgecolor="white", zorder=7)
        ax.plot(goals[i][0], goals[i][1], "*", ms=13, color=color, zorder=4)

    handles = [Line2D([0], [0], color=ROBOT_COLORS[i], marker="o", lw=1.5,
                      label=f"Robot {i + 1}") for i in range(3)]
    handles.append(Line2D([0], [0], color=ACTOR_COLOR, marker="o", lw=0,
                          label="Dynamic obstacle"))
    if result["num_static"]:
        handles.append(Line2D([0], [0], color=STATIC_COLOR, marker="o", lw=0,
                              label="Static obstacle"))
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.9)


def render(key, agent, fps=10):
    result = run_scene(agent, SCENES[key], device="cpu")
    robots = [np.array(t) for t in result["robot_trajectories"]]
    actors = [np.array(t) for t in result["actor_trajectories"]]
    n = max(max(len(t) for t in robots), max(len(t) for t in actors))

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#FAFAFA")
    frames = []
    for k in range(n):
        _draw(ax, result, k, fps)
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)

    mp4 = os.path.join(VID_DIR, f"multi_{key}.mp4")
    gif = os.path.join(VID_DIR, f"multi_{key}.gif")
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
    ap.add_argument("--only", choices=list(DEFAULT_ORDER), default=None)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(VID_DIR, exist_ok=True)
    agent = Agent(device=torch.device("cpu"))
    keys = [args.only] if args.only else list(DEFAULT_ORDER)
    records = []
    for key in keys:
        print(f"\n=== {key} ===")
        r = render(key, agent, fps=args.fps)
        records.append({k: v for k, v in r.items()
                        if k not in ("robot_trajectories", "actor_trajectories",
                                     "obstacles", "starts", "goals")})
    with open(os.path.join(THIS_DIR, "multi_results.json"), "w", encoding="utf-8") as f:
        json.dump({"scenes": records}, f, indent=2)
    print("Saved: multi_results.json")


if __name__ == "__main__":
    main()
