#!/usr/bin/env python3
"""Render the three dense dynamic-obstacle videos.

Each clip uses the same 100-circle static field as scenario A, plus 10/12/15
orange moving actors at 1.0 m/s.  The actors bounce off the static circles and
are fed to the policy through ``get_dyn_obs_state()``.

Outputs (overwritten):
    videos/dynamic_ten.mp4 / .gif
    videos/dynamic_twelve.mp4 / .gif
    videos/dynamic_fifteen.mp4 / .gif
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
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(THIS_DIR, "src", "scripts"),
           os.path.join(THIS_DIR, "src", "quick-demos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dynamic_obstacles import (  # noqa: E402
    DEFAULT_DYNAMIC_ORDER, DYNAMIC_SCENARIOS, run_dynamic_episode,
)
from agent import Agent  # noqa: E402
from utils import get_ray_cast  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
EGO_COLOR = "#1565C0"
ACTOR_COLOR = "#E65100"
START_COLOR = "#2E7D32"
GOAL_COLOR = "#C62828"
STATIC_COLOR = "#8A8A8A"
RAY_COLOR = "#E53935"


def _rays(pos, obstacles):
    _, _, segments = get_ray_cast(
        pos, obstacles, max_range=4.0, hres_deg=10.0,
        vfov_angles_deg=[-10.0, 0.0, 10.0, 20.0],
        start_angle_deg=0.0, device="cpu")
    return segments


def _draw_frame(ax, ego, actors, radii, obstacles, k, title, fps):
    ax.clear()
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_aspect("equal")
    ax.set_facecolor("#FDF6E3")
    ax.grid(True, color="#D8CFC0", linewidth=0.4, alpha=0.6)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title, fontsize=12, fontweight="bold")

    xs = [o[0] for o in obstacles]
    ys = [o[1] for o in obstacles]
    sizes = [(o[2] * 28.8) ** 2 for o in obstacles]
    ax.scatter(xs, ys, s=sizes, c=STATIC_COLOR, alpha=0.55,
               edgecolors="none", zorder=1)

    segments = _rays(ego[k], obstacles)
    ax.add_collection(LineCollection(
        segments, colors=RAY_COLOR, linewidths=0.45, linestyles="dashed",
        alpha=0.7, zorder=2))

    ax.plot(ego[0, 0], ego[0, 1], "s", ms=8, color=START_COLOR, zorder=4)
    ax.plot(ego[-1, 0], ego[-1, 1], "*", ms=15, color=GOAL_COLOR, zorder=4)

    for i, traj in enumerate(actors):
        traj = np.asarray(traj)
        lo = max(0, k - 15)
        ax.plot(traj[lo:k + 1, 0], traj[lo:k + 1, 1], "--", lw=0.9,
                color=ACTOR_COLOR, alpha=0.5, zorder=3)
        p = traj[k]
        ax.add_patch(Circle(p, radii[i], facecolor=ACTOR_COLOR,
                            edgecolor="black", lw=0.8, alpha=0.9, zorder=6))
        ax.annotate("", xy=(p[0] + 1.0, p[1]), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2),
                    zorder=7)

    ax.plot(ego[:k + 1, 0], ego[:k + 1, 1], "-", lw=2.0, color=EGO_COLOR,
            zorder=5)
    ax.plot(ego[k, 0], ego[k, 1], "o", ms=9, color=EGO_COLOR,
            markeredgecolor="white", zorder=8)

    clear = min(
        np.linalg.norm(ego[k] - np.asarray(t)[k]) - radii[i]
        for i, t in enumerate(actors)
    )
    ax.text(-19.2, 18.4,
            f"t = {k / fps:5.1f} s   {len(actors)} moving actors   "
            f"clearance = {clear:4.2f} m",
            fontsize=10, color="#333333")
    ax.text(-19.2, -19.3,
            "gray = static circles   red = LiDAR   orange = moving actors   blue = ego",
            fontsize=8.5, color="#555555")


def render(scenario_key, agent, fps=10):
    scenario = DYNAMIC_SCENARIOS[scenario_key]
    result = run_dynamic_episode(agent, scenario, device="cpu")
    ego = np.array(result["ego_trajectory"])
    actors = [np.array(t) for t in result["actor_trajectories"]]
    obstacles = result["obstacles"]
    radii = [0.30] * len(actors)
    n = min(len(ego), min(len(t) for t in actors))

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#FDF6E3")
    frames = []
    for k in range(n):
        _draw_frame(ax, ego, actors, radii, obstacles, k, scenario.title, fps)
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)

    mp4 = os.path.join(VID_DIR, f"dynamic_{scenario_key}.mp4")
    gif = os.path.join(VID_DIR, f"dynamic_{scenario_key}.gif")
    with imageio.get_writer(mp4, fps=fps, codec="libx264", quality=8,
                            pixelformat="yuv420p") as writer:
        for frame in frames:
            writer.append_data(frame)
    imageio.mimsave(gif, frames, fps=fps, loop=0)

    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("ego_trajectory", "actor_trajectories",
                                   "obstacles")}, indent=2))
    print(f"  -> {mp4}\n  -> {gif}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DEFAULT_DYNAMIC_ORDER), default=None)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(VID_DIR, exist_ok=True)
    agent = Agent(device=torch.device("cpu"))
    keys = [args.only] if args.only else list(DEFAULT_DYNAMIC_ORDER)
    for key in keys:
        print(f"\n=== {key} ===")
        render(key, agent, fps=args.fps)


if __name__ == "__main__":
    main()
