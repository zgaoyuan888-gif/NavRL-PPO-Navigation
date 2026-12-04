#!/usr/bin/env python3
"""Render the three independent moving-obstacle videos.

Outputs (overwritten):
    videos/dynamic_single.mp4 / .gif   one crossing actor
    videos/dynamic_pair.mp4   / .gif   two actors, opposite directions
    videos/dynamic_crowd.mp4  / .gif   four actors crossing

The ego robot is the released NavRL policy; the orange circles are free-moving
actors fed to the policy through ``get_dyn_obs_state()``.  There are no static
obstacles in these three clips, so the moving obstacles are unambiguous.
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

from dynamic_obstacles import (  # noqa: E402
    DEFAULT_DYNAMIC_ORDER, DYNAMIC_SCENARIOS, run_dynamic_episode,
)
from agent import Agent  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
EGO_COLOR = "#1565C0"
ACTOR_COLOR = "#E65100"
START_COLOR = "#2E7D32"
GOAL_COLOR = "#C62828"


def _draw_frame(ax, ego_traj, actor_trajs, radii, k, title, fps):
    ax.clear()
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_aspect("equal")
    ax.set_facecolor("#FDF6E3")
    ax.grid(True, color="#D8CFC0", linewidth=0.4, alpha=0.7)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title, fontsize=13, fontweight="bold")

    ax.plot(ego_traj[0, 0], ego_traj[0, 1], "s", ms=8, color=START_COLOR,
            label="start", zorder=4)
    ax.plot(ego_traj[-1, 0], ego_traj[-1, 1], "*", ms=15, color=GOAL_COLOR,
            label="goal", zorder=4)

    for i, traj in enumerate(actor_trajs):
        traj = np.asarray(traj)
        ax.plot(traj[:k + 1, 0], traj[:k + 1, 1], "--", lw=1.2,
                color=ACTOR_COLOR, alpha=0.55, zorder=2)
        p = traj[k]
        ax.add_patch(Circle(p, radii[i], facecolor=ACTOR_COLOR, edgecolor="black",
                            alpha=0.9, zorder=5))
        # Velocity arrow (all actors move horizontally).
        ax.annotate("", xy=(p[0] + 0.9, p[1]), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
                    zorder=6)

    ego = ego_traj[:k + 1]
    ax.plot(ego[:, 0], ego[:, 1], "-", lw=2.0, color=EGO_COLOR,
            label="ego robot", zorder=3)
    ax.plot(ego[k, 0], ego[k, 1], "o", ms=9, color=EGO_COLOR,
            markeredgecolor="white", zorder=7)

    # Running minimum clearance to the actor surfaces.
    clear = min(
        np.linalg.norm(ego[k] - np.asarray(t)[k]) - radii[i]
        for i, t in enumerate(actor_trajs)
    )
    ax.text(-19.2, 18.4, f"t = {k / fps:5.1f} s   min clearance = {clear:4.2f} m",
            fontsize=10, color="#333333")
    ax.text(-19.2, -19.3, "orange = independent moving obstacle   blue = ego robot",
            fontsize=9, color="#555555")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)


def render(scenario_key, agent, seed=0, fps=10):
    scenario = DYNAMIC_SCENARIOS[scenario_key]
    result = run_dynamic_episode(agent, scenario, seed=seed, device="cpu")
    ego = np.array(result["ego_trajectory"])
    actors = [np.array(t) for t in result["actor_trajectories"]]
    radii = [a.radius for a in scenario.actors]
    n = min(len(ego), min(len(t) for t in actors))

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#FDF6E3")
    frames = []
    for k in range(n):
        _draw_frame(ax, ego, actors, radii, k, scenario.title, fps)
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
                      if k not in ("ego_trajectory", "actor_trajectories")},
                     indent=2))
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
        render(key, agent, seed=0, fps=args.fps)


if __name__ == "__main__":
    main()
