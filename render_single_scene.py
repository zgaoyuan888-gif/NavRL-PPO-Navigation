#!/usr/bin/env python3
"""Render dynamic video 1: one robot, static scenario A + 6 moving obstacles.

The figure, axes background, colors, 100 static circles and 36 LiDAR rays are
taken directly from ``render_videos._render_single`` so this clip matches the
static video.  The only addition is six plain orange balls (r = 0.5 m); there
are no trails and no arrows.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from matplotlib.patches import Circle

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(THIS_DIR, "src", "scripts"),
           os.path.join(THIS_DIR, "src", "quick-demos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import render_videos as rv  # noqa: E402
from single_scene import SCENE, run_single_scene  # noqa: E402
from agent import Agent  # noqa: E402

ACTOR_COLOR = "#FB8C00"


def render(agent, fps=10):
    result = run_single_scene(agent, SCENE, device="cpu")
    ego = np.array(result["ego_trajectory"])
    actors = [np.array(t) for t in result["actor_trajectories"]]
    obstacles = result["obstacles"]
    goal = np.array(result["goal"])

    fig, ax = rv._new_figure()
    rv._draw_obstacles(ax, obstacles)
    ax.plot(*goal, marker="*", ms=15, color="red", linestyle="None", zorder=4)
    ax.plot(*ego[0], marker="s", ms=8, color="navy", linestyle="None", zorder=4)
    trail_line, = ax.plot([], [], "-", lw=1.5, color=rv.TRAIL_COLOR, zorder=5)
    robot_dot, = ax.plot([], [], "o", ms=6, color=rv.ROBOT_COLOR, zorder=7)
    ray_lines = [ax.plot([], [], f"{rv.RAY_COLOR}--", lw=0.5, zorder=2)[0]
                 for _ in range(36)]
    actor_patches = []
    for _ in actors:
        patch = Circle((0, 0), 0.50, facecolor=ACTOR_COLOR, edgecolor="none",
                       zorder=5)
        ax.add_patch(patch)
        actor_patches.append(patch)

    frames = []
    for k in range(len(ego)):
        trail_line.set_data(ego[:k + 1, 0], ego[:k + 1, 1])
        robot_dot.set_data([ego[k, 0]], [ego[k, 1]])
        segs = rv._ray_segments(ego[k], goal, obstacles, "cpu")
        for line, seg in zip(ray_lines, segs):
            if seg is not None and len(seg) == 2:
                line.set_data([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]])
            else:
                line.set_data([], [])
        for i, traj in enumerate(actors):
            idx = min(k, len(traj) - 1)
            actor_patches[i].center = traj[idx]
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))

    plt_close(fig)
    out_base = os.path.join(THIS_DIR, "videos", "scenario_E_single_dynamic")
    rv._write_clips(out_base, frames, fps)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("ego_trajectory", "actor_trajectories",
                                   "obstacles")}, indent=2))
    print(f"  -> {out_base}.mp4/.gif")
    return result


def plt_close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    agent = Agent(device=torch.device("cpu"))
    result = render(agent, fps=args.fps)
    rec = {k: v for k, v in result.items()
           if k not in ("ego_trajectory", "actor_trajectories", "obstacles")}
    with open(os.path.join(THIS_DIR, "single_results.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print("Saved: single_results.json")


if __name__ == "__main__":
    main()
