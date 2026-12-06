#!/usr/bin/env python3
"""Render the three dynamic-obstacle clips in the exact style of scenario A.

The static video ``videos/scenario_A_static_single.gif`` is produced by
``render_videos._render_single``: 8x8 figure, beige axes, 100 gray static
circles, red 36-beam LiDAR, royal-blue robot, lime trail, navy start square and
red goal star.  These three clips reuse the same map, start, goal, renderer
helpers, colors and frame rate.  The only added element is a set of orange
moving obstacles.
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
import render_videos as rv  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
ACTOR_COLOR = "#E65100"


def _draw_actors(ax, actors, k):
    artists = []
    for traj in actors:
        traj = np.asarray(traj)
        lo = max(0, k - 18)
        line, = ax.plot(traj[lo:k + 1, 0], traj[lo:k + 1, 1], "--", lw=0.8,
                        color=ACTOR_COLOR, alpha=0.55, zorder=3)
        artists.append(line)
        p = traj[k]
        patch = Circle(p, 0.30, facecolor=ACTOR_COLOR, edgecolor="black",
                       lw=0.6, zorder=6)
        ax.add_patch(patch)
        artists.append(patch)
        ann = ax.annotate("", xy=(p[0] + 0.8, p[1]), xytext=(p[0], p[1]),
                          arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
                          zorder=7)
        artists.append(ann)
    return artists


def render(key, agent, fps=10):
    scenario = MIXED_SCENARIOS[key]
    result = run_mixed_episode(agent, scenario, device="cpu")
    ego = np.array(result["robot_trajectories"][0])
    actors = [np.array(t) for t in result["actor_trajectories"]]
    obstacles = result["obstacles"]
    goal = np.array(result["goals"][0])
    start = ego[0]

    fig, ax = rv._new_figure()
    rv._draw_obstacles(ax, obstacles)
    ax.plot(*goal, marker="*", ms=15, color="red", linestyle="None", zorder=4)
    ax.plot(*start, marker="s", ms=8, color="navy", linestyle="None", zorder=4)
    trail_line, = ax.plot([], [], "-", lw=1.5, color=rv.TRAIL_COLOR, zorder=5)
    robot_dot, = ax.plot([], [], "o", ms=6, color=rv.ROBOT_COLOR, zorder=7)
    ray_lines = [ax.plot([], [], f"{rv.RAY_COLOR}--", lw=0.5, zorder=2)[0]
                 for _ in range(36)]

    frames = []
    actor_artists = []
    for k in range(len(ego)):
        for art in actor_artists:
            art.remove()
        trail = ego[:k + 1]
        trail_line.set_data(trail[:, 0], trail[:, 1])
        robot_dot.set_data([ego[k, 0]], [ego[k, 1]])
        segs = rv._ray_segments(ego[k], goal, obstacles, "cpu")
        for line, seg in zip(ray_lines, segs):
            if seg is not None and len(seg) == 2:
                line.set_data([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]])
            else:
                line.set_data([], [])
        actor_artists = _draw_actors(ax, actors, k)
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))

    plt.close(fig)
    out_base = os.path.join(VID_DIR, f"mixed_{key}")
    rv._write_clips(out_base, frames, fps)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("robot_trajectories", "actor_trajectories",
                                   "obstacles", "starts", "goals")}, indent=2))
    print(f"  -> {out_base}.mp4/.gif")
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
    print("Saved:", out)


if __name__ == "__main__":
    main()
