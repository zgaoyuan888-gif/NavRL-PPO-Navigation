#!/usr/bin/env python3
"""Re-render the per-scenario demo clips from the headless evaluation.

This script replays the deterministic episodes produced by
``run_hw_eval.py`` / ``src/scripts/navrl_headless.py`` and writes the
MP4 and GIF previews into ``videos/``. It does not change the policy,
the environment or any recorded metric; it only renders trajectories
that the headless harness already computed.

Usage:
    python render_videos.py            # render scenarios A, B, C
    python render_videos.py --fps 10   # frame rate (default 10)

Outputs (overwritten):
    videos/scenario_A_static_single.mp4 / .gif
    videos/scenario_B_multi4.mp4 / .gif
    videos/scenario_C_multi5.mp4 / .gif
"""
import os, sys, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import imageio

# --- Repo-relative import paths (no machine-specific absolute paths) ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(THIS_DIR, "src", "scripts")
DEMO_DIR = os.path.join(THIS_DIR, "src", "quick-demos")
for _p in (SCRIPTS_DIR, DEMO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from navrl_headless import (  # noqa: E402
    run_single, run_multi_robot, DEFAULT_CFG,
)
from utils import get_ray_cast  # noqa: E402
from agent import Agent  # noqa: E402

VID_DIR = os.path.join(THIS_DIR, "videos")
os.makedirs(VID_DIR, exist_ok=True)

ROBOT_COLOR = "royalblue"
TRAIL_COLOR = "lime"
RAY_COLOR = "r"


def _new_figure():
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor('#fefcfb')
    ax.set_facecolor('#fdf6e3')
    ax.set_xlim(-DEFAULT_CFG["map_half_size"], DEFAULT_CFG["map_half_size"])
    ax.set_ylim(-DEFAULT_CFG["map_half_size"], DEFAULT_CFG["map_half_size"])
    ax.set_aspect('equal')
    return fig, ax


def _draw_obstacles(ax, obstacles):
    for o in obstacles:
        ax.add_patch(Circle((o[0], o[1]), o[2], color='gray', alpha=0.6))


def _ray_segments(pos, goal, obstacles, device):
    target_dir = goal - pos
    _, _, segs = get_ray_cast(
        pos, obstacles,
        max_range=DEFAULT_CFG["max_ray_length"],
        hres_deg=DEFAULT_CFG["hres_deg"],
        vfov_angles_deg=DEFAULT_CFG["vfov_angles_deg"],
        start_angle_deg=np.degrees(np.arctan2(target_dir[1], target_dir[0])),
        device=device)
    return segs


def _render_single(agent, seed, out_base, device, fps):
    """Scenario A: one robot, static obstacles only."""
    r = run_single(agent, seed=seed, device=device)
    traj = np.array(r["trajectory"])
    obstacles = r["obstacles"]
    goal = np.array(r["goal"])
    start = traj[0]

    fig, ax = _new_figure()
    _draw_obstacles(ax, obstacles)
    trail_line, = ax.plot([], [], '-', lw=1.5, color=TRAIL_COLOR)
    robot_dot, = ax.plot([], [], 'o', ms=6, color=ROBOT_COLOR, zorder=5)
    ax.plot(*goal, marker='*', ms=15, color='red', linestyle='None')
    ax.plot(*start, marker='s', ms=8, color='navy', linestyle='None', zorder=3)
    ray_lines = [ax.plot([], [], f'{RAY_COLOR}--', lw=0.5)[0]
                 for _ in range(36)]

    frames = []
    for k in range(len(traj)):
        trail = traj[:k + 1]
        trail_line.set_data(trail[:, 0], trail[:, 1])
        robot_dot.set_data([traj[k, 0]], [traj[k, 1]])
        segs = _ray_segments(traj[k], goal, obstacles, device)
        for line, seg in zip(ray_lines, segs):
            if seg is not None and len(seg) == 2:
                line.set_data([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]])
            else:
                line.set_data([], [])
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))

    plt.close(fig)
    _write_clips(out_base, frames, fps)
    print(f"  scenario A: {len(frames)} frames -> {out_base}.mp4/.gif")


def _render_multi(agent, seed, num_robots, out_base, device, fps):
    """Scenarios B / C: peer robots = dynamic obstacles."""
    r = run_multi_robot(agent, seed=seed, num_robots=num_robots, device=device)
    trajs = [np.array(t) for t in r["trajectories"]]
    obstacles = r["obstacles"]
    goals = [np.array(g) for g in r["goals"]]
    n_frames = min(len(t) for t in trajs)
    colors = [ROBOT_COLOR, '#8E24AA', '#00897B', '#F4511E', '#5C6BC0']

    fig, ax = _new_figure()
    _draw_obstacles(ax, obstacles)
    trail_lines, robot_dots = [], []
    for i in range(num_robots):
        trail_lines.append(ax.plot([], [], '-', lw=1.5, color=colors[i])[0])
        robot_dots.append(ax.plot([], [], 'o', ms=6, color=colors[i], zorder=5)[0])
        ax.plot(*goals[i], marker='*', ms=12, color=colors[i], linestyle='None')

    frames = []
    for k in range(n_frames):
        for i in range(num_robots):
            trail = trajs[i][:k + 1]
            trail_lines[i].set_data(trail[:, 0], trail[:, 1])
            robot_dots[i].set_data([trail[k, 0]], [trail[k, 1]])
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))

    plt.close(fig)
    _write_clips(out_base, frames, fps)
    print(f"  scenario {out_base.rsplit('scenario_', 1)[-1][0]}: {len(frames)} frames "
          f"-> {out_base}.mp4/.gif")


def _write_clips(out_base, frames, fps):
    mp4 = f"{out_base}.mp4"
    gif = f"{out_base}.gif"
    with imageio.get_writer(mp4, fps=fps, codec='libx264',
                            quality=8, pixelformat='yuv420p') as w:
        for fr in frames:
            w.append_data(fr[..., :3])
    imageio.mimsave(gif, frames, fps=fps, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fps', type=int, default=10)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")
    agent = Agent(device=torch.device(dev))

    _render_single(agent, seed=0,
                   out_base=os.path.join(VID_DIR, "scenario_A_static_single"),
                   device=dev, fps=args.fps)
    _render_multi(agent, seed=0, num_robots=4,
                  out_base=os.path.join(VID_DIR, "scenario_B_multi4"),
                  device=dev, fps=args.fps)
    _render_multi(agent, seed=1000, num_robots=5,
                  out_base=os.path.join(VID_DIR, "scenario_C_multi5"),
                  device=dev, fps=args.fps)
    print("Done.")


if __name__ == "__main__":
    main()
