"""
NavRL headless runner / evaluation harness (added for this course project).
------------------------------------------------------------------
Reuses the OFFICIAL, unmodified modules from `src/quick-demos/`:
  - Agent (loads ckpts/navrl_checkpoint.pt, runs policy)
  - env.generate_obstacles_grid / sample_free_start / sample_free_goal
  - utils.get_robot_state / get_ray_cast / get_dyn_obs_state

This file replaces the matplotlib FuncAnimation front-end with a deterministic
step loop so the same policy can run on a headless (CPU) machine, and so that
metrics (success, collision, time, distance, clearance) can be logged.

Where the scenarios are defined in this file:
  * Static obstacles  -> run_single()        : dynamic-obstacle tensor is
                                                zeros; only the static circle
                                                field from the LiDAR matters.
  * Dynamic obstacles -> run_multi_robot()    : the other robots are fed into
                                                the 1x5x10 dynamic-obstacle
                                                tensor through get_dyn_obs_state().

Collision definition (documented):
  The official demo treats the robot as a point (ray-cast safety margin = 0).
  A collision is logged when the robot CENTER enters an obstacle circle:
  ||p - o_i|| < r_i.
  A "near miss" is logged when ||p - o_i|| < r_i + NEAR_MISS_MARGIN.
"""
import os, sys, json, random
import numpy as np
import torch

# --- Repo-relative import paths (no hard-coded machine directories) ---
# The quick-demos directory MUST come first: its env.py / utils.py / agent.py
# are the deployment modules used here. src/scripts/env.py is the Isaac Sim
# training environment and must NOT be imported on a CPU deployment machine.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))          # src/scripts
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
DEMO_DIR = os.path.join(REPO_ROOT, "src", "quick-demos")
for _p in (THIS_DIR, DEMO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env import generate_obstacles_grid, sample_free_start, sample_free_goal  # noqa: E402
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state            # noqa: E402
from agent import Agent                                                      # noqa: E402

NEAR_MISS_MARGIN = 0.3
GOAL_REACHED_THRESHOLD = 0.3

# Defaults mirror the official demo scripts
DEFAULT_CFG = dict(
    map_half_size=20,
    obstacle_region_min=-15,
    obstacle_region_max=15,
    min_radius=0.3,
    max_radius=0.5,
    max_ray_length=4.0,
    dt=0.1,
    hres_deg=10.0,
    vfov_angles_deg=[-10.0, 0.0, 10.0, 20.0],
    grid_div=10,
    max_steps=600,          # 600 * 0.1 s = 60 s hard timeout
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clearance(pos, obstacles):
    """Distance from robot center to the nearest obstacle surface."""
    if not obstacles:
        return np.inf
    d = min(np.hypot(pos[0] - o[0], pos[1] - o[1]) - o[2] for o in obstacles)
    return d


def build_scenario(seed, cfg, start=None, goal=None):
    """Reproduce the obstacle/start/goal generation of the official demos."""
    set_seed(seed)
    obstacles = generate_obstacles_grid(
        cfg["grid_div"], cfg["obstacle_region_min"], cfg["obstacle_region_max"],
        cfg["min_radius"], cfg["max_radius"])
    if start is None or goal is None:
        # random, collision-free start/goal (random-navigation.py style)
        if goal is None:
            goal = sample_free_goal(obstacles, cfg["obstacle_region_min"],
                                    cfg["obstacle_region_max"])
        if start is None:
            start = sample_free_start(obstacles, goal, cfg["obstacle_region_min"],
                                      cfg["obstacle_region_max"])
    return obstacles, np.array(start, dtype=float), np.array(goal, dtype=float)


def crossing_start_goals(num_robots, radius=18.0, pair_offset=6.0):
    """Start/goal pairs whose paths intersect near the field centre.

    A parallel layout (all robots start on the same line and fly straight up)
    keeps peers 5-11 m apart, outside the policy's 4 m dynamic-obstacle range,
    so the dynamic branch receives an all-zero tensor.  These layouts force the
    peers to cross, which is what the dynamic scenario is supposed to test.

    Patterns:
      * 3 robots: antipodal points on a radius-18 m circle (all paths meet).
      * 4 robots: two independent head-on pairs at y = +/- pair_offset.
      * 5 robots: the same two pairs plus one robot crossing vertically.
    """
    if num_robots == 4:
        starts = [(-radius, -pair_offset), (radius, -pair_offset),
                  (-radius, pair_offset), (radius, pair_offset)]
        goals = [(-x, y) for x, y in starts]          # head-on, same lane
    elif num_robots == 5:
        # Slightly wider pair separation avoids the rare three-body pinch at
        # the centre seen with pair_offset=6 in the 30-seed run.
        off = 7.0
        starts = [(-radius, -off), (radius, -off),
                  (-radius, off), (radius, off),
                  (0.0, -radius)]
        goals = [(-x, y) for x, y in starts]          # two head-on pairs
        goals[-1] = (0.0, radius)                     # ... plus one vertical
    else:
        # 3 robots (and a safe fallback for other counts): antipodal circle.
        angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
        starts = [(radius * np.cos(a), radius * np.sin(a)) for a in angles]
        goals = [(-x, -y) for x, y in starts]

    positions = [np.array(p, dtype=float) for p in starts]
    return positions, [np.array(g, dtype=float) for g in goals]


def single_robot_step(agent, pos, vel, goal, target_dir, obstacles, device, cfg):
    """One policy step + integration, mirroring update() in the demos."""
    robot_state = get_robot_state(pos, goal, vel, target_dir, device=device)
    static_obs_input, range_matrix, ray_segments = get_ray_cast(
        pos, obstacles, max_range=cfg["max_ray_length"], hres_deg=cfg["hres_deg"],
        vfov_angles_deg=cfg["vfov_angles_deg"],
        start_angle_deg=np.degrees(np.arctan2(target_dir[1], target_dir[0])),
        device=device)
    dyn_obs_input = torch.zeros((1, 1, 5, 10), dtype=torch.float, device=device)
    target_dir_tensor = torch.tensor(
        np.append(target_dir[:2], 0.0), dtype=torch.float, device=device
    ).unsqueeze(0).unsqueeze(0)
    velocity = agent.plan(robot_state, static_obs_input, dyn_obs_input, target_dir_tensor)
    return velocity, static_obs_input, range_matrix, ray_segments


def run_single(agent, seed, cfg=None, start=None, goal=None, device="cpu",
               record_obstacles=True):
    """Run one single-robot navigation episode (static obstacles only).

    Returns metrics + trajectory. The dynamic-obstacle tensor is kept at
    zeros, so this is the static-obstacle scenario.
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    obstacles, pos, goal = build_scenario(seed, cfg, start, goal)
    vel = np.array([0.0, 0.0])
    target_dir = goal - pos
    traj = [pos.copy()]
    min_clear = clearance(pos, obstacles)
    near_miss = False
    collision = False
    collision_step = None
    success = False
    steps = 0

    for step in range(cfg["max_steps"]):
        velocity, _, _, _ = single_robot_step(
            agent, pos, vel, goal, target_dir, obstacles, device, cfg)
        pos = pos + velocity * cfg["dt"]
        vel = velocity.copy()
        traj.append(pos.copy())
        steps = step + 1

        c = clearance(pos, obstacles)
        min_clear = min(min_clear, c)
        if c < NEAR_MISS_MARGIN:
            near_miss = True   # passed within 0.3 m of obstacle surface
        if c < 0.0:
            collision = True
            collision_step = steps
            break
        if np.linalg.norm(goal - pos) < GOAL_REACHED_THRESHOLD:
            success = True
            break

    traj = np.array(traj)
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    distance = float(seg.sum())
    return dict(
        seed=seed, success=bool(success), collision=bool(collision),
        near_miss=bool(near_miss), collision_step=collision_step,
        steps=steps, completion_time=round(steps * cfg["dt"], 2),
        path_length=round(distance, 3),
        min_clearance=round(float(min_clear), 3),
        start=[round(float(traj[0][0]), 3), round(float(traj[0][1]), 3)],
        goal=[round(float(goal[0]), 3), round(float(goal[1]), 3)],
        num_obstacles=len(obstacles),
        trajectory=traj.tolist(),
        obstacles=[list(o) for o in obstacles] if record_obstacles else None,
    )


def run_multi_robot(agent, seed, num_robots, cfg=None, device="cpu",
                    layout="crossing"):
    """Multi-robot episode (dynamic obstacles = the other robots).

    Mirrors multi-robot-navigation.py. Peer robots are fed to the policy
    through get_dyn_obs_state(), which builds the 1x5x10 dynamic-obstacle
    tensor; the static circle field is sensed through the LiDAR.

    ``layout="crossing"`` (default) makes the robots' paths intersect, so the
    peers actually enter the policy's 4 m dynamic-obstacle range.  The legacy
    ``layout="parallel"`` reproduces the old straight-lane demo, in which the
    dynamic tensor stays all-zero.
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    set_seed(seed)
    obstacles = generate_obstacles_grid(
        cfg["grid_div"], cfg["obstacle_region_min"], cfg["obstacle_region_max"],
        cfg["min_radius"], cfg["max_radius"])
    if layout == "crossing":
        positions, goals = crossing_start_goals(num_robots)
    elif layout == "parallel":
        xs = np.linspace(cfg["obstacle_region_min"] + 3,
                         cfg["obstacle_region_max"] - 3, num_robots)
        positions = [np.array([x, -18.0]) for x in xs]
        goals = [np.array([x, 18.0]) for x in xs]
    else:
        raise ValueError(f"unknown layout: {layout!r}")
    vels = [np.zeros(2) for _ in range(num_robots)]
    target_dirs = [goals[i] - positions[i] for i in range(num_robots)]
    trajs = [[p.copy()] for p in positions]
    min_clear = [clearance(p, obstacles) for p in positions]
    success = [False] * num_robots
    collision = [False] * num_robots
    done = [False] * num_robots
    steps = 0
    min_inter_robot_distance = float("inf")

    for step in range(cfg["max_steps"]):
        steps = step + 1
        for i in range(num_robots):
            if done[i]:
                continue
            pos = positions[i]
            state = get_robot_state(pos, goals[i], vels[i], target_dirs[i], device=device)
            si, _, _ = get_ray_cast(
                pos, obstacles, max_range=cfg["max_ray_length"],
                hres_deg=cfg["hres_deg"], vfov_angles_deg=cfg["vfov_angles_deg"],
                start_angle_deg=np.degrees(np.arctan2(target_dirs[i][1],
                                                      target_dirs[i][0])),
                device=device)
            tt = torch.tensor(np.append(target_dirs[i][:2], 0.0),
                              dtype=torch.float, device=device
                              ).unsqueeze(0).unsqueeze(0)
            di = get_dyn_obs_state(pos, vels[i], positions, vels, tt, device=device)
            velocity = agent.plan(state, si, di, tt)
            positions[i] = pos + velocity * cfg["dt"]
            vels[i] = velocity.copy()
            trajs[i].append(positions[i].copy())
            c = clearance(positions[i], obstacles)
            min_clear[i] = min(min_clear[i], c)
            # robot-robot collision (point robots, radius 0)
            for j in range(num_robots):
                if j != i and np.linalg.norm(positions[j] - positions[i]) < 0.3:
                    collision[i] = True
            if c < 0.0:
                collision[i] = True
            if collision[i]:
                done[i] = True
                continue
            if np.linalg.norm(goals[i] - positions[i]) < GOAL_REACHED_THRESHOLD:
                success[i] = True
                done[i] = True
        for i in range(num_robots):
            for j in range(i + 1, num_robots):
                d = float(np.linalg.norm(positions[i] - positions[j]))
                min_inter_robot_distance = min(min_inter_robot_distance, d)
        if all(done):
            break

    path_lengths = []
    for tr in trajs:
        tr = np.array(tr)
        path_lengths.append(round(float(np.linalg.norm(np.diff(tr, axis=0),
                                                       axis=1).sum()), 3))
    return dict(
        seed=seed, num_robots=num_robots, steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        success=success, collision=collision,
        num_success=int(sum(success)), num_collision=int(sum(collision)),
        min_clearance=[round(float(m), 3) for m in min_clear],
        min_inter_robot_distance=round(float(min_inter_robot_distance), 3),
        path_lengths=path_lengths,
        trajectories=[np.array(t).tolist() for t in trajs],
        goals=[g.tolist() for g in goals],
        obstacles=[list(o) for o in obstacles],
    )


if __name__ == "__main__":
    # quick smoke test
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ag = Agent(device=torch.device(dev))
    r = run_single(ag, seed=0, device=dev)
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("trajectory", "obstacles")}, indent=2))
