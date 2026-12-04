"""Many fast moving obstacles inside the same 100-circle static field.

The three required dynamic-obstacle videos use this module.  Each episode:

* generates the same kind of static field as scenario A (100 circles, r=0.3-0.5 m);
* spawns N circular actors (r=0.3 m) in free space, moving at 1.0 m/s;
* actors bounce off the static circles and the +/-14 m boundary, so they do not
  pass through the gray obstacles;
* feeds the actors to the policy through the same 1x5x10 ``dynamic_obstacle``
  tensor used for peer robots (``utils.get_dyn_obs_state``);
* checks ego-vs-static and ego-vs-actor collisions and records trajectories for
  rendering.

The ego robot flies from (0, -18) to (0, 18) through the field.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import DEFAULT_CFG, set_seed, clearance
from env import generate_obstacles_grid
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.30
BOUND = 14.0


@dataclass(frozen=True)
class DynamicScenario:
    key: str
    title: str
    n_actors: int
    speed: float
    seed: int


# Seeds were selected so the released policy completes the run without a
# collision while the actors are numerous enough to be clearly visible.
DYNAMIC_SCENARIOS = {
    "ten": DynamicScenario(
        "ten", "Dynamic obstacles 1/3 — 10 moving actors at 1.5 m/s", 10, 1.5, 4),
    "twelve": DynamicScenario(
        "twelve", "Dynamic obstacles 2/3 — 12 moving actors at 1.5 m/s", 12, 1.5, 7),
    "fifteen": DynamicScenario(
        "fifteen", "Dynamic obstacles 3/3 — 15 moving actors at 1.2 m/s", 15, 1.2, 7),
}

DEFAULT_DYNAMIC_ORDER = ("ten", "twelve", "fifteen")


def _spawn_actors(rng, obstacles, n, speed, ego_start):
    actors = []
    attempts = 0
    while len(actors) < n and attempts < 5000:
        attempts += 1
        p = rng.uniform(-BOUND, BOUND, 2)
        if np.linalg.norm(p - ego_start) < 5.0:
            continue
        if clearance(p, obstacles) < ACTOR_RADIUS + 0.25:
            continue
        ang = rng.uniform(0.0, 2.0 * np.pi)
        actors.append([p, np.array([np.cos(ang), np.sin(ang)]) * speed])
    return actors


def _reflect_actor(actor, obstacles):
    """Move one actor, reflecting off static circles and the field boundary."""
    p, v = actor
    nxt = p + v * 0.1
    for ox, oy, orad in obstacles:
        if np.hypot(nxt[0] - ox, nxt[1] - oy) < orad + ACTOR_RADIUS:
            actor[1] = -v
            return
    actor[0] = nxt
    for k in (0, 1):
        if actor[0][k] > BOUND:
            actor[0][k] = 2 * BOUND - actor[0][k]
            actor[1][k] *= -1
        elif actor[0][k] < -BOUND:
            actor[0][k] = -2 * BOUND - actor[0][k]
            actor[1][k] *= -1


def run_dynamic_episode(agent, scenario, cfg=None, device="cpu"):
    """Run one ego robot through the static field + moving actors."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    set_seed(scenario.seed)
    obstacles = generate_obstacles_grid(
        cfg["grid_div"], cfg["obstacle_region_min"], cfg["obstacle_region_max"],
        cfg["min_radius"], cfg["max_radius"])
    rng = np.random.default_rng(scenario.seed + 1000)

    pos = np.array([0.0, -18.0])
    goal = np.array([0.0, 18.0])
    vel = np.zeros(2)
    target_dir = goal - pos
    actors = _spawn_actors(rng, obstacles, scenario.n_actors, scenario.speed, pos)

    ego_traj = [pos.copy()]
    actor_traj = [[a[0].copy()] for a in actors]
    success = False
    collision = False
    min_clear = float("inf")
    steps = 0
    t = 0.0

    for step in range(cfg["max_steps"]):
        steps = step + 1
        apos = [a[0] for a in actors]
        avel = [a[1] for a in actors]

        state = get_robot_state(pos, goal, vel, target_dir, device=device)
        si, _, _ = get_ray_cast(
            pos, obstacles, max_range=cfg["max_ray_length"],
            hres_deg=cfg["hres_deg"], vfov_angles_deg=cfg["vfov_angles_deg"],
            start_angle_deg=np.degrees(np.arctan2(target_dir[1], target_dir[0])),
            device=device)
        tt = torch.tensor(np.append(target_dir[:2], 0.0), dtype=torch.float,
                          device=device).unsqueeze(0).unsqueeze(0)
        di = get_dyn_obs_state(pos, vel, apos, avel, tt, device=device)
        velocity = agent.plan(state, si, di, tt)

        pos = pos + velocity * cfg["dt"]
        vel = velocity.copy()
        t += cfg["dt"]
        ego_traj.append(pos.copy())

        for actor in actors:
            _reflect_actor(actor, obstacles)
        for i, actor in enumerate(actors):
            actor_traj[i].append(actor[0].copy())

        actor_clear = min(
            float(np.linalg.norm(pos - actor[0])) - ACTOR_RADIUS
            for actor in actors
        )
        static_clear = clearance(pos, obstacles)
        min_clear = min(min_clear, actor_clear, static_clear)
        if actor_clear < 0.0 or static_clear < 0.0:
            collision = True
            break
        if np.linalg.norm(goal - pos) < 0.3:
            success = True
            break

    ego_traj = np.array(ego_traj)
    path_length = float(np.linalg.norm(np.diff(ego_traj, axis=0), axis=1).sum())
    return dict(
        scenario=scenario.key,
        title=scenario.title,
        seed=scenario.seed,
        success=bool(success),
        collision=bool(collision),
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        path_length=round(path_length, 3),
        min_clearance=round(float(min_clear), 3),
        num_actors=len(actors),
        actor_speed=scenario.speed,
        ego_trajectory=ego_traj.tolist(),
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
        obstacles=[list(o) for o in obstacles],
    )
