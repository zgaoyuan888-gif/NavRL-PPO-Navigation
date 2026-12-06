"""Static-scenario A with moving obstacles added.

All three scenes reuse the exact static-obstacle map, robot start, and goal of
scenario A (seed 0).  The only difference between the scenes is the number of
orange moving obstacles.  This is deliberate: the dynamic videos should look
like the same simulation/model as the static video, not a different demo.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import (
    DEFAULT_CFG, build_scenario, clearance, set_seed, GOAL_REACHED_THRESHOLD,
)
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.30
BOUND = 14.0


@dataclass(frozen=True)
class MixedScenario:
    key: str
    title: str
    seed: int
    n_actors: int
    speed: float


MIXED_SCENARIOS = {
    "scene1": MixedScenario("scene1", "6 moving obstacles", 0, 6, 1.2),
    "scene2": MixedScenario("scene2", "10 moving obstacles", 0, 10, 1.2),
    "scene3": MixedScenario("scene3", "15 moving obstacles", 0, 15, 1.2),
}

DEFAULT_MIXED_ORDER = ("scene1", "scene2", "scene3")


def _spawn_actors(rng, obstacles, n, speed, ego_start):
    actors = []
    while len(actors) < n:
        p = rng.uniform(-BOUND, BOUND, 2)
        if np.linalg.norm(p - ego_start) < 3.0:
            continue
        if clearance(p, obstacles) < ACTOR_RADIUS + 0.35:
            continue
        ang = rng.uniform(0.0, 2.0 * np.pi)
        actors.append([p, np.array([np.cos(ang), np.sin(ang)]) * speed])
    return actors


def _move_actor(actor, obstacles, dt):
    p, v = actor
    nxt = p + v * dt
    hit = any(np.hypot(nxt[0] - ox, nxt[1] - oy) < orad + ACTOR_RADIUS
              for ox, oy, orad in obstacles)
    if hit:
        actor[1] = -v
        return
    actor[0] = nxt
    for k in (0, 1):
        if actor[0][k] > BOUND:
            actor[0][k] = 2.0 * BOUND - actor[0][k]
            actor[1][k] *= -1
        elif actor[0][k] < -BOUND:
            actor[0][k] = -2.0 * BOUND - actor[0][k]
            actor[1][k] *= -1


def run_mixed_episode(agent, scenario, cfg=None, device="cpu"):
    """One robot on the scenario-A map, with moving actors added."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    # Exact same map / start / goal as the static scenario A, seed 0.
    obstacles, start, goal = build_scenario(scenario.seed, cfg)
    set_seed(scenario.seed)
    rng = np.random.default_rng(1000 + scenario.seed * 31 + scenario.n_actors)

    pos = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)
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
            _move_actor(actor, obstacles, cfg["dt"])
        for i, actor in enumerate(actors):
            actor_traj[i].append(actor[0].copy())

        c_static = clearance(pos, obstacles)
        c_actor = min((np.linalg.norm(pos - a[0]) - ACTOR_RADIUS for a in actors),
                      default=float("inf"))
        min_clear = min(min_clear, c_static, c_actor)
        if c_static < 0.0 or c_actor < 0.0:
            collision = True
            break
        if np.linalg.norm(goal - pos) < GOAL_REACHED_THRESHOLD:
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
        reached=int(success),
        num_robots=1,
        num_actors=len(actors),
        num_static=len(obstacles),
        actor_speed=scenario.speed,
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        min_clearance=round(float(min_clear), 3),
        path_length=round(path_length, 3),
        robot_trajectories=[ego_traj.tolist()],
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
        starts=[start.tolist()],
        goals=[goal.tolist()],
        obstacles=[list(o) for o in obstacles],
    )
