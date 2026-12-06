"""Dynamic video 1: one robot, static scenario A + moving obstacles.

This is the 1-robot mixed scene.  It uses exactly the static map, start, goal,
renderer and colors of ``scenario_A_static_single`` and adds 6 orange moving
balls (radius 0.5 m).  No trails or arrows are drawn.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import (
    DEFAULT_CFG, build_scenario, set_seed, clearance, GOAL_REACHED_THRESHOLD,
)
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.50
BOUND = 14.0


@dataclass(frozen=True)
class SingleScene:
    key: str = "single"
    title: str = "1 robot + static + 6 dynamic obstacles"
    seed: int = 0
    n_actors: int = 6
    speed: float = 1.2


SCENE = SingleScene()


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


def run_single_scene(agent, scene=SCENE, cfg=None, device="cpu"):
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    obstacles, start, goal = build_scenario(scene.seed, cfg)
    set_seed(scene.seed)
    rng = np.random.default_rng(2000 + scene.seed * 17 + scene.n_actors)
    pos = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)
    vel = np.zeros(2)
    target_dir = goal - pos
    actors = _spawn_actors(rng, obstacles, scene.n_actors, scene.speed, pos)

    ego_traj = [pos.copy()]
    actor_traj = [[a[0].copy()] for a in actors]
    success = False
    collision = False
    min_clear = float("inf")
    steps = 0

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
        ego_traj.append(pos.copy())

        for actor in actors:
            nxt = actor[0] + actor[1] * cfg["dt"]
            hit = any(np.hypot(nxt[0] - ox, nxt[1] - oy) < orad + ACTOR_RADIUS
                      for ox, oy, orad in obstacles)
            if hit:
                actor[1] = -actor[1]
            else:
                actor[0] = nxt
                for k in (0, 1):
                    if actor[0][k] > BOUND:
                        actor[0][k] = 2 * BOUND - actor[0][k]
                        actor[1][k] *= -1
                    elif actor[0][k] < -BOUND:
                        actor[0][k] = -2 * BOUND - actor[0][k]
                        actor[1][k] *= -1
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
    return dict(
        scenario=scene.key,
        title=scene.title,
        seed=scene.seed,
        success=bool(success),
        collision=bool(collision),
        reached=int(success),
        num_robots=1,
        num_actors=len(actors),
        num_static=len(obstacles),
        actor_speed=scene.speed,
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        min_clearance=round(float(min_clear), 3),
        ego_trajectory=ego_traj.tolist(),
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
        goal=goal.tolist(),
        obstacles=[list(o) for o in obstacles],
    )
