"""Three-robot scenes: pure dynamic obstacles and mixed static+dynamic.

Scene 1 of the assignment is the existing static-only video
(``scenario_A_static_single``).  This module builds the other two required
videos:

* ``dynamic``: 3 robots, NO static circles, 6 moving actors;
* ``mixed``:   3 robots, 8 static circles, 8 moving actors.

Actors are 0.5 m in radius, matching the static-circle scale, and are rendered
as plain orange balls (no velocity arrows, no trails).  Both use the same robot
starts/goals (seed 0), so the two clips look like the same simulation
with/without the static field.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import DEFAULT_CFG, set_seed, clearance, GOAL_REACHED_THRESHOLD
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.50
BOUND = 13.0


@dataclass(frozen=True)
class MultiScene:
    key: str
    title: str
    seed: int
    n_static: int
    n_actors: int
    speed: float


SCENES = {
    "dynamic": MultiScene("dynamic", "3 robots + pure dynamic obstacles", 0, 0, 6, 1.0),
    "mixed": MultiScene("mixed", "3 robots + static + dynamic obstacles", 0, 8, 8, 1.2),
}

DEFAULT_ORDER = ("dynamic", "mixed")


def _make_static(rng, n):
    out = []
    while len(out) < n:
        p = rng.uniform(-12.0, 12.0, 2)
        r = rng.uniform(0.4, 0.8)
        if all(np.linalg.norm(p - np.array([qx, qy])) > r + rr + 2.0
               for qx, qy, rr in out):
            out.append((float(p[0]), float(p[1]), float(r)))
    return out


def _make_pose(rng, obstacles, others):
    for _ in range(2000):
        p = rng.uniform(-14.0, 14.0, 2)
        if clearance(p, obstacles) < 1.2:
            continue
        if any(np.linalg.norm(p - q) < 3.0 for q in others):
            continue
        return p
    return np.array([0.0, 0.0])


def _spawn_actors(rng, obstacles, n, speed):
    actors = []
    while len(actors) < n:
        p = rng.uniform(-BOUND, BOUND, 2)
        if clearance(p, obstacles) < ACTOR_RADIUS + 0.3:
            continue
        ang = rng.uniform(0.0, 2.0 * np.pi)
        actors.append([p, np.array([np.cos(ang), np.sin(ang)]) * speed])
    return actors


def run_scene(agent, scene, cfg=None, device="cpu"):
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    set_seed(scene.seed)
    rng = np.random.default_rng(scene.seed + 500)
    obstacles = _make_static(rng, scene.n_static)

    starts = []
    for _ in range(3):
        starts.append(_make_pose(rng, obstacles, starts))
    goals = []
    for _ in range(3):
        goals.append(_make_pose(rng, obstacles, starts + goals))

    positions = [p.copy() for p in starts]
    vels = [np.zeros(2) for _ in starts]
    tdirs = [goals[i] - positions[i] for i in range(3)]
    actors = _spawn_actors(rng, obstacles, scene.n_actors, scene.speed)

    robot_traj = [[p.copy()] for p in positions]
    actor_traj = [[a[0].copy()] for a in actors]
    success = [False] * 3
    collision = [False] * 3
    done = [False] * 3
    min_clear = float("inf")
    steps = 0

    for step in range(cfg["max_steps"]):
        steps = step + 1
        for i in range(3):
            if done[i]:
                continue
            pos = positions[i]
            state = get_robot_state(pos, goals[i], vels[i], tdirs[i], device=device)
            si, _, _ = get_ray_cast(
                pos, obstacles, max_range=cfg["max_ray_length"],
                hres_deg=cfg["hres_deg"], vfov_angles_deg=cfg["vfov_angles_deg"],
                start_angle_deg=np.degrees(np.arctan2(tdirs[i][1], tdirs[i][0])),
                device=device)
            tt = torch.tensor(np.append(tdirs[i][:2], 0.0), dtype=torch.float,
                              device=device).unsqueeze(0).unsqueeze(0)
            all_pos = positions + [a[0] for a in actors]
            all_vel = vels + [a[1] for a in actors]
            di = get_dyn_obs_state(pos, vels[i], all_pos, all_vel, tt, device=device)
            velocity = agent.plan(state, si, di, tt)

            positions[i] = pos + velocity * cfg["dt"]
            vels[i] = velocity.copy()
            robot_traj[i].append(positions[i].copy())

            c_static = clearance(positions[i], obstacles)
            c_robot = min((np.linalg.norm(positions[i] - positions[j])
                           for j in range(3) if j != i), default=float("inf"))
            c_actor = min((np.linalg.norm(positions[i] - a[0]) - ACTOR_RADIUS
                           for a in actors), default=float("inf"))
            min_clear = min(min_clear, c_static, c_actor)
            if c_static < 0.0 or c_robot < 0.3 or c_actor < 0.0:
                collision[i] = True
                done[i] = True
                continue
            if np.linalg.norm(goals[i] - positions[i]) < GOAL_REACHED_THRESHOLD:
                success[i] = True
                done[i] = True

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

        if all(done):
            break

    return dict(
        scenario=scene.key,
        title=scene.title,
        seed=scene.seed,
        success=bool(all(success)),
        collision=bool(any(collision)),
        reached=int(sum(success)),
        num_robots=3,
        num_actors=len(actors),
        num_static=len(obstacles),
        actor_speed=scene.speed,
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        min_clearance=round(float(min_clear), 3),
        robot_trajectories=[np.array(t).tolist() for t in robot_traj],
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
        starts=[p.tolist() for p in starts],
        goals=[g.tolist() for g in goals],
        obstacles=[list(o) for o in obstacles],
    )
