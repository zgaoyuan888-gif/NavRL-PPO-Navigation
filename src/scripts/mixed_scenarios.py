"""Reference-format mixed scenarios: 3 robots + static + moving obstacles.

Matches the layout of the reference clip: three goal-seeking robots, a handful
of gray static circles and 8-10 orange moving actors.  The actors bounce off the
static circles and are fed to every robot through ``get_dyn_obs_state()``.

The three scenarios use three different static maps (seeds 0, 1, 4), so the
three rendered videos are three variations of the same experiment rather than
three copies of one map.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import DEFAULT_CFG, set_seed, clearance
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.30
BOUND = 13.0


@dataclass(frozen=True)
class MixedScenario:
    key: str
    title: str
    seed: int
    n_robots: int
    n_static: int
    n_actors: int
    speed: float


MIXED_SCENARIOS = {
    "scene1": MixedScenario(
        "scene1", "Mixed 1/3 — 3 robots + 8 static + 8 dynamic", 0, 3, 8, 8, 1.2),
    "scene2": MixedScenario(
        "scene2", "Mixed 2/3 — 3 robots + 8 static + 10 dynamic", 1, 3, 8, 10, 1.2),
    "scene3": MixedScenario(
        "scene3", "Mixed 3/3 — 3 robots + 8 static + 8 dynamic (map 2)", 4, 3, 8, 8, 1.2),
}

DEFAULT_MIXED_ORDER = ("scene1", "scene2", "scene3")


def make_static(rng, n):
    out = []
    while len(out) < n:
        p = rng.uniform(-12.0, 12.0, 2)
        r = rng.uniform(0.4, 0.8)
        if all(np.linalg.norm(p - np.array([qx, qy])) > r + rr + 2.0
               for qx, qy, rr in out):
            out.append((float(p[0]), float(p[1]), float(r)))
    return out


def make_pose(rng, obstacles, others):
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


def run_mixed_episode(agent, scenario, cfg=None, device="cpu"):
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    set_seed(scenario.seed)
    rng = np.random.default_rng(scenario.seed + 500)
    obstacles = make_static(rng, scenario.n_static)

    starts = []
    for _ in range(scenario.n_robots):
        starts.append(make_pose(rng, obstacles, starts))
    goals = []
    for _ in range(scenario.n_robots):
        goals.append(make_pose(rng, obstacles, starts + goals))
    positions = [p.copy() for p in starts]
    vels = [np.zeros(2) for _ in starts]
    tdirs = [goals[i] - positions[i] for i in range(scenario.n_robots)]
    actors = _spawn_actors(rng, obstacles, scenario.n_actors, scenario.speed)

    robot_traj = [[p.copy()] for p in positions]
    actor_traj = [[a[0].copy()] for a in actors]
    success = [False] * scenario.n_robots
    collision = [False] * scenario.n_robots
    done = [False] * scenario.n_robots
    min_clear = float("inf")
    steps = 0
    t = 0.0

    for step in range(cfg["max_steps"]):
        steps = step + 1
        for i in range(scenario.n_robots):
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
                           for j in range(scenario.n_robots) if j != i),
                          default=float("inf"))
            c_actor = min((np.linalg.norm(positions[i] - a[0]) - ACTOR_RADIUS
                           for a in actors), default=float("inf"))
            min_clear = min(min_clear, c_static, c_actor)
            if c_static < 0.0 or c_robot < 0.3 or c_actor < 0.0:
                collision[i] = True
                done[i] = True
                continue
            if np.linalg.norm(goals[i] - positions[i]) < 0.3:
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
        t += cfg["dt"]
        for i, actor in enumerate(actors):
            actor_traj[i].append(actor[0].copy())

        if all(done):
            break

    return dict(
        scenario=scenario.key,
        title=scenario.title,
        seed=scenario.seed,
        success=bool(all(success)),
        collision=bool(any(collision)),
        reached=int(sum(success)),
        num_robots=scenario.n_robots,
        num_actors=scenario.n_actors,
        num_static=scenario.n_static,
        actor_speed=scenario.speed,
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        min_clearance=round(float(min_clear), 3) if np.isfinite(min_clear) else None,
        robot_trajectories=[np.array(t).tolist() for t in robot_traj],
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
        starts=[p.tolist() for p in starts],
        goals=[g.tolist() for g in goals],
        obstacles=[list(o) for o in obstacles],
    )
