"""Independent moving obstacles for the three dynamic-obstacle videos.

The peer-robot scenarios (B/C) use other goal-seeking robots as dynamic
obstacles.  This module adds a second, more literal kind: free-moving circular
actors that cross the ego robot's path at constant velocity and are fed to the
policy through the same 1x5x10 ``dynamic_obstacle`` tensor
(``utils.get_dyn_obs_state``).

The field is deliberately empty (no static obstacles) so the moving actors are
clearly visible in the recordings; the mixed static+dynamic case is covered by
scenario C.
"""
from dataclasses import dataclass

import numpy as np
import torch

from navrl_headless import DEFAULT_CFG
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state

ACTOR_RADIUS = 0.35
MAP_HALF = 12.0


@dataclass(frozen=True)
class ActorSpec:
    """A circular actor moving horizontally at y, bouncing at +/- MAP_HALF."""

    y: float
    vx: float
    x0: float
    radius: float = ACTOR_RADIUS


@dataclass(frozen=True)
class DynamicScenario:
    key: str
    title: str
    actors: tuple


def _x_at(t, vx, x0):
    """Position on a horizontally bouncing lane in [-MAP_HALF, MAP_HALF]."""
    span = 2.0 * MAP_HALF
    u = (x0 + vx * t + MAP_HALF) % (2.0 * span)
    if u > span:
        u = 2.0 * span - u
    return u - MAP_HALF


def actor_state(spec, t):
    x = _x_at(t, spec.vx, spec.x0)
    return np.array([x, spec.y]), np.array([spec.vx, 0.0])


def _spec(y, vx, t_cross):
    """Actor that is at x=0 at time t_cross."""
    return ActorSpec(y=y, vx=vx, x0=-vx * t_cross)


DYNAMIC_SCENARIOS = {
    "single": DynamicScenario(
        "single", "Dynamic obstacle 1/3 — one crossing actor",
        (_spec(0.0, 0.6, 9.0),),
    ),
    "pair": DynamicScenario(
        "pair", "Dynamic obstacle 2/3 — two actors, opposite directions",
        (_spec(-6.0, 0.6, 6.0), _spec(6.0, -0.6, 12.0)),
    ),
    "crowd": DynamicScenario(
        "crowd", "Dynamic obstacle 3/3 — four actors crossing",
        (_spec(-9.0, 0.6, 5.0), _spec(-3.0, -0.6, 8.0),
         _spec(3.0, 0.6, 11.0), _spec(9.0, -0.6, 14.0)),
    ),
}

DEFAULT_DYNAMIC_ORDER = ("single", "pair", "crowd")


def run_dynamic_episode(agent, scenario, seed=0, cfg=None, device="cpu"):
    """Run one ego robot through ``scenario`` and return metrics + trajectories."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    obstacles = []                      # open field: actors are the only obstacles
    pos = np.array([0.0, -18.0])
    goal = np.array([0.0, 18.0])
    vel = np.zeros(2)
    target_dir = goal - pos

    ego_traj = [pos.copy()]
    actor_traj = [[actor_state(a, 0.0)[0]] for a in scenario.actors]
    success = False
    collision = False
    min_clear = float("inf")
    steps = 0
    t = 0.0

    for step in range(cfg["max_steps"]):
        steps = step + 1
        apos, avel = [], []
        for spec in scenario.actors:
            p, v = actor_state(spec, t)
            apos.append(p)
            avel.append(v)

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
        for i, spec in enumerate(scenario.actors):
            actor_traj[i].append(actor_state(spec, t)[0])

        new_apos = [actor_state(spec, t)[0] for spec in scenario.actors]
        clearance = min(
            float(np.linalg.norm(pos - p)) - spec.radius
            for p, spec in zip(new_apos, scenario.actors)
        )
        min_clear = min(min_clear, clearance)
        if clearance < 0.0:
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
        seed=seed,
        success=bool(success),
        collision=bool(collision),
        steps=steps,
        completion_time=round(steps * cfg["dt"], 2),
        path_length=round(path_length, 3),
        min_clearance=round(float(min_clear), 3),
        num_actors=len(scenario.actors),
        ego_trajectory=ego_traj.tolist(),
        actor_trajectories=[np.array(t).tolist() for t in actor_traj],
    )
