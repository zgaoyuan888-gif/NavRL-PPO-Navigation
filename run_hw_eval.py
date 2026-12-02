#!/usr/bin/env python3
"""Run the 3-scenario evaluation for the NavRL course project.

Scenarios (see src/scripts/navrl_headless.py for the exact code):
  A. Static obstacles only   -> run_single()        (1 robot, static circle field)
  B. Dynamic obstacles       -> run_multi_robot()   (4 robots on crossing paths)
  C. Mixed obstacles         -> run_multi_robot()   (5 robots on crossing paths + static field)

Outputs navrl_hw_results.json next to this script (30 episodes x 3 scenarios).
All paths are repo-relative; no machine-specific absolute paths are used.
"""
import os, sys, json, argparse

if sys.version_info[:2] not in ((3, 10), (3, 11)):
    raise SystemExit(
        "This repository requires Python 3.10 or 3.11. "
        "torchrl==0.4.0 has no cp312 wheel on Windows/Linux; "
        f"you are running {sys.version.split()[0]}."
    )

import numpy as np
import torch

# --- Repo-relative import paths ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(THIS_DIR, "src", "scripts")
DEMO_DIR = os.path.join(THIS_DIR, "src", "quick-demos")
for _p in (SCRIPTS_DIR, DEMO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from navrl_headless import run_single, run_multi_robot, set_seed  # noqa: E402
from agent import Agent                                            # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {dev}")
agent = Agent(device=torch.device(dev))

_ap = argparse.ArgumentParser(description="NavRL course evaluation")
_ap.add_argument("--episodes", type=int, default=30,
                 help="episodes per scenario (default: 30)")
_ap.add_argument("--out", default=None,
                 help="output JSON (default: navrl_hw_results.json)")
_args = _ap.parse_args()
N_EPISODES = _args.episodes
results = {}

# ===== Scenario A: Static obstacles only =====
print("\n=== Scenario A: Static obstacles only ===")
static_results = []
for seed in range(N_EPISODES):
    r = run_single(agent, seed=seed, device=dev)
    static_results.append(r)
    if (seed + 1) % 10 == 0:
        print(f"  episode {seed+1}/{N_EPISODES} done")

# ===== Scenario B: Dynamic obstacles (crossing multi-robot) =====
print("\n=== Scenario B: Dynamic obstacles (4 crossing robots) ===")
dynamic_results = []
for seed in range(N_EPISODES):
    r = run_multi_robot(agent, seed=seed, num_robots=4, device=dev)
    dynamic_results.append(r)
    if (seed + 1) % 10 == 0:
        print(f"  episode {seed+1}/{N_EPISODES} done")

# ===== Scenario C: Mixed (multi-robot with static obstacles) =====
print("\n=== Scenario C: Mixed (5 crossing robots + static obstacles) ===")
mixed_results = []
for seed in range(N_EPISODES):
    r = run_multi_robot(agent, seed=seed + 1000, num_robots=5, device=dev)
    mixed_results.append(r)
    if (seed + 1) % 10 == 0:
        print(f"  episode {seed+1}/{N_EPISODES} done")

# ===== Compute metrics =====
def summarize_static(eps):
    n = len(eps)
    succ = sum(1 for e in eps if e["success"])
    coll = sum(1 for e in eps if e["collision"])
    timeout = sum(1 for e in eps if not e["success"] and not e["collision"])
    times = [e["completion_time"] for e in eps if e["success"]]
    dists = [e["path_length"] for e in eps if e["success"]]
    return {
        "episodes": n,
        "success_rate": round(100 * succ / n, 1),
        "collision_rate": round(100 * coll / n, 1),
        "timeout_rate": round(100 * timeout / n, 1),
        "avg_completion_time": round(np.mean(times), 2) if times else None,
        "avg_path_length": round(np.mean(dists), 2) if dists else None,
    }


def summarize_multi(eps):
    n_ep = len(eps)
    total_robots = 0
    total_success = 0
    total_collision = 0
    total_timeout = 0
    for e in eps:
        total_robots += e["num_robots"]
        total_success += e["num_success"]
        total_collision += e["num_collision"]
        total_timeout += (e["num_robots"] - e["num_success"] - e["num_collision"])
    return {
        "episodes": n_ep,
        "total_robots": total_robots,
        "success_rate": round(100 * total_success / total_robots, 1),
        "collision_rate": round(100 * total_collision / total_robots, 1),
        "timeout_rate": round(100 * total_timeout / total_robots, 1),
        "avg_completion_time": round(np.mean([e["completion_time"] for e in eps]), 2),
        "avg_min_inter_robot_distance": round(
            np.mean([e["min_inter_robot_distance"] for e in eps]), 2),
        "min_inter_robot_distance": round(
            min(e["min_inter_robot_distance"] for e in eps), 2),
    }


summary = {
    "static_only": summarize_static(static_results),
    "dynamic_only": summarize_multi(dynamic_results),
    "mixed": summarize_multi(mixed_results),
}

print("\n===== SUMMARY =====")
print(json.dumps(summary, indent=2))

def _strip(e, drop):
    return {k: v for k, v in e.items() if k not in drop}


out = _args.out or os.path.join(THIS_DIR, "navrl_hw_results.json")
with open(out, "w") as f:
    json.dump(
        {
            "summary": summary,
            "static_episodes": [
                _strip(e, ("trajectory", "obstacles")) for e in static_results
            ],
            "dynamic_episodes": [
                _strip(e, ("trajectories", "goals", "obstacles"))
                for e in dynamic_results
            ],
            "mixed_episodes": [
                _strip(e, ("trajectories", "goals", "obstacles"))
                for e in mixed_results
            ],
        },
        f, indent=2,
    )
print(f"\nSaved: {out}")
