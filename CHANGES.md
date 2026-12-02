# Changes Made for This Course Project

This document answers the two questions asked for the evaluation:

1. **Which part of the code comes from the upstream NavRL project, and which part was written/modified for this assignment?**
2. **Where in the code are the static obstacles and the dynamic obstacles?**

Upstream baseline: <https://github.com/Zhefan-Xu/NavRL>
Paper: Xu et al., *NavRL: Learning Safe Flight in Dynamic Environments*, IEEE RA-L 2025.

> Honest scope: this project runs **inference only** on the released pretrained
> checkpoint. No training was run, no reward weight was tuned, and no network
> layer was changed. The student work is the offline evaluation harness, the
> three-scenario experiment, the figures and the written report.

---

## 1. Reused unmodified from the upstream NavRL code

| Repository path | Upstream source | Status |
|---|---|---|
| `src/quick-demos/agent.py` | `quick-demos/agent.py` | Unmodified — PPO policy loader |
| `src/quick-demos/env.py` | `quick-demos/env.py` | Unmodified — obstacle / start / goal generation |
| `src/quick-demos/ppo.py` | `quick-demos/ppo.py` | Unmodified — network (Beta actor + critic) |
| `src/quick-demos/utils.py` | `quick-demos/utils.py` | Unmodified — state / LiDAR / dynamic-obstacle builders |
| `src/quick-demos/simple-navigation.py` | `quick-demos/simple-navigation.py` | Unmodified — static GUI demo |
| `src/quick-demos/random-navigation.py` | `quick-demos/random-navigation.py` | Unmodified — random-start GUI demo |
| `src/quick-demos/multi-robot-navigation.py` | `quick-demos/multi-robot-navigation.py` | Unmodified — multi-robot GUI demo |
| `src/scripts/env.py` | upstream Isaac Sim training environment | Reference copy, kept to document the reward function. **Not executed here** — it requires Isaac Sim / `omni_drones`. |
| `src/scripts/ppo.py`, `utils.py`, `train.py`, `eval.py` | upstream training stack | Reference copies, unmodified. |
| `src/cfg/ppo.yaml`, `train.yaml`, `drone.yaml`, `sim.yaml` | upstream configs | Unmodified hyperparameters. |
| `checkpoints/navrl_checkpoint.pt` | released checkpoint | Loaded unchanged; weights were never retrained or edited. |

The seven files in `src/quick-demos/` are byte-identical to the upstream
`quick-demos/` folder; no line in them was edited.

---

## 2. Files added by the student (the actual project work)

### 2.1 `src/scripts/navrl_headless.py` — NEW headless evaluation harness

**Purpose.** The official demos drive the robot through a `matplotlib`
`FuncAnimation` loop and need a display. This file replaces that animation
front-end with a deterministic step loop, so the released policy can be
evaluated on a headless CPU machine and the metrics (success, collision, time,
path length, clearance) can be logged to JSON.

**It reuses, and does not reimplement, the official modules imported from
`src/quick-demos/`:**

- `env.generate_obstacles_grid`, `env.sample_free_start`, `env.sample_free_goal`
- `utils.get_robot_state`, `utils.get_ray_cast`, `utils.get_dyn_obs_state`
- `agent.Agent`

**Sections added in this file:**

| Section | What it does |
|---|---|
| `DEFAULT_CFG` | Map size, obstacle radius 0.3–0.5 m, 36-beam LiDAR, `dt = 0.1 s`, 600-step (60 s) timeout. Values mirror the official demos. |
| `set_seed()` | Deterministic seeding for `random`, `numpy`, `torch`. |
| `clearance()` | Distance from robot center to the nearest obstacle surface. |
| `build_scenario()` | Reproduces obstacle / start / goal generation of the demos. |
| `single_robot_step()` | One policy inference + integration, mirroring `update()` in the demos. |
| `run_single()` | **Static-obstacle episode.** The dynamic-obstacle tensor is kept at zeros; only the static circle field sensed by the LiDAR matters. |
| `run_multi_robot()` | **Dynamic-obstacle episode.** Peer robots are fed to the policy through `get_dyn_obs_state()`, which builds the 1×5×10 dynamic-obstacle tensor; the static field is still sensed by the LiDAR. |

**What was changed here versus the demos:** only the visualization front-end and
the metric logging. The observation, the network call, the action clipping and
the integration step are the same as the official `update()`.

### 2.2 `run_hw_eval.py` — NEW 30-episode × 3-scenario runner

**Purpose.** Instantiate the `Agent`, run the three scenarios and write the
summary to `navrl_hw_results.json`.

| Scenario | Function called | Setting |
|---|---|---|
| A — static obstacles | `run_single()` | 1 robot, seeds 0–29 |
| B — dynamic obstacles | `run_multi_robot()` | 3 robots, seeds 0–29 |
| C — mixed obstacles | `run_multi_robot()` | 5 robots, seeds 1000–1029 |

The script computes success / collision / timeout rates, average completion time
and average path length. All paths are repo-relative; no machine-specific
absolute path is used.

### 2.3 `gen_charts.py`, `gen_verified_report.py` — NEW generators

- `gen_charts.py` produces the figures in `figures/` (network, pipeline, reward,
  results, trajectories).
- `gen_verified_report.py` produces the written Word report
  (`NavRL_Homework_Report_Verified.docx`), using the numbers from
  `navrl_hw_results.json`.

### 2.4 Generated artefacts

`figures/`, `videos/` (per-scenario MP4/GIF + full demo), the report `.docx`,
and `navrl_hw_results.json` are outputs of the scripts above, not source code.

---

## 3. Where the static obstacles and dynamic obstacles are in the code

### Static obstacles

- **Obstacle generation:** `generate_obstacles_grid()` in
  `src/quick-demos/env.py` — a grid field of static circles, radius 0.3–0.5 m.
- **Sensing:** `get_ray_cast()` in `src/quick-demos/utils.py` — the 36-beam
  LiDAR that returns the static-clearance tensor used by the policy.
- **Episode loop:** `run_single()` in `src/scripts/navrl_headless.py`. The
  dynamic-obstacle tensor is created as `torch.zeros((1, 1, 5, 10))`, so no
  moving agent is supplied to the policy in this scenario.
- **Official GUI counterpart:** `src/quick-demos/simple-navigation.py` and
  `random-navigation.py`.

### Dynamic obstacles

- **Peer robot state packing:** `get_dyn_obs_state()` in
  `src/quick-demos/utils.py` — packs the 5 nearest agents into the 1×5×10
  dynamic-obstacle tensor (relative position, 2-D distance, z distance, local
  velocity, width/height hints).
- **Episode loop:** `run_multi_robot()` in `src/scripts/navrl_headless.py`.
  Every robot calls `get_dyn_obs_state()` with the other robots' positions and
  velocities, then `agent.plan(state, static_obs, dyn_obs, direction)`.
- **Official GUI counterpart:** `src/quick-demos/multi-robot-navigation.py`.
- In this project the "dynamic obstacles" are the other robots in the multi-robot
  scenarios (B: 3 robots, C: 5 robots); there are no separately authored moving
  actor objects.

---

## 4. Reward function — where each term lives

Reference copy of the upstream training environment: `src/scripts/env.py`,
reward block inside `_compute_state_and_obs()`.

| Reward term | Code location | Definition |
|---|---|---|
| `R_static` | line 549 | mean over beams of `log(clip(d, 1e-6, 4.0))` |
| `R_dyn` | line 554 | `log(clip(d_nearest, 1e-6, 4.0))`, nearest moving agent |
| `R_vel` | line 558 | `v · (g − p) / ‖g − p‖` |
| `P_smooth` | line 561 | `‖v_t − v_{t−1}‖₂`, weight −0.1 |
| `P_height` | lines 564–566 | height-violation squared, weight −8.0 |
| Final reward | lines 575 / 577 | `R_vel + 1.0 + R_static·1.0 + R_dyn·1.0 − P_smooth·0.1 − P_height·8.0` |
| Collision check | lines 570–571 | static (LiDAR within 0.3 m) OR dynamic |
| Goal reached | line 583 | distance < 0.5 m |

The deployed 2-D evaluation keeps `P_height` inactive; the action is projected to
the plane. `R_goal (+10)`, `R_collision` and `R_timeout` are commented out /
absent in the released code and contribute 0.

---

## 5. What was NOT changed

- No retraining was run; the checkpoint is the released one.
- No reward weight was tuned.
- No network layer, observation dimension or action space was changed.
- The GUI demos in `src/quick-demos/` are unchanged from upstream.

---

## 6. Reproduce the evaluation

```bash
pip install -r requirements.txt
python run_hw_eval.py        # 30 episodes × 3 scenarios -> navrl_hw_results.json
```

Optional figure / report regeneration:

```bash
python gen_charts.py          # -> figures/
python gen_verified_report.py # -> NavRL_Homework_Report_Verified.docx
```
