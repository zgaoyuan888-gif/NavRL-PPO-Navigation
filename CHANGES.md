# Changes Made for This Course Project

This document answers the two questions asked for the evaluation:

1. **Which part of the code comes from the upstream NavRL project, and which part was written/modified for this assignment?**
2. **Where in the code are the static obstacles and the dynamic obstacles?**

Upstream baseline: <https://github.com/Zhefan-Xu/NavRL>
Paper: Xu et al., *NavRL: Learning Safe Flight in Dynamic Environments*, IEEE RA-L 2025.

> Scope: this project evaluates the released NavRL checkpoint with the offline
> evaluation harness, the three-scenario experiment, the figures and the written
> report. No reward weight was tuned and no network layer was changed.

**30-second map (for the grader):**

| What | Where |
|---|---|
| Static obstacles are generated | `src/quick-demos/env.py` → `generate_obstacles_grid()` |
| Static obstacles are sensed | `src/quick-demos/utils.py` → `get_ray_cast()` |
| Static-only episode | `src/scripts/navrl_headless.py` → `run_single()` |
| Dynamic obstacles (peer robots) are defined | `src/scripts/navrl_headless.py` → `crossing_start_goals()` |
| Dynamic obstacles are simulated / passed to the policy | `src/scripts/navrl_headless.py` → `run_multi_robot()`; `src/quick-demos/utils.py` → `get_dyn_obs_state()` |
| Three dynamic videos (1-robot mixed, 3-robot pure, 3-robot mixed) | `src/scripts/single_scene.py`, `src/scripts/multi_scene.py`; `render_single_scene.py`, `render_multi_scenes.py` |
| What this revision changed | §7 below (crossing layouts + `min_inter_robot_distance`) |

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
| `checkpoints/navrl_checkpoint.pt` | released checkpoint | Loaded unchanged; shipped checkpoint. |

The seven files in `src/quick-demos/` are byte-identical to the upstream
`quick-demos/` folder; no line in them was edited.

**Upstream original vs this repo:** the seven files above match the upstream
source line-for-line; every file listed in §2 was added for this assignment,
and no upstream source file was edited.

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

**Sections added in this file (line numbers refer to this file):**

| Section | Lines | What it does | Why it was added |
|---|---|---|---|
| imports + repo-relative `sys.path` | 34–45 | Put `src/quick-demos/` first on the path; pull in `env`, `utils`, `agent`. | The demos rely on the working directory; a headless runner needs explicit, machine-independent import paths. |
| `DEFAULT_CFG` | 50–62 | Map size, obstacle radius 0.3–0.5 m, 36-beam LiDAR, `dt = 0.1 s`, 600-step (60 s) timeout. Values mirror the official demos. | One place to hold the evaluation protocol constants. |
| `set_seed()` | 65–69 | Deterministic seeding for `random`, `numpy`, `torch`. | Make episodes reproducible seed by seed. |
| `clearance()` | 71–76 | Distance from robot center to the nearest obstacle surface. | Log minimum clearance per episode. |
| `build_scenario()` | 79–93 | Reproduces obstacle / start / goal generation of the demos. | Reuse the official sampling instead of reimplementing it. |
| `crossing_start_goals()` | 96–129 | **NEW crossing layouts.** 4 robots = two head-on pairs; 5 robots = two pairs + one vertical; other counts fall back to an antipodal circle. The paths intersect, so peers enter the 4 m dynamic-obstacle range. | Fix the old parallel layout, which kept every peer outside the sensor range (dynamic tensor all-zero). |
| `single_robot_step()` | 132–145 | One policy step + integration, mirroring `update()` in the demos. | Shared step used by the single-robot loop. |
| `run_single()` | 148–201 | **Static-obstacle episode.** The dynamic-obstacle tensor is kept at zeros; only the static circle field sensed by the LiDAR matters. | Provide the static-obstacle scenario the assignment requires. |
| `run_multi_robot()` | 204–300 | **Dynamic-obstacle episode.** Peer robots are fed to the policy through `get_dyn_obs_state()`, which builds the 1×5×10 dynamic-obstacle tensor; `layout="crossing"` (default) makes their paths intersect and logs `min_inter_robot_distance`. | Provide the dynamic / multi-robot scenario the assignment requires. |

**What was changed here versus the demos:** only the visualization front-end and
the metric logging. The observation, the network call, the action clipping and
the integration step are the same as the official `update()`. No upstream module
in `src/quick-demos/` was edited.

### 2.2 `run_hw_eval.py` — NEW 30-episode × 3-scenario runner

**Purpose.** Instantiate the `Agent`, run the three scenarios and write the
summary to `navrl_hw_results.json`. `--episodes N` runs a shorter smoke test
(e.g. `--episodes 3`) without editing the file.

| Scenario | Function called | Lines in `run_hw_eval.py` | Setting |
|---|---|---|---|
| A — static obstacles | `run_single()` | 45–52 | 1 robot, seeds 0–29 |
| B — dynamic obstacles | `run_multi_robot()` | 54–61 | 4 robots on crossing paths, seeds 0–29 |
| C — mixed obstacles | `run_multi_robot()` | 63–70 | 5 robots on crossing paths, seeds 1000–1029 |
| Per-scenario metrics | `summarize_static()` / `summarize_multi()` | 73–88 / 90–112 | Success, collision, timeout, avg time, avg path length, min inter-robot distance |

The script computes success / collision / timeout rates, average completion time
and average path length, then writes `navrl_hw_results.json`: a `summary` block
plus per-episode records for all three scenarios (`static_episodes`,
`dynamic_episodes`, `mixed_episodes`; heavy trajectory / obstacle arrays are
stripped from the JSON). All paths are repo-relative; no machine-specific
absolute path is used.

### 2.3 Figure and report generators — NEW

| Script | Segment / function | What it does | Purpose |
|---|---|---|---|
| `gen_charts.py` | `box()` helper (line 25); figure blocks 1–5, lines 21–164 (`fig1_network` … `fig5_trajectory`) | Draws the network architecture, state–action pipeline, reward terms, scenario comparison bar chart and trajectory illustration into `figures/`. | Reproduce the figures from the evaluation protocol and the recorded results. |
| `gen_verified_report.py` | Helpers `sr / title / h1 / body / bullet / add_table / add_image`; report sections 1–6 | Builds the Word report — system overview, state/action space, reward, hyperparameters, three-scenario results, code reference. The section-5 table is populated from `navrl_hw_results.json` (no metric is hard-coded); writes `NavRL_Homework_Report.docx`. | Produce the written report that matches the recorded results. |
| `render_videos.py` | `_render_single()` / `_render_multi()` replay one deterministic episode per scenario; `_write_clips()` encodes MP4 + GIF | Re-renders the per-scenario demo clips into `videos/` from trajectories the headless harness already computed. | Make the demo clips reproducible from repository code. |

Neither generator changes the policy, the environment or the recorded metrics;
they only render figures, a document and clips from the protocol and the JSON output.

### 2.4 Generated artefacts

`figures/`, `videos/` (per-scenario MP4/GIF + full demo), the report `.docx`,
and `navrl_hw_results.json` are outputs of the scripts above, not source code.

---

## 3. Where the static obstacles and dynamic obstacles are in the code

| Obstacle type | Generation | Sensing / packing | Episode loop | Official GUI counterpart |
|---|---|---|---|---|
| **Static obstacles** | `generate_obstacles_grid()` in `src/quick-demos/env.py` — grid field of static circles, radius 0.3–0.5 m. | `get_ray_cast()` in `src/quick-demos/utils.py` — 36-beam LiDAR returning the static-clearance tensor. | `run_single()` in `src/scripts/navrl_headless.py` (lines 148–201); the dynamic-obstacle tensor is `torch.zeros((1, 1, 5, 10))`, so no moving agent is supplied. | `src/quick-demos/simple-navigation.py`, `random-navigation.py` |
| **Dynamic obstacles** | Peer robots in the crossing multi-robot scenarios (B: 4 robots, C: 5 robots); their start/goal pairs are defined by `crossing_start_goals()` and their paths intersect. | `get_dyn_obs_state()` in `src/quick-demos/utils.py` — packs the 5 nearest agents into the 1×5×10 tensor (relative position, 2-D distance, z distance, local velocity, width/height hints). | `run_multi_robot()` in `src/scripts/navrl_headless.py` (lines 204–300); every robot calls `get_dyn_obs_state()` with the others' positions/velocities, then `agent.plan(state, static_obs, dyn_obs, direction)`. | `src/quick-demos/multi-robot-navigation.py` |

> Note: two kinds of dynamic obstacles are included:
> (1) peer robots in the multi-robot scenarios B/C (paths cross, minimum
> separation 0.53 / 0.41 m), and (2) independent moving actors in
> `src/scripts/single_scene.py` and `src/scripts/multi_scene.py`, recorded in
> `videos/single_dynamic.gif`, `videos/multi_dynamic.gif` and
> `videos/multi_mixed.gif`.  The static circle field is still
> sensed by the LiDAR in A/B/C.

### Static obstacles — defined / generated / detected

- **Defined & generated:** `env.generate_obstacles_grid()` in `src/quick-demos/env.py` — static circles, radius 0.3–0.5 m, placed on the obstacle grid.
- **Detected / sensed:** `utils.get_ray_cast()` in `src/quick-demos/utils.py` — 36-beam LiDAR that returns the static-clearance tensor fed to the policy.
- **Used in:** `run_single()` in `src/scripts/navrl_headless.py` (lines 148–201); the dynamic-obstacle tensor stays at zeros.
- **Encapsulation / adjustment:** the upstream obstacle generation and LiDAR are reused unchanged; the added headless code only wraps them in a deterministic step loop. No new static-obstacle model was authored.

### Dynamic obstacles — defined / updated / passed to the policy

- **Defined:** peer robots in `run_multi_robot()` (`src/scripts/navrl_headless.py`, lines 204–300) — scenario B 4 robots (two head-on pairs), scenario C 5 robots (two pairs + one vertical). Start/goal pairs come from `crossing_start_goals()`; there are still no separate moving-actor objects.
- **Updated:** each robot's position and velocity are integrated every step; the peer positions and velocities are collected for the packing call.
- **Packed & passed:** `utils.get_dyn_obs_state()` in `src/quick-demos/utils.py` builds the 1×5×10 dynamic-obstacle tensor; `agent.plan(state, static_obs, dyn_obs, direction)` receives it.
- **Evidence that it is active:** `min_inter_robot_distance` is logged; over the 30-episode runs the closest approach is **0.53 m** (B) and **0.41 m** (C), inside the 4 m sensor range. The old parallel layout never came closer than 4.77 m, so its dynamic tensor was all zeros.
- **Encapsulation / adjustment:** the upstream packing function is reused unchanged; the added headless code supplies the peer list per step and the crossing start/goal pairs. No new dynamic-obstacle simulator was authored.

---

## 4. Reward function — where each term lives

Reference copy of the upstream training environment: `src/scripts/env.py`,
reward block inside `_compute_state_and_obs()`.

| Reward term | Code location | Definition |
|---|---|---|
| `R_static` | line 549 | mean over beams of `log(clip(d, 1e-6, 4.0))` |
| `R_dyn` | line 554 | mean over the packed nearby agents of `log(clip(d, 1e-6, 4.0))` |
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

- No reward weight was tuned.
- No network layer, observation dimension or action space was changed.
- The GUI demos in `src/quick-demos/` are unchanged from upstream.

---

## 6. Reproduce the evaluation

```bash
# Python 3.10/3.11 only (torchrl==0.4.0 has no cp312 wheel on Windows/Linux)
pip install -r requirements.txt
python run_hw_eval.py --episodes 3 --out quick_results.json   # quick smoke test
python run_hw_eval.py                # 30 episodes × 3 scenarios -> navrl_hw_results.json
```

Optional figure / report / clip regeneration:

```bash
python gen_charts.py          # -> figures/ (reads navrl_hw_results.json)
python gen_verified_report.py # -> NavRL_Homework_Report.docx (reads navrl_hw_results.json)
python render_videos.py       # -> videos/scenario_{A,B,C}_*.mp4 / .gif
```

---

## 7. Post-review fix (2026-12-02): the dynamic scenario now actually interacts

The first submitted version used the upstream parallel-lane layout for B/C:
all peers started on the same line and flew straight up, so the closest
inter-robot distance was 4.77–11.62 m and the 1×5×10 `dynamic_obstacle` input
was **all zeros** for every step (the sensor range is 4.0 m). The resulting
100 % success rate was therefore a static-obstacle result, not a dynamic one.

This revision changes the scenarios to crossing start/goal pairs:

- **B**: 4 robots, two head-on pairs (`crossing_start_goals(4)`);
- **C**: 5 robots, two head-on pairs plus one vertical (`crossing_start_goals(5)`);
- `run_multi_robot()` now records `min_inter_robot_distance`, so the claim is
  checkable from `navrl_hw_results.json`.

Measured over 30 episodes per scenario: 100 % success, 0 collisions, and a
closest approach of **0.53 m** (B) / **0.41 m** (C), i.e. the peers do enter the
4 m dynamic range. The parallel layout is still available as
`run_multi_robot(..., layout="parallel")` for comparison; its dynamic tensor is
all zeros by construction.

### 7.1 Files and functions touched by this revision

| File | Function / section | Change |
|---|---|---|
| `src/scripts/navrl_headless.py` | `crossing_start_goals()` (lines 96–129) | **New.** Builds the crossing start/goal pairs: 4 robots = two head-on pairs, 5 robots = two pairs + one vertical, other counts = antipodal circle. |
| `src/scripts/navrl_headless.py` | `run_multi_robot()` (lines 204–300) | Defaults to `layout="crossing"`; builds `positions`/`goals` from the helper; keeps `layout="parallel"` for comparison; logs `min_inter_robot_distance` (initialised line 239, updated line 279, returned near line 288). |
| `src/scripts/navrl_headless.py` | `run_single()` (lines 148–201) | Static-obstacle episode; unchanged behaviour, still feeds an all-zero dynamic tensor. |
| `run_hw_eval.py` | version guard (lines 13–17) | Exits early on Python 3.12 with an actionable message. |
| `run_hw_eval.py` | CLI (lines 39–44) | Adds `--episodes N` and `--out PATH`. |
| `run_hw_eval.py` | B / C calls (lines 61 / 70) | B uses 4 robots, C uses 5, both on the crossing layout. |
| `run_hw_eval.py` | `summarize_multi()` (lines 93–116) | Adds `avg_min_inter_robot_distance` and `min_inter_robot_distance` to the summary. |
| `src/quick-demos/utils.py` | `get_dyn_obs_state()` (lines 280–355) | **Unchanged upstream.** Packs the 5 nearest agents into the 1×5×10 tensor; its 4.0 m filter is why the old parallel layout produced an all-zero tensor. |
| `src/quick-demos/env.py` | `generate_obstacles_grid()` (lines 5–32) | **Unchanged upstream.** Static circle field. |
| `src/quick-demos/utils.py` | `get_ray_cast()` (lines 251–277) | **Unchanged upstream.** 36-beam LiDAR for the static field. |
| `README.md` | §1, §5, §7 | New B/C counts, times, closest distances; install section cleaned (upstream Isaac Sim commands marked reference-only); "yield" claim removed. |
| `requirements.txt` | — | Pins `torch==2.4.1`; documents Python 3.10/3.11. |
| `render_videos.py` | `main()` | B clip now uses 4 robots and writes `scenario_B_multi4.*`. |
| `gen_charts.py` | fig4 labels | "Dynamic (3 robots)" → "(4 robots)". |
| `gen_verified_report.py` | results section | Table B = 4 robots; "yield" replaced by the crossing/min-distance explanation. |
| `LICENSE` | — | New MIT file with upstream copyright. |
| `navrl_hw_results.json`, `figures/`, `NavRL_Homework_Report.docx`, `videos/` | — | Regenerated from the crossing runs. |

### 7.2 How to verify the change without reading `git diff`

1. `navrl_hw_results.json` → `summary.dynamic_only.min_inter_robot_distance` = **0.53**,
   `summary.mixed.min_inter_robot_distance` = **0.41** (old layout: > 4.0, dynamic tensor zero).
2. `README.md` §1 → B is "4 robots, crossing paths", C is "5 robots, crossing paths + static field".
3. `videos/scenario_B_multi4.gif` → the four trails visibly meet in the middle and steer apart.
4. `src/scripts/navrl_headless.py` lines 96–129 and 204–300 → the crossing layout and the metric.

---

## 8. Three dynamic-obstacle videos + static reference (2026-12-04)

The assignment requires three **dynamic-obstacle** videos, plus the static-only
reference:

1. static reference - `videos/scenario_A_static_single.gif` (1 robot, 100 static,
   0 dynamic);
2. dynamic video 1 - `videos/single_dynamic.gif` (1 robot, 100 static,
   6 dynamic);
3. dynamic video 2 - `videos/multi_dynamic.gif` (3 robots, 0 static,
   6 dynamic);
4. dynamic video 3 - `videos/multi_mixed.gif` (3 robots, 8 static,
   8 dynamic).

| Video | Robots | Static | Dynamic | Result | Time | Min clearance |
|---|---|---|---|---|---|---|
| `scenario_A_static_single` | 1 | 100 | 0 | reached 1/1, 0 collisions | 9.3 s | 0.26 m |
| `single_dynamic` | 1 | 100 | 6 | reached 1/1, 0 collisions | 9.1 s | 0.29 m |
| `multi_dynamic` | 3 | 0 | 6 | reached 3/3, 0 collisions | 9.7 s | 0.77 m |
| `multi_mixed` | 3 | 8 | 8 | reached 3/3, 0 collisions | 14.7 s | 0.25 m |

The two 3-robot scenes share the same robot starts and goals (seed 0), so they
differ only by whether the gray static field is present.  The 1-robot dynamic
clip uses the exact static-A map/start/goal.  The moving actors are fed to the
policy through `get_dyn_obs_state()`; the policy/checkpoint is unchanged.
Actors are 0.5 m in radius - the same visual size as the static circles - and
are rendered as plain orange balls with **no velocity arrows and no trails**.

### 8.1 Where the code is

| File | Function / section | What it does |
|---|---|---|
| `src/scripts/single_scene.py` | `run_single_scene()` | Scenario-A map/start/goal, 1 robot, 6 moving actors, collision checks, metrics. |
| `src/scripts/multi_scene.py` | `run_scene()` | 3 robots, 0 or 8 static circles, 6 or 8 moving actors, collision checks, metrics. |
| `render_single_scene.py` | `render()` | Static-A style 1-robot clip with plain orange balls (no trails/arrows). |
| `render_multi_scenes.py` | `render()` | 3-robot clips with plain orange balls, static field when present, and a `reached k/3` HUD. |

### 8.2 Reproduce

```bash
python render_single_scene.py
# -> videos/single_dynamic.mp4/.gif + single_results.json
python render_multi_scenes.py
# -> videos/multi_dynamic.mp4/.gif, videos/multi_mixed.mp4/.gif + multi_results.json
```

Each clip is deterministic (fixed scenario seed).  Metrics printed by the scripts
match the table above.

