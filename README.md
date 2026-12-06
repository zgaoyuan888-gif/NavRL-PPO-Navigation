# NavRL Robot Navigation with PPO — Course Project

Evaluation of the NavRL policy (Xu et al., *NavRL: Learning Safe Flight in
Dynamic Environments*, IEEE RA-L 2025). Every number below is measured under the
protocol described here.

> **Where the code was changed:** see [**CHANGES.md**](CHANGES.md) — it lists which files are
> reused unmodified from upstream NavRL, which files were added for this assignment, and where
> the static obstacles and dynamic obstacles are located in the code.

## Quick Start — install & run

```bash
git clone https://github.com/zgaoyuan888-gif/NavRL-PPO-Navigation.git
cd NavRL-PPO-Navigation
pip install -r requirements.txt      # Python 3.10/3.11; no Isaac Sim required
python run_hw_eval.py                 # 30 episodes × 3 scenarios → navrl_hw_results.json
```

| Looking for | File / function |
|---|---|
| Entry script, 30-episode runner | [`run_hw_eval.py`](run_hw_eval.py) |
| Headless evaluation harness | [`src/scripts/navrl_headless.py`](src/scripts/navrl_headless.py) |
| **Static-obstacle** episode | `run_single()` in `src/scripts/navrl_headless.py` |
| **Dynamic-obstacle** episode | `run_multi_robot()` in `src/scripts/navrl_headless.py` |
| Static obstacle generation / LiDAR | `src/quick-demos/env.py` · `src/quick-demos/utils.py` |
| Dynamic-obstacle packing | `src/quick-demos/utils.py` → `get_dyn_obs_state()` |
| Checkpoint weights | `checkpoints/` · `src/quick-demos/ckpts/` |
| Raw results & written report | `navrl_hw_results.json` · `NavRL_Homework_Report.docx` |
| Video re-render script (peer robots) | [`render_videos.py`](render_videos.py) |
| **Assignment videos** (static / pure dynamic / mixed) | `scenario_A_static_single` · [`render_multi_scenes.py`](render_multi_scenes.py) · [`src/scripts/multi_scene.py`](src/scripts/multi_scene.py) |

| Scenario | Robots | Obstacle field | Episodes | Success | Collision |
|---|---|---|---|---|---|
| **A** static | 1 | grid field of static circles, r = 0.3–0.5 m | 30 (seeds 0–29) | 100 % | 0 % |
| **B** dynamic | 4 | same field; two head-on pairs, paths cross | 30 (seeds 0–29) | 100 % | 0 % |
| **C** mixed | 5 | same field; two head-on pairs + one vertical | 30 (seeds 1000–1029) | 100 % | 0 % |

---

## 1. Demo videos

Full demo (~48 s): a straight concatenation of the current A/B/C clips (no
editorial title cards). The per-scenario clips below are the authoritative videos.
**[NavRL_Demo_Video.mp4](videos/NavRL_Demo_Video.mp4)**

### A — static obstacles, 1 robot (9.3 s, 1/1 reached, 0 collisions)
![Scenario A](videos/scenario_A_static_single.gif)

[full-quality MP4](videos/scenario_A_static_single.mp4)

### B — 4 robots, crossing paths (19.35 s, 4/4 reached, closest peer 0.53 m)
![Scenario B](videos/scenario_B_multi4.gif)

[full-quality MP4](videos/scenario_B_multi4.mp4)

### C — 5 robots, crossing paths + static field (19.39 s, 5/5 reached, closest peer 0.41 m)
![Scenario C](videos/scenario_C_multi5.gif)

[full-quality MP4](videos/scenario_C_multi5.mp4)

### D — legacy stress clip: 3 robots on crossing paths (not part of the statistics)
![Scenario D](videos/scenario_D_crossing3.gif)

[full-quality MP4](videos/scenario_D_crossing3.mp4)

### Assignment videos: static, pure dynamic, and mixed

The three required videos are:

1. **Static only** — scenario A, 1 robot, 100 gray static circles
   (`videos/scenario_A_static_single.gif`);
2. **Pure dynamic** — 3 robots, no static circles, 6 orange moving obstacles
   (`videos/multi_dynamic.gif`);
3. **Static + dynamic** — 3 robots, 8 gray static circles, 8 orange moving obstacles
   (`videos/multi_mixed.gif`).

All three use the same policy/checkpoint. The two 3-robot scenes use the same robot starts and
goals, so the second and third clips differ only by the presence of the static field. The moving
obstacles are drawn as **plain orange balls with radius 0.5 m**—the same visual size as the static
circles—**without trails or velocity arrows**.

| Video | Robots | Static | Dynamic | Result | Time | Min clearance |
|---|---|---|---|---|---|---|
| `scenario_A_static_single` | 1 | 100 | 0 | reached 1/1, 0 collision | 9.3 s | 0.26 m |
| `multi_dynamic` | 3 | 0 | 6 | reached 3/3, 0 collision | 9.7 s | 0.77 m |
| `multi_mixed` | 3 | 8 | 8 | reached 3/3, 0 collision | 14.7 s | 0.25 m |

![Pure dynamic: 3 robots, 6 moving obstacles](videos/multi_dynamic.gif)

![Mixed: 3 robots, 8 static + 8 moving obstacles](videos/multi_mixed.gif)

Code: [`src/scripts/multi_scene.py`](src/scripts/multi_scene.py) (3-robot scenes) and
[`render_multi_scenes.py`](render_multi_scenes.py) (recording + `multi_results.json`).
Re-render with:

```bash
python render_multi_scenes.py           # -> videos/multi_dynamic.*, videos/multi_mixed.* + multi_results.json
```

The red rays in Scenario A are the 36-beam LiDAR; the growing lines behind each robot are the
trajectories. Scenarios B and C use crossing start/goal pairs, so the peers really do enter the
policy's 4 m dynamic-obstacle range (minimum separation 0.53 m and 0.41 m respectively). The clips
are re-rendered by [`render_videos.py`](render_videos.py), which replays the deterministic episodes
produced by the headless evaluation (`run_hw_eval.py`) with the checkpoint shipped in this
repository; no policy setting was changed for the recording.

> Scenario D is a legacy qualitative clip and is **not** part of the 30-episode × 3-scenario
> statistics; it comes from the older GUI demo. Scenarios B/C are the reproducible dynamic tests.

---

## 2. Observation and action space

| Key | Shape | Content |
|---|---|---|
| `state` | 8 | unit vector to goal in the goal frame (3) · 2-D distance (1) · z distance (1) · velocity in goal frame (3) |
| `lidar` | 1 × 36 × 4 | 36 beams at 10° (full 360°), 4 vertical beams over −10°…20°, max range 4.0 m, value = r_max − d |
| `direction` | 1 × 3 | unit goal direction, used to rotate the action back to the world frame |
| `dynamic_obstacle` | 1 × 5 × 10 | 5 nearest agents: unit relative position (3), 2-D distance (1), z distance (1), local velocity (3), width/height hints (2) |

**Action:** continuous velocity (v_x, v_y, v_z), Beta-distributed, clipped to ±2.0 m/s.
**Integration:** `pos += v · dt`, `dt = 0.1 s`, limit 600 steps (60 s), goal tolerance 0.3 m.

![Network architecture](figures/fig1_network.png)

*LiDAR branch: Conv 4→16→16, stride (2,1)/(2,2), flatten + Linear 128 → 128 features.
Dynamic-obstacle branch: MLP 50→128→64. State passed through. Concatenated 200-dim feature →
MLP 256→256 → Beta actor (α, β) + critic.*

![Observation–action pipeline](figures/fig2_pipeline.png)

---

## 3. Reward function (verified against source)

The reward is a **dense per-step** signal, not sparse terminal ±10. Verified in
`isaac-training/training/scripts/env.py`, lines 547–580 of the NavRL training code:

$$
r_t = R_{vel} + 1.0 + R_{static} + R_{dyn} - 0.1\,P_{smooth} - 8.0\,P_{height}
$$

| Term | Definition | Sign / behaviour |
|---|---|---|
| `R_vel` | `v · (g − p) / ‖g − p‖` | positive when moving toward the goal |
| alive bonus | constant `+1.0` per step | always positive |
| `R_static` | mean over beams of `log(clip(d, 1e-6, 4.0))` | ≈ +1.39 when all beams clear, → 0 near 1 m, negative below 1 m |
| `R_dyn` | mean over nearby agents of `log(clip(d, 1e-6, 4.0))` | same shape, averaged over the packed moving agents |
| `P_smooth` | `‖v_t − v_{t−1}‖₂` (weight −0.1) | penalises jerky commands |
| `P_height` | height-violation squared (weight −8.0) | 3-D term, identically 0 in this 2-D adaptation |

`R_goal (+10)`, `R_collision (−0.5)` and `R_timeout (−10)` are commented out / absent in the
released code and contribute **0** — success, collision and timeout differ only in whether the robot
keeps collecting shaping reward.

![Reward components](figures/reward_table_paper.png)

---

## 4. Hyperparameters (from `src/cfg/`)

| Parameter | Value | Source |
|---|---|---|
| learning rate (all modules) | 5e-4 | `ppo.yaml` |
| PPO clip ratio ε | 0.1 | `ppo.yaml` |
| entropy coefficient | 1e-3 | `ppo.yaml` |
| frames per update / epochs / minibatches | 32 / 4 / 16 | `ppo.yaml` |
| action limit | 2.0 m/s | `ppo.yaml` |
| γ / GAE λ | 0.99 / 0.95 | `ppo.py` |
| episode length (training) | 2200 steps | `train.yaml` |
| total frames | 1.2 × 10⁹ | `train.yaml` |
| static / dynamic obstacles (training env) | 350 / 80 | `train.yaml` |
| parallel envs | 2 | `train.yaml` |
| simulation dt (training) | 0.016 s | `sim.yaml` |

---

## 5. Results (30 episodes per scenario)

| Scenario | Robots | Success | Collision | Timeout | Avg time |
|---|---|---|---|---|---|
| A static | 1 | **100.0 %** | 0.0 % | 0.0 % | 8.83 s |
| B dynamic (crossing) | 4 | **100.0 %** | 0.0 % | 0.0 % | 19.35 s |
| C mixed (crossing) | 5 | **100.0 %** | 0.0 % | 0.0 % | 19.39 s |

Raw output: [`navrl_hw_results.json`](navrl_hw_results.json) — per-episode records for all three
scenarios (`static_episodes`, `dynamic_episodes`, `mixed_episodes`) plus the summary table above.

![Results](figures/fig4_results.png)

![Trajectories](figures/fig5_trajectory.png)

**Reading the numbers honestly.** Multi-robot episodes take ~2× longer than the single-robot case
(19.35 s vs 8.83 s) partly because the crossing paths force the robots to slow down and steer
around each other. The per-episode `min_inter_robot_distance` field records how close they actually
came: the minimum over all 30 episodes is 0.53 m for B and 0.41 m for C, so the dynamic branch is
genuinely exercised (the legacy parallel layout never got closer than 4.77 m, outside the 4 m
sensor range). The 100 % rate is still specific to *this* protocol — one to five robots, a 30 × 30 m
field, a 60 s budget, and centre-based point-robot collision checks with no safety margin. A
protocol that adds a body radius or safety margin, more robots, or a tighter budget would be more
conservative; such figures are **not comparable** to these and should not be quoted as a policy
ranking.

---

## 6. Repository layout

```
NavRL-PPO-Navigation/
├── README.md                     # this file
├── CHANGES.md                    # upstream-vs-repo file list; static/dynamic obstacle locations
├── NavRL_Homework_Report.docx     # written report (numbers read from navrl_hw_results.json)
├── requirements.txt               # dependencies
├── run_hw_eval.py                # 30 episodes × 3 scenarios evaluation runner
├── navrl_hw_results.json         # raw evaluation output
├── gen_charts.py                 # figure generation (reads navrl_hw_results.json)
├── gen_verified_report.py        # report generation (reads navrl_hw_results.json)
├── render_videos.py               # re-render per-scenario MP4/GIF clips
├── render_multi_scenes.py         # render pure-dynamic and mixed 3-robot clips
├── checkpoints/
│   └── navrl_checkpoint.pt       # checkpoint weights (~724 KB)
├── src/
│   ├── quick-demos/              # NavRL policy code (agent.py, env.py, ppo.py, utils.py, demos)
│   │   └── ckpts/navrl_checkpoint.pt  # copy the Agent loads at runtime
│   ├── scripts/                  # navrl_headless.py, multi_scene.py + upstream training reference
│   └── cfg/                      # ppo.yaml · train.yaml · drone.yaml · sim.yaml
├── figures/                      # network, pipeline, reward, results, trajectories
└── videos/
    ├── NavRL_Demo_Video.mp4      # ~48 s A+B+C demo
    ├── scenario_{A,B,C,D}_*.mp4  # per-scenario clips
    ├── multi_dynamic.mp4         # 3 robots + 6 moving obstacles, no static field
    ├── multi_mixed.mp4           # 3 robots + 8 static + 8 moving obstacles
    └── *.gif                     # README previews
```

---

## 7. Installation and evaluation

### 7.1 Upstream reference — **not needed, do not run**

This repository bundles a copy of the upstream deployment `quick-demos/`; the full
upstream Isaac Sim training base is not shipped here.

- Upstream repository: **https://github.com/Zhefan-Xu/NavRL**
- Paper: Xu et al., *NavRL: Learning Safe Flight in Dynamic Environments*, IEEE RA-L 2025
- The evaluation environment needs **no Isaac Sim** — only the Python dependencies in
  `requirements.txt` plus the bundled `quick-demos/`.

> **REFERENCE ONLY — DO NOT RUN.** The block below is documentation of the upstream GUI
> setup, not an installation step for this repository. It needs Isaac Sim, a display and a
> conda environment. The only installation procedure for this project is §7.2.

```bash
# Reference only: upstream NavRL GUI setup (not required; do not run).
git clone https://github.com/Zhefan-Xu/NavRL.git
cd NavRL/isaac-training
bash setup_deployment.sh
conda activate NavRL
cd ../quick-demos
python simple-navigation.py
```

### 7.2 Install and run this repository

Requires **Python 3.10 or 3.11**; the evaluation needs no Isaac Sim.

```bash
git clone https://github.com/zgaoyuan888-gif/NavRL-PPO-Navigation.git
cd NavRL-PPO-Navigation

pip install -r requirements.txt

# checkpoint is already included in checkpoints/ and src/quick-demos/ckpts/
python run_hw_eval.py --episodes 3 --out quick_results.json   # quick smoke test
python run_hw_eval.py                # 30 episodes × 3 scenarios → navrl_hw_results.json
```

`run_hw_eval.py` and `src/scripts/navrl_headless.py` resolve all paths relative to the
repository root; the `sys.path` entries point at `src/quick-demos/` and `src/scripts/`, so no
machine-specific path needs to be edited. The evaluation above runs headless and needs no display.

To re-render the demo clips from the recorded episodes:

```bash
python render_videos.py          # -> videos/scenario_{A,B,C}_*.mp4 / .gif
```

The clips replay the same headless evaluation episodes with the checkpoint shipped in this
repository; no configuration in the policy or the environment was changed for the recording.

---

## 8. Scope and limitations

1. **2-D adaptation.** `P_height` is inactive and the action is projected to the plane; the policy
   was trained in 3-D.
2. **"Dynamic" here means other robots.** Scenarios B and C feed the other robots into the
   1 × 5 × 10 dynamic-obstacle tensor. Their start/goal pairs cross, so the peers genuinely enter
   the 4 m sensor range (closest approach 0.53 m in B and 0.41 m in C).
3. **Collision definition (point robot).** This evaluation treats the robot as a point: a static
   collision is logged when the robot centre enters an obstacle circle (`centre-to-surface clearance <
   0`), and a robot–robot collision is logged when two centres are within 0.3 m. No robot body radius
   or safety margin is added. This is more permissive than the upstream training environment, whose
   static-collision check was a LiDAR hit within 0.3 m of the obstacle (see §3 and the report); a
   recorded "no collision" therefore does not rule out a close, near-miss pass.
