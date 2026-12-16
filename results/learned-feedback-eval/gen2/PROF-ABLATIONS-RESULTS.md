# Open-Loop Planning and Blind One-Shot LLM Code Synthesis Ablations (All 50 Meta-World Tasks)

Evaluated at repository commit `0fe5d89a220461797469de1a41cb662fda1b9e27` against frozen `feedback_mw.py` and `knowledge_mw/*.json` (`50` tasks).
All evaluations run on CPU (`watgpu` Slurm jobs `9220` and `9230`, `llf` environment) across **all 50 `llf-metaworld-*-v2` tasks $\times$ 20 held-out `BED_SEEDS` (`401, 403..421`) = 1,000 episodes per arm** (`horizon = 30` steps), reported both on **All 50 Tasks (`1,000` episodes)** and partitioned into **External `STAY-27` (`540` episodes)** and **`OTHER-23` (`460` episodes)** under **Clean (`noise = 0.0`)** and **Noisy (`noise = 0.02` Gaussian position jitter `+ 10%` gripper flip, `np.random.default_rng(0)`)** execution (`12,000` evaluated episodes total).

---

## 1. Research Questions

1. **Teacher Distillation Information Level (`FOLLOWUP-OPUS-TEACHER.md`)**:
   - `Claude Opus 5.5` teacher trajectories were collected strictly at `feedback_level = none` (native observation and base task instruction only; zero `feedback_mw.py` text, zero `facts` / `direction` / `action`, zero scripted expert).
   - Consistent with the principle that distilling a calibrated feedback policy directly outperforms distilling a program-free LLM, program-taught `m32` solves **`399 / 540` (`73.9%`)** on `Gemma-4-E4B-it` and **`433 / 540` (`80.2%`)** on `Qwen3.5-9B` across the 27 external `STAY` tasks, compared with **`363 / 540` (`67.2%`)** and **`366 / 540` (`67.8%`)** when distilling program-free `Claude Opus 5.5` ([`FOLLOWUP-OPUS-TEACHER-RESULTS.md`](FOLLOWUP-OPUS-TEACHER-RESULTS.md)).
2. **Blind One-Shot LLM Python Controller Synthesis vs. Exploratory-Play `feedback_mw.py`**:
   - Can a frontier LLM (`Claude Opus 5.5`, zero tools, zero simulator source code, zero `knowledge_mw` constants) replace `feedback_mw.py` and small-model distillation by synthesizing standalone Python control policies in one shot from each task's native instruction and a single non-evaluation `seed = 1` `t = 0` observation snapshot (`all50_seed1_specs.json`, zero overlap with `BED_SEEDS`)?
   - Two one-shot synthesis regimes are evaluated:
     - `OneShot_Universal`: 1 standalone Python module (`universal_policy.py`, `273` lines) covering all 50 tasks via shared closed-loop waypoint primitives and a 50-entry `TASK_CONFIG` table;
     - `OneShot_PerTask`: 50 independent standalone Python modules (`per_task/<task>.py`, 1 single-shot call per task).
   - All `51 / 51` synthesized modules compiled on the first shot (`generation_meta.json`, `37.2125` Kiro credits) and executed `4,000` evaluation episodes (`2` policies $\times$ `2` noise regimes $\times$ `1,000` episodes) with **`0` runtime exceptions**.
3. **$t = 0$ Open-Loop Step-Slicing vs. Closed-Loop Re-planning & Online Diagnostics**:
   - Given `feedback_mw.py` and its learned `knowledge_mw/*.json` physical parameters, can an open-loop multi-step trajectory computed at $t = 0$ solve the environments directly without step-by-step closed-loop observation and online failure recovery?
   - Four progressive arms are evaluated across all 50 tasks:
     - `OL_Direct`: $t = 0$ multi-stage geometric waypoint step-slicing using `knowledge_mw` step caps, grasp heights, wall clearances, and hinge directions;
     - `OL_InternalSim`: $t = 0$ 30-step rollout of `feedback_mw.py`'s own `make_feedback(..., level="action")` against its learned kinematic surrogate model (`step_cap`, `hand_min_z`, `align_xy`, `close_max_start_dz`, `gain_ratio`, `hinge_dir`);
     - `CL_NoRecovery`: closed-loop re-planning from the true simulator state every step, but with multi-step trajectory history stripped (disabling online `locate_target` multi-sphere triangulation, `short_press_failed`, `rise_blocked`, and multi-step `grasp_shift`);
     - `CL_Full`: full closed-loop `feedback_mw.py` (`level = "action"`).

---

## 2. Unified Summary Across All 6 Arms (`20` `BED_SEEDS` / Task)

| Arm | Uses `knowledge_mw` (from env play) | Closed-loop real `obs_t` | Online multi-step recovery & triangulation | All-50 Clean (`/1000`) | All-50 Noisy (`/1000`) | `STAY-27` Clean (`/540`) | `STAY-27` Noisy (`/540`) | `OTHER-23` Clean (`/460`) | `OTHER-23` Noisy (`/460`) | Tasks $\ge 18/20$ (Clean `/50`) | Tasks $= 0/20$ (Clean `/50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OneShot_PerTask` (50 blind Opus 5.5 modules) | No | Partial | Uncalibrated | `631` (`63.1%`) | `579` (`57.9%`) | `349` (`64.6%`) | `321` (`59.4%`) | `282` (`61.3%`) | `258` (`56.1%`) | `29` | `14` |
| `OneShot_Universal` (1 blind Opus 5.5 50-task module) | No | Hand-only (`obs0` wps) | Timeout-only | `744` (`74.4%`) | `492` (`49.2%`) | `401` (`74.3%`) | `291` (`53.9%`) | `343` (`74.6%`) | `201` (`43.7%`) | `34` | `9` |
| `OL_Direct` ($t=0$ geometric step-slicing) | Yes | No ($t=0$ only) | No | `687` (`68.7%`) | `449` (`44.9%`) | `366` (`67.8%`) | `265` (`49.1%`) | `321` (`69.8%`) | `184` (`40.0%`) | `31` | `12` |
| `OL_InternalSim` ($t=0$ 30-step surrogate rollout) | Yes | No ($t=0$ only) | Surrogate-only | `790` (`79.0%`) | `514` (`51.4%`) | `458` (`84.8%`) | `302` (`55.9%`) | `332` (`72.2%`) | `212` (`46.1%`) | `36` | `7` |
| `CL_NoRecovery` (closed-loop, history stripped) | Yes | Yes | No | `864` (`86.4%`) | `757` (`75.7%`) | `495` (`91.7%`) | `416` (`77.0%`) | `369` (`80.2%`) | `341` (`74.1%`) | `38` | `3` |
| **`CL_Full` (`feedback_mw.py` full closed-loop)** | **Yes** | **Yes** | **Yes** | **`925` (`92.5%`)** | **`775` (`77.5%`)** | **`537` (`99.4%`)** | **`428` (`79.3%`)** | **`388` (`84.3%`)** | **`347` (`75.4%`)** | **`45`** | **`2`** |

---

## 3. Manipulation Family Breakdown (All 50 Tasks)

| Family | Tasks (Episodes) | `OneShot_PT` (Clean / Noisy) | `OneShot_Uni` (Clean / Noisy) | `OL_Direct` (Clean / Noisy) | `OL_InternalSim` (Clean / Noisy) | `CL_NoRecovery` (Clean / Noisy) | `CL_Full` (Clean / Noisy) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `grasp` | `16` (`320`) | `122 / 98` | `283 / 76` | `237 / 93` | `243 / 105` | `297 / 229` | **`309 / 240`** |
| `rotate` | `8` (`160`) | `100 / 97` | `25 / 57` | `94 / 65` | `92 / 86` | `121 / 128` | **`140 / 130`** |
| `press` | `7` (`140`) | `88 / 112` | `109 / 106` | `120 / 112` | `135 / 110` | `114 / 112` | **`140 / 117`** |
| `linear` | `6` (`120`) | `117 / 83` | `101 / 107` | `72 / 71` | `119 / 70` | **`120`** `/ 87` | **`120 / 89`** |
| `insert` | `5` (`100`) | `79 / 69` | **`99`** `/ 42` | `56 / 25` | `75 / 52` | `86 / 86` | `86 /` **`87`** |
| `push` | `4` (`80`) | `65 /` **`59`** | `67 / 55` | `48 / 35` | `67 / 40` | `66 / 56` | **`70`** `/ 53` |
| `reach` | `2` (`40`) | **`40 / 40`** | **`40 / 40`** | **`40 / 40`** | **`40 / 40`** | **`40 / 40`** | **`40 / 40`** |
| `tool` | `2` (`40`) | **`20 / 21`** | **`20`** `/ 9` | **`20`** `/ 8` | `19 / 11` | **`20`** `/ 19` | **`20 / 19`** |
| **All 50** | **`50` (`1000`)** | **`631 / 579`** | **`744 / 492`** | **`687 / 449`** | **`790 / 514`** | **`864 / 757`** | **`925 / 775`** |

---

## 4. Mechanistic Findings

### 4.1 Why $t = 0$ Open-Loop Planning Cannot Replace Closed-Loop Feedback
1. **Curved hinge contact slip (`door-open`, `door-close`)**: Even with `feedback_mw.py`'s own `decide()` rolled out on its learned kinematic surrogate (`OL_InternalSim`), both `door-open` and `door-close` score **`0 / 20`** clean vs. **`20 / 20`** under `CL_Full`. Real sliding contact along the curved door face deflects the `(hand, door)` geometry away from any $t = 0$ prediction, requiring step-by-step `contact_point(spec, s_t, T, hand_t)` re-aiming.
2. **Single-sphere target ambiguity at $t = 0$ (`plate-slide-back`, `plate-slide-back-side`)**: Where target coordinates vary across seeds without appearing in `obs`, $t = 0$ supplies at most one distance sphere `info['obj_to_target']`. `CL_Full` triangulates the hidden target via `scipy.optimize.least_squares` across non-collinear object positions after moving the puck (`0 / 20` open-loop vs. `20 / 20` closed-loop).
3. **Multi-step stall, bottom-out, and wall-block diagnostics (`CL_NoRecovery = 864/1000` vs. `CL_Full = 925/1000`)**: Stripping multi-step trajectory history loses `61` clean episodes (`coffee-button` `20 -> 0` without `short_press_failed`, `dial-turn` `20 -> 9`, `door-unlock` `20 -> 12`, `plate-slide-back` `20 -> 12`, `button-press-wall` `20 -> 14`).
4. **Perturbation amplification (`Noisy`: `514 / 1000` vs. `775 / 1000`, `-26.1 pp`)**: Under `0.02` Gaussian jitter and `10%` gripper flips, open-loop `grasp` success drops to `105 / 320` (`32.8%`) because mid-carry drops cannot be detected, whereas `CL_Full` verifies `rose_with_hand` and re-grasps (`240 / 320 = 75.0%`).

### 4.2 Why Blind One-Shot LLM Python Scripts Cannot Replace Exploratory Play (`knowledge_mw`)
1. **End-effector TCP floor clamp deadlock (`OneShot_PerTask` `grasp` clean: `122 / 320 = 38.1%` vs. `CL_Full`: `309 / 320 = 96.6%`)**: Many independent one-shot policies (`bin-picking.py`, `pick-place.py`, `assembly.py`, `sweep.py`) guard gripper closure on `hand_pos[2] - obj_pos[2] < 0.015` (or `< 0.025`). Because Meta-World's table/bin floor clamps the Sawyer TCP at `hand_min_z ≈ 0.045` while `obj_pos[2] ≈ 0.02`, `dz` plateaus at `~0.025–0.03` and the state machine never closes the gripper (`0 / 20`). `OneShot_Universal` bypassed this deadlock via a 7-step `TIMEOUT` waypoint advance (`283 / 320` clean on `grasp`), but because its waypoints are built once from `obs0`, it collapses to **`76 / 320` (`23.8%`)** under noisy execution.
2. **Unobservable 3D hinge contact frames (`OneShot_Universal` `rotate` clean: `25 / 160 = 15.6%` vs. `CL_Full`: `140 / 160 = 87.5%`)**: `OneShot_Universal` scores `0 / 20` on `door-open`, `door-lock`, `door-unlock`, `faucet-open`, and `faucet-close` (`5 / 20` on `dial-turn`), where contact offsets (`along`, `vperp`, `lateral`) and rotation direction must be discovered empirically.
3. **Hidden goals and wall heights**: `plate-slide-back` (`0 / 20` `OneShot_Universal`, `4 / 20` `OneShot_PerTask` vs. `20 / 20` `CL_Full`) and `button-press-wall` (`9 / 20` vs. `20 / 20`).
4. **Complementary semantic priors on `hammer` and `box-close`**: On `hammer` (`20 / 20` vs. `7 / 20`) and `box-close` (`19 / 20` vs. `9 / 20`), `OneShot_Universal` outperforms `feedback_mw.py`'s generic family template via task-specific object-seating priors. Even taking the per-task oracle maximum `max(OneShot_Universal, OneShot_PerTask)` across all 50 tasks yields `862 / 1000` (`86.2%`; `481 / 540 = 89.1%` on `STAY-27`), remaining well below `feedback_mw.py` (`925 / 1000 = 92.5%`; `537 / 540 = 99.4%` on `STAY-27`).

---

## 5. Per-Task Results Across All 50 Tasks (`20` `BED_SEEDS` per Cell, `Clean / Noisy`)

Full machine-readable counts are stored in [`prof_ablations_per_task.csv`](prof_ablations_per_task.csv), [`prof_ablations_open_vs_closed.json`](prof_ablations_open_vs_closed.json), and [`prof_ablations_oneshot_eval.json`](prof_ablations_oneshot_eval.json).

| Task | Family | Split | `OL_Dir` (C/N) | `OL_Sim` (C/N) | `CL_NoRec` (C/N) | `CL_Full` (C/N) | `OneShot_Uni` (C/N) | `OneShot_PT` (C/N) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `assembly` | insert | OTHER_23 | 20 / 9 | 20 / 11 | 20 / 17 | **20 / 17** | 20 / 1 | 0 / 9 |
| `basketball` | grasp | OTHER_23 | 20 / 5 | 19 / 2 | 20 / 3 | **20** / 3 | **20** / 2 | **20** / 3 |
| `bin-picking` | grasp | STAY_27 | 16 / 4 | 12 / 6 | 20 / 10 | **20 / 10** | 15 / 0 | 0 / 3 |
| `box-close` | grasp | OTHER_23 | 1 / 0 | 0 / 3 | 9 / 14 | 9 / **17** | **19** / 8 | 0 / 0 |
| `button-press` | press | STAY_27 | 20 / 10 | 20 / 8 | 20 / 17 | **20** / 19 | **20** / 12 | **20 / 20** |
| `button-press-topdown` | press | OTHER_23 | 20 / 20 | 20 / 19 | 20 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
| `button-press-topdown-wall` | press | STAY_27 | 20 / 20 | 20 / 20 | 20 / 19 | **20** / 19 | **20 / 20** | **20 / 20** |
| `button-press-wall` | press | STAY_27 | 20 / 7 | 15 / 4 | 14 / 7 | **20** / 6 | 9 / **9** | 9 / **9** |
| `coffee-button` | press | STAY_27 | 0 / 16 | 20 / 20 | 0 / 13 | **20** / 19 | **20 / 20** | 5 / 18 |
| `coffee-pull` | grasp | OTHER_23 | 0 / 0 | 19 / 9 | 20 / 11 | **20** / 12 | 19 / 4 | 18 / **13** |
| `coffee-push` | push | STAY_27 | 17 / 8 | 15 / 11 | 19 / 19 | 19 / **19** | **20** / 7 | **20** / 18 |
| `dial-turn` | rotate | OTHER_23 | 0 / 1 | 20 / 19 | 9 / 20 | **20 / 20** | 5 / 18 | **20 / 20** |
| `disassemble` | insert | OTHER_23 | 18 / 7 | 10 / 9 | 19 / 18 | **19 / 18** | **19** / 10 | **19** / 17 |
| `door-close` | rotate | STAY_27 | 0 / 0 | 0 / 2 | 20 / 20 | **20 / 20** | **20 / 20** | 0 / 0 |
| `door-lock` | rotate | STAY_27 | 20 / 18 | 20 / 16 | 20 / 20 | **20** / 19 | 0 / 9 | **20 / 20** |
| `door-open` | rotate | OTHER_23 | 20 / 17 | 0 / 0 | 20 / 20 | **20 / 20** | 0 / 3 | 0 / 0 |
| `door-unlock` | rotate | OTHER_23 | 14 / 11 | 12 / 12 | 12 / 15 | **20 / 18** | 0 / 7 | **20** / 17 |
| `drawer-close` | linear | OTHER_23 | 20 / 20 | 20 / 20 | 20 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
| `drawer-open` | linear | OTHER_23 | 20 / 15 | 19 / 12 | 20 / 20 | **20 / 20** | **20 / 20** | **20** / 18 |
| `faucet-close` | rotate | STAY_27 | 20 / 8 | 20 / 20 | 20 / 20 | **20 / 20** | 0 / 0 | **20 / 20** |
| `faucet-open` | rotate | STAY_27 | 20 / 10 | 20 / 17 | 20 / 12 | **20** / 12 | 0 / 0 | **20 / 20** |
| `hammer` | insert | OTHER_23 | 0 / 0 | 5 / 9 | 7 / 16 | 7 / 16 | **20** / 15 | **20 / 20** |
| `hand-insert` | grasp | OTHER_23 | 20 / 9 | 19 / 13 | 20 / 20 | **20 / 20** | 14 / 4 | **20** / 18 |
| `handle-press` | press | STAY_27 | 20 / 19 | 20 / 20 | 20 / 17 | **20** / 17 | 0 / 15 | 11 / 10 |
| `handle-press-side` | press | STAY_27 | 20 / 20 | 20 / 19 | 20 / 19 | **20** / 17 | **20** / 10 | 3 / 15 |
| `handle-pull` | linear | STAY_27 | 0 / 1 | 20 / 5 | 20 / 4 | **20** / 4 | 19 / **20** | 17 / 3 |
| `handle-pull-side` | linear | STAY_27 | 0 / 1 | 20 / 3 | 20 / 9 | **20** / 8 | 2 / 7 | **20** / 2 |
| `lever-pull` | rotate | OTHER_23 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |
| `peg-insert-side` | insert | STAY_27 | 0 / 0 | 20 / 12 | 20 / 16 | **20 / 17** | **20** / 7 | **20** / 16 |
| `peg-unplug-side` | insert | OTHER_23 | 18 / 9 | 20 / 11 | 20 / 19 | **20 / 19** | **20** / 9 | **20** / 7 |
| `pick-out-of-hole` | grasp | STAY_27 | 20 / 2 | 20 / 2 | 20 / 10 | **20 / 10** | **20** / 2 | **20** / 8 |
| `pick-place` | grasp | OTHER_23 | 20 / 7 | 18 / 5 | 20 / 14 | **20 / 14** | **20** / 4 | 0 / 11 |
| `pick-place-wall` | grasp | OTHER_23 | 20 / 5 | 20 / 4 | 20 / 12 | **20 / 12** | **20** / 5 | 0 / 5 |
| `plate-slide` | push | STAY_27 | 1 / 8 | 20 / 9 | 15 / 12 | **20** / 10 | **20 / 19** | **20 / 19** |
| `plate-slide-back` | grasp | STAY_27 | 0 / 9 | 0 / 0 | 12 / 11 | **20 / 17** | 0 / 0 | 4 / 6 |
| `plate-slide-back-side` | grasp | STAY_27 | 0 / 3 | 0 / 1 | 16 / 17 | **20 / 20** | 16 / 13 | 0 / 0 |
| `plate-slide-side` | push | STAY_27 | 20 / 14 | 20 / 15 | 19 / 18 | 18 / 17 | **20 / 19** | **20 / 19** |
| `push` | grasp | OTHER_23 | 20 / 8 | 20 / 10 | 20 / 20 | **20** / 19 | **20** / 7 | **20** / 15 |
| `push-back` | grasp | STAY_27 | 20 / 15 | 20 / 13 | 20 / 20 | **20 / 20** | **20** / 17 | 0 / 0 |
| `push-wall` | grasp | OTHER_23 | 20 / 8 | 20 / 8 | 20 / 15 | **20 / 15** | **20** / 5 | 0 / 1 |
| `reach` | reach | OTHER_23 | 20 / 20 | 20 / 20 | 20 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
| `reach-wall` | reach | STAY_27 | 20 / 20 | 20 / 20 | 20 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
| `shelf-place` | grasp | STAY_27 | 20 / 6 | 18 / 7 | 20 / 14 | **20 / 12** | **20** / 0 | **20** / 8 |
| `soccer` | push | OTHER_23 | 10 / 5 | 12 / 5 | 13 / 7 | **13** / 7 | 7 / **10** | 5 / 3 |
| `stick-pull` | tool | OTHER_23 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `stick-push` | tool | OTHER_23 | 20 / 8 | 19 / 11 | 20 / 19 | **20** / 19 | **20** / 9 | **20 / 20** |
| `sweep` | grasp | STAY_27 | 20 / 5 | 19 / 8 | 20 / 19 | **20 / 19** | **20** / 3 | 0 / 4 |
| `sweep-into` | grasp | STAY_27 | 20 / 7 | 19 / 14 | 20 / 19 | **20 / 20** | **20** / 2 | 0 / 3 |
| `window-close` | linear | STAY_27 | 12 / 14 | 20 / 10 | 20 / 14 | **20** / 17 | **20 / 20** | **20 / 20** |
| `window-open` | linear | STAY_27 | 20 / 20 | 20 / 20 | 20 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
