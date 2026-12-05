# Project status: LLM agents in LLF-Bench Meta-World with learned feedback

_Last updated: 2026-12-04_

**Goal.** Replace LLF-Bench's misleading feedback with a *feedback program*. An LLM (Gemini) then solves Meta-World
tasks in context, with no finetuning. The program reads only `observation['observation']`, the full `info`, the
image, this episode's steps, and knowledge it learned from many logged episodes.

**What the program may never read:**
- the scripted expert policy;
- `observation['feedback']` (the expert generates it);
- `observation['instruction']` (it says "0 opens the gripper", which is wrong);
- constants copied from the env's source code.

**What it may assume:** what each observation key means, that an action is `[x, y, z, g]` with g in [-1, 1], and
the task goal. It learns everything else from play.

---

## 1. Where things stand

| Task | Feedback program | Status |
|---|---|---|
| hand-insert | `feedback_hand_insert_v4.py` (learned, strict levels) | **Rerunning** all three levels × both models (v3 results below are superseded for level comparisons) |
| assembly | `feedback_assembly_v2.py` (learned, strict levels) | **Rerunning** all three levels × both models (v1 leaked the placement coordinates at every level) |
| pick-place | `feedback_pick_place_v1.py` (learned, strict levels) | **Running** the full grid (Gemini started 23:47; qwen starts after its strict-level queue) |

**Feedback levels (same rule in both v4 and v2, so levels compare across tasks):**
- `facts`: stage and its goal in words, the current state (distances, hold status, gripper reading), what happened
  (progress, drops, blocked moves) and what past play showed about the env. No commands and no number that gives a
  target, a height to go to or a move.
- `direction`: facts + `Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper` (relative; never the absolute
  target and never the action's gripper value).
- The task instruction (same at every level) also holds only facts: no "carry at z ..." or "lower to ..." advice.
  It must state the full final target, so `facts` is solvable: hand-insert gets it as `goal_pos` + "success: puck
  within 0.05 of goal_pos"; assembly states the learned success condition: wrench_pos - peg_pos about (+0.12, +0.00)
  in x, y within ~0.04, and wrench_pos about 0.05 below peg_pos in z (successes: 0.08 to 0.01 below).
- `action`: direction + `Suggested next action: [x, y, z, g]`.
- Each level's text is exactly the level below plus that one line (checked on 40 scripted episodes).
- **Same wording in both tasks** so levels compare fairly across tasks: one instruction template (task line, action,
  controller, gripper facts, env limits, success condition, feedback note), the same stage-goal sentences, the same
  state lines (`<object key> is d sideways from <target> and dz from <ref> in z`) and the same progress notes
  (sideways while carrying, 3-D in the last stage). Only task facts differ (names, env limits, success condition).

### Gemini results (model `gemini-3.5-flash-lite`, temperature 0, at most 30 steps, seeds 1–N)

Runs folders are named `runs_<task>_<feedback version>_<mode>_<model>` (model: `gemini-3.5-flash-lite`, `qwen2.5-7b`, ...):
- `runs_<task>_original` = LLF-Bench's own instruction and feedback, no program.
- `runs_<task>_v3_action` = program v3 at `--fb_level action`, with the program's own instruction.
- Gemini folders still being written keep their old name until they finish.
- A suffix such as `-envinstr` marks a variant, here: the program's feedback with the env's instruction.

**Run grid, strict levels (hand-insert v4, assembly v2; each cell = seeds 1–30).** Use this grid to compare levels.

| Task / model | original | action | direction | facts |
|---|---|---|---|---|
| hand-insert / Gemini | 18/30 | **30/30** (6.0 steps) | **30/30** (6.7 steps) | **30/30** (6.5 steps) |
| hand-insert / qwen2.5:7b | 23/30 | queued | running | **6/30** (8.5 steps) |
| assembly / Gemini | 3/30 | **30/30** (6.4 steps) | **30/30** (6.6 steps) | **4/30** |
| assembly / qwen2.5:7b | 6/30 | queued | **22/30** (7.0 steps) | **0/30** |

Assembly `facts` failures (checked on the logs): no episode got the wrench onto the peg. During carry Gemini aimed
the hand at peg_pos itself in 28/30 episodes (qwen 8/30) instead of the placement point 0.12 to its +x, so the
wrench hit the peg and fell; only 8/30 Gemini episodes ever aimed near the placement point. Every failed episode of
both models ended back in stage 1 (wrench dropped). So under strict `facts` the instruction's offset sentence is
not enough for these models; `direction` (relative move) fixes it (30/30).

Queue order (Gemini and qwen in parallel): assembly facts → hand-insert facts → assembly direction → hand-insert
direction → assembly action → hand-insert action. Folders: `runs_assembly_v2_<level>_<model>`, `runs_hand-insert_v4_<level>_<model>`.

**Run grid, pick-place (program v1, same level rule; seeds 1–30).** Queue order per model: facts → direction →
action → original. Folders `runs_pick-place_v1_<level>_<model>`, `runs_pick-place_original_<model>`.

| Model | original | action | direction | facts |
|---|---|---|---|---|
| Gemini | queued | queued | queued | running (5/5 so far, ~4 steps) |
| qwen2.5:7b | queued | queued | queued | queued |

**Old run grid (hand-insert v3, assembly v1): levels NOT comparable across tasks.** Assembly v1 gave the placement
point's coordinates and step commands at every level, so its `direction`/`facts` were close to `action`.

| Task / model | original | action | direction | facts |
|---|---|---|---|---|
| hand-insert / Gemini | 18/30 | 30/30 | 30/30 | 27/30 |
| hand-insert / qwen2.5:7b | 23/30 | 30/30 | 11/30 | 8/30 |
| assembly / Gemini | 3/30 | 30/30 | 30/30 | 30/30 |
| assembly / qwen2.5:7b | 6/30 | 30/30 | 30/30 | 30/30 |

| Task | Setup | Runs folder | Success | Note |
|---|---|---|---|---|
| hand-insert | Original LLF-Bench (env instruction + env feedback) | `runs_hand-insert_original_gemini-3.5-flash-lite` | **18/30**, 21.3 steps (successes) | Done. 8 invalid replies |
| hand-insert | v3 feedback + v3's own instruction, `--fb_level action` (exact target) | `runs_hand-insert_v3_action_gemini-3.5-flash-lite` | **30/30**, 5.3 steps | Done |
| hand-insert | v3 feedback + v3 instruction, `--fb_level direction` (relative move, no exact target) | `runs_hand-insert_v3_direction_gemini-3.5-flash-lite` | **30/30**, 6.6 steps | Done. 1 invalid reply |
| hand-insert | v3 feedback + v3 instruction, `--fb_level facts` (no move given) | `runs_hand-insert_v3_facts_gemini-3.5-flash-lite` | **27/30**, 7.3 steps | Done. 7 invalid replies |
| hand-insert | v3 feedback + env instruction | `runs_hand-insert_v3_action-envinstr` (deleted) | 10/10 | Reference only; folder deleted 2026-12-04 |
| hand-insert | **qwen2.5:7b (Ollama, Q4_K_M)**: v3 feedback + v3 instruction, `action` | `runs_hand-insert_v3_action_qwen2.5-7b` | **30/30**, 5.6 steps | Done. 0 invalid replies, ~6 s/step on the M1 |
| hand-insert | qwen2.5:7b: original LLF-Bench (env instruction + env feedback) | `runs_hand-insert_original_qwen2.5-7b` | **23/30**, 9.0 steps | Done. 0 invalid replies |
| hand-insert | qwen2.5:7b: v3 feedback + v3 instruction, `direction` | `runs_hand-insert_v3_direction_qwen2.5-7b` | **11/30**, 9.1 steps | Done |
| hand-insert | qwen2.5:7b: v3 feedback + v3 instruction, `facts` | `runs_hand-insert_v3_facts_qwen2.5-7b` | **8/30**, 6.8 steps | Done |
| hand-insert | v1 feedback (first version), action level | (deleted) | 5/10 | Older run; folder deleted 2026-12-04 |
| hand-insert | Early baseline: `agent_meta.py`, env instruction + env feedback (2026-11-29) | `runs/` (deleted) | 4/10 | Seeds 2, 5, 6, 7 succeeded |
| assembly | Early baseline: `agent_meta.py`, env instruction + env feedback (2026-11-28) | `runs/` (deleted) | 0/10 | All seeds 1–10 used 30 steps |
| assembly | v1 feedback + v1's own instruction, `action` | `runs_assembly_v1_action_gemini-3.5-flash-lite` | **30/30**, 6.7 steps | Done. 1 invalid reply |
| assembly | Original LLF-Bench (env instruction + env feedback) | `runs_assembly_original_gemini-3.5-flash-lite` | **3/30**, 22.3 steps | Done. 15 invalid replies |
| assembly | v1 feedback + v1 instruction, `direction` | `runs_assembly_v1_direction_gemini-3.5-flash-lite` | **30/30**, 6.4 steps | Done 12-05 15:10. 0 invalid replies |
| assembly | v1 feedback + v1 instruction, `facts` | `runs_assembly_v1_facts_gemini-3.5-flash-lite` | **30/30**, 6.2 steps | Done 12-05 15:25. 5 invalid replies |
| assembly | qwen2.5:7b: v1 feedback + v1 instruction, `action` | `runs_assembly_v1_action_qwen2.5-7b` | **30/30**, 6.5 steps | Done |
| assembly | qwen2.5:7b: v1 feedback + v1 instruction, `direction` | `runs_assembly_v1_direction_qwen2.5-7b` | **30/30**, 5.8 steps | Done |
| assembly | qwen2.5:7b: v1 feedback + v1 instruction, `facts` | `runs_assembly_v1_facts_qwen2.5-7b` | **30/30**, 5.3 steps | Done |
| assembly | qwen2.5:7b: original LLF-Bench (env instruction + env feedback) | `runs_assembly_original_qwen2.5-7b` | **6/30**, 8.0 steps | Done 12-05 15:38. 0 invalid replies |

All of these use the edited SYSTEM prompt, which no longer says "0 to open". Mean total reward is not comparable
across setups: reward is summed per step, so long failing episodes collect more of it (original 43.3 vs v3 21.6).

### Scripted-follower tests (no LLM; a script executes the "Suggested next action", with optional noise)

| Task | Program | Exact | Noise σ=0.02 | Noise σ=0.04 | Gripper closed too early |
|---|---|---|---|---|---|
| hand-insert | v3 (learned) | 100/100 | 91/100 | 38/100 | 50/50 (env feedback: 0/50) |
| hand-insert | v2 (from the expert; reference) | 100/100 | 96/100 | 51/100 | 47/50 |
| assembly | v1 (learned) | 100/100 | 79/100 | 15/100 | 50/50 (env feedback: 0/50) |

### Running now / next
- **Open models via Ollama** (this Mac: M1, 16 GB, so 7–8B models at 4-bit). Ollama 0.40 is installed and running.
  Models downloaded: `llama3.2` (3B, 2.0 GB; too weak: it repeats one action) and `qwen2.5:7b` (4.7 GB; main model).
  No others. Example:
  `python optimize_meta.py --backend ollama --model qwen2.5:7b --env_names hand-insert --n_runs 30 --no_display
  --feedback_program feedback_hand_insert_v3.py --fb_level action --instruction program --runs_root runs_hand-insert_v3_action_qwen2.5-7b`
  (Ollama defaults: no pacing, no images unless `--image_len 1` with a vision model.)
- **Rerunning 7 episodes hit by the old invalid-reply bug** (the hand went to [0, 0, 0] instead of staying put):
  hand-insert original seeds 3, 14, 21, 23, 27 and assembly original seeds 4, 8. They were failures; they are deleted and
  queued to rerun with the fixed runner when the Gemini quota resets. The old logs are in git (commit `ffa0073`).
- **Gemini free tier: 500 requests per day per key/project for this model.** Run one condition at a time.
- `finish_one.sh <env> <runs_root> ...` (scratchpad) runs one setup until 30 seeds are finished; if a run makes no
  progress (e.g. Gemini daily quota) it waits an hour and retries. `gemini_queue2.sh` and `qwen_queue2.sh` run the
  strict-level grid (logs `gemini_queue2.log`, `qwen_queue2.log`). Gemini uses 6 keys from `GEMINI_KEYS` (set only in the
  launching shell, never written to a file), one condition at a time: it switches key when one makes no progress
  (daily quota) and waits an hour only when all 6 fail. The first 4 keys ran out at 21:48 on 12-05 (two were partly used earlier
  that day; assembly `facts` took ~29 steps per episode, ~860 requests); quota resets ~16:00 CST 12-06 and the loop resumes itself.
- Possible later: reorganise the scripts into `agents/ feedback/ learning/ eval/ scratch/` (proposed; not done).

---

## 2. Pipeline (how a feedback program gets made)

```
collect_play.py  ──>  play_data/<env>/*.jsonl  ──>  analyze_*.py  ──>  knowledge/<env>.json  ──>  feedback_*.py
   (explore, or follow a program with noise)          (learns dynamics)                  (reads the knowledge)
        ^                                                                                         |
        └────────────── program-guided rounds (--program, --noise, --param_noise) <───────────────┘
eval_feedback_oracle.py / eval_env_feedback_recovery.py  ->  test without an LLM
optimize_meta.py --feedback_program ...                  ->  run Gemini
```

Typical commands:
```
python collect_play.py --env_name llf-metaworld-assembly-v2 --episodes 600 --seed_start 1000 --tag explore
python analyze_assembly.py                      # or analyze_play.py for hand-insert
python collect_play.py --env_name llf-metaworld-assembly-v2 --program feedback_assembly_v1.py --noise 0.03 \
       --param_noise "place_off=0.01,carry_z=0.03" --episodes 300 --seed_start 5000 --tag v1_round3
python eval_feedback_oracle.py --env_name llf-metaworld-assembly-v2 --program feedback_assembly_v1.py --seeds 1-100 --noise 0.02
python optimize_meta.py --env_names assembly --n_runs 30 --no_display --feedback_program feedback_assembly_v1.py \
       --fb_level action --instruction program --runs_root runs_assembly_v1_action_gemini-3.5-flash-lite
```
Seeds 1–100 are for evaluation. Play collection uses seeds 1000 and up.

---

## 3. Scripts

### Running the LLM
| File | What it does |
|---|---|
| `agent_meta.py` | The first basic runner: Gemini plays Meta-World with the env's own feedback. Read-only reference. |
| `optimize_meta.py` | **Main runner.** An LLM plays Meta-World tasks. `--backend gemini` (default; Google API, needs `GEMINI_API_KEY`) or `--backend ollama --model <tag>` (local open models via the Ollama server; `--num_ctx`, default 16384, and `--think on/off`). Options: `--feedback_program` (replaces the env's feedback), `--fb_level facts/direction/action`, `--instruction env/program`. Writes `runs_root/<env>/run_XX/` (`steps.jsonl`, frames, `meta.json` with backend, model, quantisation and digest, `summary.json`) plus `aggregate.json`. Skips finished seeds when re-run. Stops cleanly when the daily Gemini quota runs out. Saves a copy of the program and knowledge file each run used. |
| `agent_alf.py` | Early experiment: an agent loop on LLF-Bench ALFWorld. Not part of the Meta-World work. |

### Feedback programs
All share one API: `make_spec`, `parse_state`, `infer_stage`, `Record`, `make_feedback`, `make_instruction`, `supports`.

| File | What it is |
|---|---|
| `feedback_hand_insert_v4.py` | **Current hand-insert program.** v3 with strict levels (see section 1): same plan and learned values, only the feedback text changed. |
| `feedback_pick_place_v1.py` | **Current pick-place program.** Written from hand-insert v4: same plan, hold check, sentences and level rule; only the task parts differ (keys `puck_pos`/`gripper_distance_apart`; goal is a point in the air; last stage brings the held puck onto goal_pos and keeps it there). |
| `feedback_assembly_v2.py` | **Current assembly program.** v1 with strict levels: same plan and learned values, only the feedback text changed (no placement coordinates or commands below `action`). |
| `feedback_hand_insert_v3.py` | Previous hand-insert program (used by the `_v3_` runs). Uses learned knowledge only. Stages: approach → grasp → carry → insert. Checks whether the puck is held using this episode's evidence before the learned prior. Writes its own instruction. Like assembly v1, it has no default values: if a learned fact is missing it raises an error. |
| `feedback_assembly_v1.py` | Previous assembly program (used by the `_v1_` runs). Uses learned knowledge only. Stages: approach → grasp (go down open, then close) → carry (to the learned wrench-to-peg offset) → place (lower; re-centre if it drifts). Has no default values: if a learned fact is missing it raises an error. |

### Learning from play
| File | What it does |
|---|---|
| `collect_play.py` | Logs play with no expert and no env feedback. Either random "macro" exploration, or following a program's suggestion with noise (`--program`, `--noise`). `--param_noise` randomizes the program's uncertain settings each episode. Supports hand-insert and assembly (the key map is in `KEYS_BY_ENV`). |
| `analyze_play.py` | hand-insert analyzer → `knowledge/llf-metaworld-hand-insert-v2.json` + `_report.txt`. Learns the controller, table/hole floor, gripper response, when the puck is held, grasp, carry, insert, the success radius, and what each `info` key means. `--runs` also reads LLM run logs (never their feedback text). |
| `analyze_pick_place.py` | pick-place analyzer → `knowledge/llf-metaworld-pick-place-v2.json` + `_report.txt`. Runs `analyze_assembly.py`'s generic analysis (controller, floor, gripper, held model, grasp, carry, info) and adds the success radius (3-D or sideways), whether the puck was held at success, and how high goal_pos is. |
| `analyze_assembly.py` | assembly analyzer → `knowledge/llf-metaworld-assembly-v2.json` + `_report.txt`. Reuses the generic parts of `analyze_play.py` and adds the hand floor (open vs closed), the grasp start height, the carry height, the wrench-to-peg placement offset (from successes and `in_place_reward`), and checks on `info`. |
| `probe_env.py` | Older one-shot probe of env facts → `calibration/`. Used by v1 only. |

### Evaluation without an LLM
| File | What it does |
|---|---|
| `eval_feedback_oracle.py` | Runs the env's expert as a reference, and a script that follows the program's "Suggested next action" exactly or with noise. Checks that the program's advice can succeed at all. |
| `eval_env_feedback_recovery.py` | Applies the same mistake to two followers, one obeying the env's feedback and one obeying the program (noise, closing early, releasing once, lifting, a 4 cm offset), to see whether each recovers. `--env_name`, `--program`. |

### Old tests / scratch
| File | What it is |
|---|---|
| `test_meta.py`, `test_grid.py`, `test_alf.py`, `test_agents.py`, `testing.ipynb` | Early smoke tests of LLF-Bench environments (Meta-World, gridworld, ALFWorld). Not used by the pipeline. |
| `metaworld_envs.txt` | List of the registered `llf-metaworld-*` task names. |

---

## 4. Folders

| Folder | Contents | In git? |
|---|---|---|
| `knowledge/` | Learned dynamics per task (`<env>.json`) and readable reports (`<env>_report.txt`). **Read the reports to see what was learned.** | yes |
| `play_data/<env>/` | Logged play, one JSON line per step. hand-insert: 1,200 episodes. assembly: 1,800 (explore, explore2, v1_round1, v1_round2). pick-place: 1,800 (explore, v1_round1, v1_round2). | yes |
| `runs_hand-insert_original_gemini-3.5-flash-lite/` | Gemini on hand-insert, original LLF-Bench setup. | yes (no images) |
| `runs_hand-insert_v3_action_gemini-3.5-flash-lite/` | Gemini on hand-insert, v3 feedback + v3 instruction. | yes |
| `runs_assembly_v1_action_gemini-3.5-flash-lite/` | Gemini on assembly, v1 feedback + v1 instruction. | yes |
| `runs_assembly_original_gemini-3.5-flash-lite/` | Gemini on assembly, original LLF-Bench setup. | yes (no images) |
| `runs_hand-insert_v3_direction_gemini-3.5-flash-lite/`, `runs_hand-insert_v3_facts/` | Gemini on hand-insert, v3 at the `direction` / `facts` levels. | yes |
| `calibration/` | Output of `probe_env.py` (used by v1 only). | yes |
| `patches/` | `llf-bench-local.diff`: our one local change to LLF-Bench, plus the upstream commit it applies to. | yes |
| `LLF-Bench/` | Clone of microsoft/LLF-Bench (the env). | no (own repo) |
| `alfworld_data/` | ALFWorld game data (2.3 GB). | no |

---

## 5. What the env gets wrong (measured)
- **Instruction:** says "0 means opening" the gripper. 0 only creeps open (to 0.4–0.6); −1 opens fully.
- **Feedback:** it's the expert's next target. Its "you're getting closer" messages track that target, not task
  progress, so after any mistake it can't guide the agent back. Example: a follower that obeys the env's feedback
  never recovers after closing the gripper early (0/50).
- **`info`:**
  - `grasp_success` means "grasped and lifted", not "holding".
  - On assembly, `obj_to_target` is always 0, and `near_object` doesn't measure distance to the wrench.

---

## 6. Change log
- **2026-12-05 23:59:** Corrected hand-insert v4 `facts` Gemini from 7.5 to 6.5 steps (the 7.5 counted every
  episode's t=0 line; all other step numbers are the mean over successful episodes). Copied the code (no runs or
  play data) to the team repo CommE5069-Team19, branch `waitingweng/initial`, folder `scripts/learned-feedback/`.
- **2026-12-05 23:50:** Pick-place round 2 (400 episodes, seeds 4000–4399) done; knowledge rebuilt from all 1,800
  episodes (grasp holds 81% if open first, n=819; puck held at 91% of successes). Learned values barely moved;
  the program follows to 70/70 on seeds 31–100 (4.6 steps); with 0.02 action noise 54/56/62 of 70 vs 59/61/60 with
  the explore-only knowledge (same spread, so the full knowledge is kept, as for the other tasks). Queued the
  pick-place grid (`gemini_queue3.sh`, `qwen_queue3.sh`; the qwen one waits for `qwen_queue2.sh` to finish).
  Gemini uses 7 keys, newest first. First Gemini `facts` episodes: 5/5 in 4–5 steps.
- **2026-12-05 23:39:** Committed the code, `PROJECT_STATUS.md`, knowledge and all finished runs folders (everything
  except `runs_hand-insert_v4_direction_qwen2.5-7b`, still running). Pick-place program round 1 (400 episodes,
  seeds 3000–3399) finished and is included.
- **2026-12-05 23:37:** Pick-place: 1,000 exploration episodes → `knowledge/llf-metaworld-pick-place-v2.json`
  (success: puck within 0.07 of goal_pos in 3-D; goal 0.04–0.27 above the resting puck; grasp holds 31% if open
  first vs 4% if already closed). `feedback_pick_place_v1.py` fix: the hold check now counts only pull/lift moves
  as evidence (a downward closing move made it call a fresh grasp "not held" and reopen, 0/70); then following its
  suggested actions: 70/70 on seeds 31–100 (4.7 steps; expert 4.3), 60/70 with 0.02 action noise. Level check on
  seeds 31–50: no coordinates or commands below `action`, levels nest exactly. Seeds 1–30 not used for tuning.
  `eval_feedback_oracle.py --verbose` now prints pick-place's gripper key. Collecting program round 1 (seeds 3000–3399).
- **2026-12-05 23:26:** Gemini strict grid complete: action 30/30 on both tasks (hand-insert 6.0 steps, assembly 6.4).
  qwen assembly v2 `direction` 22/30 (7.0 steps); qwen continues with hand-insert `direction`, then both `action`
  runs. A 7th Gemini key was given; it is used when the pick-place Gemini runs start (env variable only).
- **2026-12-05 ~22:45 (estimated):** Started pick-place (`llf-metaworld-pick-place-v2`), built like the other two tasks.
  `collect_play.py` now knows its keys (`puck_pos`, `gripper_distance_apart`) and has an `air_goal` exploration
  mode (last phase moves the object toward goal_pos in 3-D with a random z error); collecting 1,000 exploration
  episodes (seeds 1000–1999). New `analyze_pick_place.py` and `feedback_pick_place_v1.py` (from hand-insert v4).
- **2026-12-05 22:30:** Strict grid: hand-insert v4 `direction` Gemini 30/30 (6.7 steps); assembly v2 `direction`
  Gemini 30/30 (6.6 steps); hand-insert v4 `facts` qwen 6/30 (8.5 steps). Running: assembly v2 `action` Gemini,
  assembly v2 `direction` qwen.
- **2026-12-05 22:04:** Added 2 more Gemini keys (6 in rotation, the 2 new ones first); the Gemini queue resumed on
  assembly v2 `direction`. Checked the strict programs on the failure logs: stage tracking, drop detection and hold
  notes were correct in the failed episodes; failures are the model's moves (assembly: aiming at peg_pos; qwen
  hand-insert `facts`: 22 of 24 failures repeat one action 5+ times; 14 reached carry and lost the puck).
- **2026-12-05 21:58:** Strict-grid results so far: hand-insert v4 `facts` Gemini 30/30 (6.5 steps); assembly v2
  `facts` Gemini 4/30, qwen 0/30 (models aim the hand at peg_pos instead of the +0.12 placement point and knock the
  wrench off); assembly v2 `direction` Gemini 21/22 so far; hand-insert v4 `facts` qwen running (4/26). All 4 Gemini
  keys hit the daily quota at 21:48; the queue waits and resumes after the reset (~16:00 CST 12-06).
- **2026-12-05 19:06:** Gemini queue now has 4 keys and switches key on quota (`finish_one.sh` reads `GEMINI_KEYS`);
  still one Gemini condition at a time. qwen queue untouched.
- **2026-12-05 19:01:** Made v2 and v4 word-for-word parallel (instruction template, stage goals, state lines,
  progress notes, far-target note now uses the learned max move instead of a hard-coded 0.2), added "from hand_pos"
  to the `direction` line, and named assembly's success point "the final target point". Progress notes now measure
  sideways distance while carrying (lifting no longer reads as "moved AWAY"). Deleted the 4 episodes run before this
  and restarted all 12 runs.
- **2026-12-05 (between 15:45 and 19:01; time not recorded):** Rule: `facts` must be solvable, so the final target must be known. Assembly v2's instruction
  now states the whole learned success condition (x, y offset from the peg + radius ~0.04, and wrench_pos ~0.05 below
  peg_pos in z; `place.radius` and `place.success_obj_dz` are now required facts), and its place-stage line reports
  the current wrench-to-peg height (a state). Hand-insert v4 unchanged (goal_pos is in the observation). Deleted the
  8 assembly episodes run with the previous instruction and restarted all 12 runs.
- **2026-12-05 (between 15:45 and 19:01; time not recorded):** Tightened the levels before the reruns got far: `facts` no longer states learned target
  heights or grasp/place thresholds ("carried at hand z about 0.23", "pushed down to z about 0.00", "sent to about
  +0.01"); `direction` says "open/close the gripper" instead of the action's g value; assembly's instruction no longer
  says "carry it at hand z ... then lower the hand to ...", and hand-insert's says "in past play a carried puck stayed
  held 72% ..." instead of "keep it closed". Checked again on 40 scripted episodes: no target numbers or commands below
  their level, and each level = the level below + one line. Deleted the 4 episodes run with the previous text and
  restarted all 12 runs.
- **2026-12-05 (between 15:45 and 19:01; time not recorded):** **Strict feedback levels, same rule for both tasks.** Analysis of the old grid: assembly v1
  stated the placement point's coordinates and commands ("close the gripper now", "lower the hand to z about ...") at
  every level, and hand-insert v3 also gave commands ("set z to about 0.00") at every level; hand-insert direction/
  facts feedback had 0% absolute coordinates vs 36–41% for assembly, which is why qwen did 30/30 on assembly at every
  level but 11/30 and 8/30 on hand-insert. New `feedback_assembly_v2.py` and `feedback_hand_insert_v4.py`: identical
  plan, hold check and targets to v1/v3 (diffed); only the text changed so that facts = state + learned constants,
  direction = + relative move, action = + absolute action. Diagnostic notes rephrased as facts in both. Queued all
  12 runs (2 tasks × 3 levels × Gemini/qwen, seeds 1–30); `original` runs are unaffected and kept.
- **2026-12-05 ~15:45 (estimated; last run ended 15:38):** **Run grid complete** (every task × model × condition, seeds 1–30). Assembly Gemini `direction`
  30/30 (6.4 steps), `facts` 30/30 (6.2 steps); assembly qwen original 6/30 (8.0 steps). These used the unchanged
  `feedback_assembly_v1.py` (hash `3a053452735d`) or no program, so the v3 edit does not touch them. No runs are queued.
- **2026-12-05 ~15:40 (estimated):** `feedback_hand_insert_v3.py` no longer has hand-written fallback values (several matched v2's
  expert-derived constants). It now loads its 16 learned facts through a `REQUIRED` list and raises an error if one is
  missing, like `feedback_assembly_v1.py`; the gripper's closed reading in the instruction is also learned now. Behaviour
  is unchanged, because the knowledge file already supplied every value: same settings and same instruction text, and
  the scripted follower gets 30/30 on seeds 1–30 with no noise, before and after. Its code hash changes from
  `cd33fa4f028f` to `05d893bd5bac`, so later hand-insert runs will save a new program copy. Small fixed tolerances in the
  logic (e.g. hover at least 0.05 above the puck) remain, as they do in assembly v1. The docstring now says the
  knowledge comes from scripted play only.
- **2026-12-05 ~15:15 (estimated):** Deleted `feedback_hand_insert.py` (v2, expert constants) and `feedback_hand_insert_v1.py`
  (first version); both are in git history. Defaults and examples in `eval_env_feedback_recovery.py`,
  `eval_feedback_oracle.py` and `probe_env.py` now point at `feedback_hand_insert_v3.py`.
- **2026-12-05 15:07:** Restarted the remaining runs with rewritten scratchpad scripts (`finish_one.sh`, `gemini_queue.sh`;
  logs `gemini_queue.log`, `qwen_queue.log`), under `caffeinate` so the Mac doesn't sleep. Gemini uses a new 7th key,
  passed only as an environment variable at launch (keys 1–6 are not set in the shell since the restart). Gemini queue:
  assembly `direction` seeds 25–30, then assembly `facts` 1–30. qwen: assembly original seeds 17–30, in parallel.
- **2026-12-05 15:05:** The Mac restarted (~14:57), which cleared the scratchpad queue scripts; nothing is running.
  Left: assembly Gemini `direction` seeds 25–30 (stopped 01:55), assembly Gemini `facts` (not started), assembly
  qwen original seeds 17–30 (stopped 02:46 in seed 17). Filled in the finished results; renamed `runs_assembly_original`
  to `runs_assembly_original_gemini-3.5-flash-lite`.
- **2026-12-04 23:00:** Rule: every task × model runs all four conditions (original, `action`, `direction`, `facts`).
  Added the missing Gemini assembly `direction` and `facts` runs to the Gemini queue; added the run-grid table.
- **2026-12-04 22:55:** Added a 6th Gemini key (keys 1–5 out of quota until ~16:00 on 12-05). Gemini queue: assembly
  original seeds 29–30, then hand-insert v3 `facts`, which now writes straight to `runs_hand-insert_v3_facts_gemini-3.5-flash-lite`.
- **2026-12-04 20:50:** Queued qwen2.5:7b with the original LLF-Bench feedback on hand-insert and assembly (seeds 1–30),
  after the qwen assembly runs. `runs_assembly_original` gets `_gemini-3.5-flash-lite` when its last seeds finish.
- **2026-12-04 20:40:** Gemini hand-insert original finished: **18/30** (the 5 reruns gave 2 more successes). Gemini
  v3 `direction`: **30/30**, 6.6 steps. Both folders renamed with `_gemini-3.5-flash-lite`. qwen `direction`: 6/12 so far.
- **2026-12-04 20:25:** Runs folders now end with the playing model. Renamed the finished Gemini folders to
  `runs_hand-insert_v3_action_gemini-3.5-flash-lite` and `runs_assembly_v1_action_gemini-3.5-flash-lite`. The folders
  the Gemini queue is still writing (`runs_hand-insert_original_gemini-3.5-flash-lite`, `runs_hand-insert_v3_direction_gemini-3.5-flash-lite`,
  `runs_assembly_original`, `runs_hand-insert_v3_facts_gemini-3.5-flash-lite`) get the suffix when they finish.
- **2026-12-04 20:20:** Deleted `runs_hand-insert_v1_action` (5/10, kept in the results table) and
  `runs_hand-insert_v1_facts` (1 partial episode).
- **2026-12-04 20:16:** Queued qwen2.5:7b on assembly (v1 feedback at `action`, `direction`, `facts`; seeds 1–30),
  run one after another once the qwen hand-insert runs finish.
- **2026-12-04 20:15:** Added a 5th Gemini key. Queue reordered so the runs closest to done go first: hand-insert
  original reruns → v3 `direction` → assembly original → v3 `facts`. Started qwen2.5:7b on hand-insert at
  `direction`, then `facts` (local, no quota).
- **2026-12-04 20:05:** All 4 Gemini keys hit the daily quota (reset ~16:00 on 12-05). Assembly original at 3/22
  (seeds 4 and 8 reran: both failed). The queue keeps retrying hourly and resumes on its own.
- **2026-12-04 19:05:** **qwen2.5:7b (local, Ollama) with v3 feedback at `action`: 30/30** on hand-insert, 5.6 steps,
  no invalid replies. Matches Gemini (30/30, 5.3 steps).
- **2026-12-04 18:45:** Added a 4th Gemini key (another new project). One queue now runs, in order: assembly original
  → hand-insert original reruns → hand-insert v3 `direction` → `facts`.
- **2026-12-04 18:45:** `qwen2.5:7b` downloaded. With v3 feedback (`action`) it solved hand-insert seeds 1–3 (5, 5, 7 steps,
  no invalid replies). The 30-seed run started.
- **2026-12-04 19:00:** Deleted the 7 failed episodes hit by the fallback bug (hand-insert original 3, 14, 21, 23, 27;
  assembly original 4, 8) so they rerun with the fix. hand-insert v3 `direction`: 6/6 so far.
- **2026-12-04 18:40:** `optimize_meta.py`: added `--backend ollama` (open models on this Mac). Fixed the invalid-reply
  fallback (it sent the hand to the origin) and `--image_len 0` (it attached every frame). Gemini path re-tested.
- **2026-12-04 18:20:** Deleted `runs_hand-insert_v3_action-envinstr` (v3 feedback + env instruction, 10/10); its result
  stays in the results table.
- **2026-12-04 18:10:** **Assembly with v1 feedback: 30/30** (6.7 steps). Renamed every runs folder to
  `runs_<task>_<version>_<mode>` (old names appear in the entries below). Fixed the queue for the hand-insert
  direction/facts runs, which never started because its wait check matched itself. Now running: assembly original,
  and hand-insert v3 direction (facts follows).
- **2026-12-04 17:55:** Deleted `runs/` (2 GB, oldest `agent_meta.py` baseline; never in git). Its results are kept in
  the table above: hand-insert 4/10, assembly 0/10.
- **2026-12-04 17:45:** Queued hand-insert v3 at `--fb_level direction` and `facts` (seeds 1–30) to test whether Gemini
  can work out the move itself without the exact suggested action.
- **2026-12-04 17:35:** Assembly with the original setup started alongside the v1 run instead of after it
  (`finish_one.sh` for each; replaces `finish_assembly.sh`).
- **2026-12-04 17:25:** Added a third key from a new Google Cloud project (its own 500/day). The assembly runs resumed.
- **2026-12-04 17:20:** The second key turned out to be in the same Google Cloud project, so it shares the 500/day
  quota and adds nothing. Runs resume when the quota resets. A key from a NEW project, or billing, would speed this up.
- **2026-12-04 17:15:** Added a second Gemini key (its own 500/day quota). The assembly runs resumed with
  automatic key switching (`finish_assembly.sh`); it replaces `finish_runs.sh` and `finish_asm_original.sh`.
- **2026-12-04 17:30:** Assembly v1 run: seed 1 succeeded, then the daily quota ran out. Queued the original-setup
  assembly run (`finish_asm_original.sh`) to start after it.
- **2026-12-04 17:07:** hand-insert original run finished: **16/30** (v3: 30/30). Assembly v1 Gemini run started.
- **2026-12-04:** Added this file.
  - Original hand-insert run resumed after the daily quota reset (13/26 so far).
  - Assembly Gemini run queued with an automatic retry loop.
  - Project committed to git (`bab664e`).
  - `optimize_meta.py` now stops cleanly on the daily quota and saves the knowledge file each run used.
- **2026-12-03/04:** Assembly built from scratch:
  - `analyze_assembly.py` and `feedback_assembly_v1.py`;
  - `collect_play.py` supports assembly, plus `--param_noise`;
  - 1,800 episodes collected over 2 guided rounds;
  - scripted follower: 100/100 exact, 79/100 at σ=0.02.
- **2026-12-03:**
  - `make_instruction` hook added (v3), and `--instruction` added to `optimize_meta.py`.
  - SYSTEM prompt no longer says "0 to open".
  - Gemini hand-insert comparison started.
- **Earlier:**
  - Learned-dynamics pipeline (`collect_play.py`, `analyze_play.py`, v3).
  - v2 fix of v1.
  - Measurements showing the env's feedback is misleading.
