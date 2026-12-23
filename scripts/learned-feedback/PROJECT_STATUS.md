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

**Generic program `feedback_mw.py`, latest full bench (2026-12-10, seeds 1-100, `mw_results/bench_all_startpose_sticky.txt`): 40/50 pass** under the gate clean >= 99/100, perturbed >= 90% of undisturbed episodes (lowered from 95% by the user on 2026-12-09; 36/49 under 95%); noise reported only.

| Family | Passing | Task | Clean | Perturbed (undisturbed) | Noise | Gate |
|---|---|---|---|---|---|---|
| reach | 2/2 | reach | 100/100 | 67/67 | 100/100 | pass |
|  |  | reach-wall | 100/100 | 60/60 | 100/100 | pass |
| press | 7/7 | button-press-topdown | 100/100 | 76/76 | 96/100 | pass |
|  |  | button-press-topdown-wall | 100/100 | 76/76 | 92/100 | pass |
|  |  | button-press | 100/100 | 71/73 | 78/100 | pass |
|  |  | button-press-wall | 100/100 | 84/86 | 66/100 | pass |
|  |  | coffee-button | 100/100 | 42/42 | 92/100 | pass |
|  |  | handle-press | 100/100 | 33/33 | 91/100 | pass |
|  |  | handle-press-side | 100/100 | 41/42 | 92/100 | pass |
| linear | **6/6** | drawer-open | 100/100 | 96/96 | 98/100 | pass |
|  |  | drawer-close | 100/100 | 34/35 | 99/100 | pass |
|  |  | window-open | 100/100 | 67/67 | 100/100 | pass |
|  |  | window-close | 100/100 | 65/65 | 77/100 | pass |
|  |  | handle-pull-side | 100/100 | 65/69 | 38/100 | pass |
|  |  | handle-pull | 100/100 | 70/70 | 34/100 | pass |
| rotate | 7/8 | door-open | 100/100 | (all knocked) | 98/100 | pass |
|  |  | door-close | 100/100 | (all knocked) | 97/100 | pass |
|  |  | door-lock | 100/100 | 74/74 | 99/100 | pass |
|  |  | door-unlock | 100/100 | 79/79 | 89/100 | pass |
|  |  | faucet-open | 100/100 | 43/43 | 59/100 | pass |
|  |  | faucet-close | 100/100 | 41/41 | 97/100 | pass |
|  |  | dial-turn | 100/100 | 59/59 | 99/100 | pass |
|  |  | lever-pull | 0/100 | 0/58 | 0/100 | **fail** |
| grasp | 5/8 | pick-place | 100/100 | 46/48 | 75/100 | pass |
|  |  | pick-place-wall | 100/100 | 48/50 | 67/100 | pass |
|  |  | bin-picking | 100/100 | 68/75 (91%) | 51/100 | pass |
|  |  | basketball | 100/100 | 20/23 | 19/100 | **fail** |
|  |  | shelf-place | 100/100 | 41/41 | 61/100 | pass |
|  |  | pick-out-of-hole | 100/100 | 42/48 | 35/100 | **fail** |
|  |  | hand-insert | 100/100 | 42/42 | 94/100 | pass |
|  |  | box-close | 30/100 | (all knocked) | 59/100 | **fail** |
| push | 8/12 | push | 100/100 | 47/49 | 91/100 | pass |
|  |  | push-back | 100/100 | 51/52 | 98/100 | pass |
|  |  | push-wall | 100/100 | 49/50 | 71/100 | pass |
|  |  | soccer | 50/100 | 18/39 | 24/100 | **fail** |
|  |  | sweep | 100/100 | 15/15 | 86/100 | pass |
|  |  | sweep-into | 100/100 | 38/38 | 96/100 | pass |
|  |  | plate-slide | 100/100 | 21/21 | 53/100 | pass |
|  |  | plate-slide-back | 100/100 | 24/30 | 91/100 | **fail** |
|  |  | plate-slide-side | 100/100 | 15/15 | 83/100 | pass |
|  |  | plate-slide-back-side | 100/100 | 40/46 | 92/100 | **fail** |
|  |  | coffee-push | 100/100 | 19/19 | 91/100 | pass |
|  |  | coffee-pull | 100/100 | 22/35 | 71/100 | **fail** |
| insert | 4/5 | peg-insert-side | 100/100 | 29/29 | 85/100 | pass |
|  |  | peg-unplug-side | 100/100 | 41/43 | 91/100 | pass |
|  |  | assembly | 100/100 | 22/24 (92%) | 83/100 | pass |
|  |  | disassemble | 99/100 | 41/43 | 91/100 | pass |
|  |  | hammer | 44/100 | 11/19 | 72/100 | **fail** |
| tool | 1/2 | stick-push | 100/100 | (all knocked) | 91/100 | pass |
|  |  | stick-pull | 0/100 | 0/4 | 0/100 | **fail** |

Why the 13 still fail (diagnosed): hidden object state the program cannot see - assembly (wrench turned in the grip), pick-out-of-hole (peg tipped over), hammer, box-close (lid orientation), stick-pull (only the stick's centre is observed); contact physics - soccer (pushes deflect the ball ~30 deg, then it rolls), handle-pull-side (the hand slides along the handle on the lift), lever-pull (spring-loaded); after a disturbance only - bin-picking (block against the bin wall, an open finger lands on the wall), plate-slide-back / -back-side (plate pushed deep under the cabinet), coffee-pull (mug against the machine), basketball (ball out of reach or under the hoop).

| Task | Feedback program | Status |
|---|---|---|
| hand-insert | `feedback_hand_insert_v4.py` (learned, strict levels) | **Rerunning** all three levels × both models (v3 results below are superseded for level comparisons) |
| assembly | `feedback_assembly_v2.py` (learned, strict levels) | **Rerunning** all three levels × both models (v1 leaked the placement coordinates at every level) |
| all 50 Meta-World tasks | `feedback_mw.py` (one program, one plan per family; learned per task) | **Representatives built** (12-06). LLM grid on the representatives only: reach done (Gemini), drawer-open, button-press-topdown, stick-push, door-open, push queued (push after its strength play, 12-06). Other 42 tasks not built yet |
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
| hand-insert / qwen2.5:7b | 23/30 | **30/30** (6.5 steps) | **11/30** (10.8 steps) | **6/30** (8.5 steps) |
| assembly / Gemini | 3/30 | **30/30** (6.4 steps) | **30/30** (6.6 steps) | **4/30** |
| assembly / qwen2.5:7b | 6/30 | **30/30** (6.5 steps) | **22/30** (7.0 steps) | **0/30** |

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
| Gemini | **17/30** (7.7 steps) | **30/30** (3.9 steps) | **29/30** (4.3 steps) | **30/30** (4.7 steps) |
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
- **DONE 2026-12-22 19:44 (Gemini round 2): Gemini has run all 40 gate-passing tasks** (user, 2026-12-13: all 40 passing tasks; 2026-12-18: not the gate-failing ones), same grid and program (hash 8cbb266cc9c0) as round 1, seeds 101-130, `llm_queue.sh gemini`. The 10 tasks that fail the gate (basketball, box-close, coffee-pull, hammer, lever-pull, pick-out-of-hole, plate-slide-back, plate-slide-back-side, soccer, stick-pull) were not run. Local models (Qwen3.5-9B, Gemma-4-E4B) ran 13 tasks (the 8 of round 1 plus pick-place, bin-picking, button-press-wall, faucet-open, dial-turn). Final audit: 264 folders, all with 30 episodes; 7,920 episodes, 0 with an empty reply. Totals (successes / episodes; original, action, direction, facts): Gemini 40 tasks 887, 1182, 1171, 929 of 1200; Qwen 13 tasks 247, 386, 138, 91 of 390; Gemma 13 tasks 248, 362, 89, 87 of 390.

  Round-2 results (Gemini, successes of 30, mean steps of successes):

  | Task | original | action | direction | facts |
  |---|---|---|---|---|
  | reach-wall | 29/30 (5.7) | 30/30 (2.9) | 30/30 (3.3) | 30/30 (4.4) |
  | button-press | 30/30 (3.4) | 30/30 (6.3) | 29/30 (5.3) | 30/30 (3.1) |
  | drawer-close | 29/30 (5.2) | 30/30 (4.5) | 30/30 (7.0) | 30/30 (1.9) |
  | door-close | 27/30 (7.7) | 30/30 (4.4) | 30/30 (4.9) | 24/30 (3.4) |
  | pick-place | 24/30 (8.9) | 30/30 (4.5) | 30/30 (4.7) | 30/30 (4.7) |
  | push-back | 10/30 (16.8) | 30/30 (5.8) | 30/30 (5.8) | 30/30 (5.4) |
  | peg-insert-side | 12/30 (17.6) | 30/30 (6.3) | 28/30 (6.2) | 16/30 (7.3) |
  | button-press-topdown-wall | 13/30 (5.8) | 30/30 (8.2) | 30/30 (5.5) | 27/30 (4.0) |
  | window-open | 30/30 (7.2) | 30/30 (7.2) | 30/30 (6.2) | 30/30 (4.8) |
  | door-lock | 25/30 (14.5) | 30/30 (3.6) | 30/30 (5.1) | 26/30 (9.7) |
  | shelf-place | 21/30 (12.0) | 30/30 (7.2) | 28/30 (6.8) | 28/30 (5.9) |
  | push-wall | 12/30 (7.1) | 30/30 (6.6) | 30/30 (6.4) | 24/30 (8.0) |
  | bin-picking | 23/30 (13.0) | 28/30 (11.1) | 24/30 (9.4) | 21/30 (8.6) |
  | sweep | 28/30 (9.2) | 30/30 (5.8) | 30/30 (5.8) | 30/30 (6.1) |
  | sweep-into | 24/30 (4.7) | 30/30 (4.8) | 30/30 (4.7) | 30/30 (4.4) |
  | plate-slide | 30/30 (7.1) [29 valid; 1 redo] | 24/30 (8.7) | 23/30 (7.9) | 18/30 (3.9) |
  | plate-slide-side | 30/30 (7.4) | 30/30 (5.1) | 30/30 (4.0) | 29/30 (4.0) |
  | coffee-push | 28/30 (7.3) | 30/30 (7.0) | 30/30 (5.8) | 16/30 (6.2) |
  | button-press-wall | 21/30 (13.3) | 28/30 (8.6) | 30/30 (3.3) | 21/30 (6.1) |
  | faucet-open | 30/30 (5.7) | 30/30 (7.2) | 30/30 (7.7) | 24/30 (4.4) |
  | dial-turn | 30/30 (5.7) | 30/30 (7.3) | 30/30 (10.1) | 20/30 (13.8) |
  | coffee-button | 30/30 (2.0) | 30/30 (3.5) | 30/30 (2.5) | 30/30 (2.0) |
  | handle-press | 19/30 (6.3) | 28/30 (2.9) | 28/30 (3.2) | 15/30 (7.4) |
  | handle-press-side | 17/30 (2.0) | 29/30 (3.7) | 30/30 (3.2) | 4/30 (13.0) |
  | window-close | 30/30 (4.9) | 29/30 (9.9) | 30/30 (6.2) | 30/30 (3.5) |
  | handle-pull | 18/30 (7.9) | 30/30 (6.4) | 28/30 (7.1) | 0/30 |
  | handle-pull-side | 1/30 (17.0) | 30/30 (5.9) | 30/30 (6.9) | 4/30 (17.8) |
  | faucet-close | 30/30 (6.8) | 30/30 (5.1) | 30/30 (5.3) | 28/30 (4.1) |
  | peg-unplug-side | 10/30 (9.3) | 27/30 (4.7) | 27/30 (4.6) | 20/30 (4.9) |
  | door-unlock | 30/30 (4.0) | 30/30 (6.9) | 29/30 (7.7) | 25/30 (3.2) |
  | disassemble | 3/30 (13.3) | 30/30 (5.1) | 30/30 (5.0) | 30/30 (5.0) |
  | pick-place-wall | 26/30 (9.3) | 30/30 (6.0) | 30/30 (6.2) | 29/30 (6.5) |

- **DONE 2026-12-14 20:33 (Gemini done 2026-12-11; qwen2.5 stopped 2026-12-10 by the user and its round-1 folders deleted; qwen3.5:9b and gemma4:e4b (Ollama, thinking off) ran from 2026-12-10 16:43, alternating task by task, the same 8 tasks, folder suffixes `qwen3.5-9b` / `gemma4-e4b`) - LLM round 1 on the generic program (`feedback_mw.py`, version label `mw`, e.g. `runs_push_mw_facts_qwen2.5-7b` (user: mw1-mw5 were built very differently and
  covered few tasks); if a task's feedback text changes later (`check_frozen`), its old folders are renamed before
  rerunning, so runs never mix versions), seeds 101-130.** One task per family, only tasks that
  pass the gate on seeds 1-100 AND 101-130 (user, 2026-12-10): reach, hand-insert (grasp), assembly (insert), push,
  button-press-topdown, drawer-open, door-open, stick-push. hand-insert and assembly replace pick-place and
  peg-insert-side (user): they also have the task-specific programs' runs (v1-v5, seeds 1-30) to compare with. Full grid (`original`, `action`, `direction`, `facts`) on
  gemini-3.5-flash-lite and qwen2.5-7b. Estimate from past runs: ~2,000-2,400 requests per task, ~18,000 in all = ~6
  days of Gemini at 6 keys x 500 per day, one condition at a time; qwen ~6 s per step, ~32 h in all, in parallel.
  Snapshots saved for all 8 (`check_frozen.py --save`, unchanged from git). Queue: `./llm_queue.sh <gemini|qwen> <tasks>`
  (per task action, direction, facts, original into `runs_<task>_mw_<mode>_<model>`; summary in `logs/`).
  Results so far (successes / 30, mean steps of the successes in brackets):

  | Task | Model | original | action | direction | facts |
  |---|---|---|---|---|---|
  | reach | Gemini | 30/30 (3.1) | 30/30 (2.2) | 30/30 (2.3) | 30/30 (2.2) |
  | reach | Qwen3.5-9B | 30/30 (3.8) | 30/30 (2.7) | 28/30 (2.7) | 24/30 (3.2) |
  | reach | Gemma-4-E4B | 30/30 (3.1) | 30/30 (2.4) | 21/30 (2.5) | 30/30 (3.9) |
  | hand-insert | Gemini | 12/30 (23.6) | 30/30 (6.0) | 30/30 (6.0) | 30/30 (6.3) |
  | hand-insert | Qwen3.5-9B | 27/30 (8.9) | 30/30 (6.8) | 11/30 (9.0) | 4/30 (9.8) |
  | hand-insert | Gemma-4-E4B | 18/30 (8.4) | 30/30 (7.7) | 14/30 (14.9) | 14/30 (9.8) |
  | assembly | Gemini | 2/30 (20.0) | 30/30 (7.0) | 30/30 (7.0) | 25/30 (8.8) |
  | assembly | Qwen3.5-9B | 0/30 | 30/30 (7.0) | 11/30 (8.4) | 0/30 |
  | assembly | Gemma-4-E4B | 0/30 | 30/30 (9.7) | 1/30 (12.0) | 0/30 |
  | push | Gemini | 27/30 (4.5) | 30/30 (4.9) | 30/30 (4.9) | 30/30 (5.1) |
  | push | Qwen3.5-9B | 1/30 (10.0) | 27/30 (6.5) | 10/30 (6.4) | 18/30 (4.1) |
  | push | Gemma-4-E4B | 26/30 (7.2) | 25/30 (9.3) | 20/30 (8.8) | 16/30 (10.8) |
  | button-press-topdown | Gemini | 26/30 (5.2) | 29/30 (5.8) | 30/30 (5.0) | 23/30 (3.5) |
  | button-press-topdown | Qwen3.5-9B | 30/30 (5.4) | 30/30 (9.9) | 11/30 (8.6) | 0/30 |
  | button-press-topdown | Gemma-4-E4B | 27/30 (6.7) | 29/30 (10.0) | 4/30 (6.8) | 0/30 |
  | drawer-open | Gemini | 28/30 (10.5) | 30/30 (10.3) | 27/30 (12.0) | 3/30 (20.3) |
  | drawer-open | Qwen3.5-9B | 22/30 (13.2) | 30/30 (12.3) | 10/30 (13.3) | 0/30 |
  | drawer-open | Gemma-4-E4B | 25/30 (13.1) | 28/30 (12.2) | 2/30 (28.5) | 0/30 |
  | door-open | Gemini | 19/30 (11.6) | 30/30 (7.0) | 30/30 (6.7) | 15/30 (13.9) |
  | door-open | Qwen3.5-9B | 0/30 | 30/30 (14.8) | 7/30 (14.6) | 2/30 (18.0) |
  | door-open | Gemma-4-E4B | 0/30 | 16/30 (6.5) | 0/30 | 0/30 |
  | stick-push | Gemini | 23/30 (10.0) | 30/30 (7.5) | 30/30 (6.4) | 24/30 (8.8) |
  | stick-push | Qwen3.5-9B | 23/30 (11.7) | 30/30 (8.8) | 12/30 (14.1) | 0/30 |
  | stick-push | Gemma-4-E4B | 17/30 (12.1) | 30/30 (13.0) | 0/30 | 0/30 |
  | pick-place (added 12-16) | Qwen3.5-9B | 7/30 (6.4) | 30/30 (4.5) | 14/30 (5.9) | 2/30 (5.0) |
  | pick-place (added 12-16) | Gemma-4-E4B | 15/30 (5.7) | 29/30 (6.5) | 17/30 (8.5) | 13/30 (14.3) |
  | bin-picking (added 12-18) | Qwen3.5-9B | 24/30 (10.1) | 29/30 (10.8) | 0/30 | 0/30 |
  | bin-picking (added 12-18) | Gemma-4-E4B | 13/30 (17.5) | 29/30 (11.7) | 0/30 | 0/30 |
  | button-press-wall (added 12-19) | Qwen3.5-9B | 23/30 (12.2) | 30/30 (9.0) | 0/30 | 17/30 (2.4) |
  | button-press-wall (added 12-19) | Gemma-4-E4B | 17/30 (17.6) | 30/30 (9.4) | 0/30 | 3/30 (6.0) |
  | faucet-open (added 12-20) | Qwen3.5-9B | 30/30 (10.3) | 30/30 (8.0) | 6/30 (7.2) | 11/30 (9.5) |
  | faucet-open (added 12-20) | Gemma-4-E4B | 30/30 (9.6) | 26/30 (11.7) | 0/30 | 7/30 (7.3) |
  | dial-turn (added 12-20) | Qwen3.5-9B | 30/30 (9.5) | 30/30 (7.0) | 18/30 (8.7) | 13/30 (7.0) |
  | dial-turn (added 12-20) | Gemma-4-E4B | 30/30 (5.4) | 30/30 (11.0) | 10/30 (18.0) | 4/30 (8.0) |

  (qwen reach 28/26/23/23 of 30 for original/action/direction/facts and hand-insert action 30/30, direction 7/30
  were run, then deleted by the user on 2026-12-10.)
  Gemini hand-insert `original` 12/30 (seeds 1-30 earlier: 18/30): in 18 failures the puck mostly never
  leaves the table; in ~10 the hand pushes it toward the robot (y 0.41-0.52, 0.3-0.47 from the goal) with the
  gripper half closed (0.65); the rest get close (0.06-0.17) but run out of 30 steps. All 3 program levels 30/30.
  Gemini assembly `facts` 25/30, 5 failures at 30 steps: 3 never finish the grasp (102 hovers 0.04-0.05 to the side,
  lowering and lifting; 116 and 127 close the gripper while the hand is still stopped ~0.1 above the wrench and loop
  back to approach), 1 carries the wrench but too late (113), and 1 (126) holds the wrench 0.00 sideways / +0.01 above
  the stated target for the last 10+ steps without success - the facts text says it is not moving closer but the
  stated target itself may be a little off; worth checking in the program.
  Gemini push `original` 27/30: the 3 failures moved the puck only part way (ended 0.11-0.22 from the goal, closest
  0.08-0.11) in 30 steps. Push is easy for Gemini even with the env's feedback.
  Qwen3.5-9B reach: it leaves x at 0.0 in most failures (goal x -0.02 to -0.07) and repeats one position; seed 127
  (direction) stays 0.05 below the stated target (goal_pos z +0.04) for 27 steps, 0.006 from goal_pos itself, no success.
  **Layouts (found 2026-12-10):** each task has only 50 layouts (pool 0, `mw_env.make`); a seed picks one with
  `random.choice`. Seeds 101-130 give 18 distinct layouts (e.g. 107/114/117/125/128 are the same), and 16 of the 18 were
  already in dev seeds 1-100 (which cover 44 of 50): only 4 of 30 episodes are on layouts the bench never saw. So
  'held-out seeds' are not held-out layouts, and 30 episodes are ~18 independent ones. Conditions still share layouts,
  so the comparison between conditions is fair. **Decision (user, 2026-12-10): keep seeds 101-130 - it is the env's
  design (50 layouts per task), not something to work around; mention the overlap in the write-up.**
  Gemini button-press-topdown: almost every failure (facts 8, original 4, action 1) ends the same way: the hand is
  jammed at z 0.246, 0.036 in front of button_pos in y (against the button housing), and Gemini keeps commanding
  the button's x, y with a low z (0.0-0.21), so the hand never gets over the button. The facts text says the hand
  is 0.04 sideways and 0.04 too low for the contact point, but not that it must go up first.
  Gemma-4-E4B reach `direction` 21/30: in all 9 failures it echoes hand_pos as the action (x, y stay at the start
  0.00, 0.60; only z changes) and never applies the 'Next: move the hand by x .., y +0.27' line; ends 0.24-0.32 away.
  The local models run at temperature 0, so seeds on the same layout give identical episodes (103/106/118 here).
  Gemini drawer-open `facts` 3/30: in most failures Gemini sends the hand to +y (into the drawer, e.g. y 0.90) while
  the stated target is drawer start y -0.19 (pull out); the hand is blocked at the handle. **Program text issue to check
  on dev seeds:** when the hand is blocked, the text alternates between stage 1 ('the hand stopped short of your
  target') and stage 2 ('Your target was 0.18 away ... so it is still on its way'), so the facts are contradictory.
  Gemini door-open: in both `original` (10) and `facts` (15) failures the door swings only part way (door x from
  ~0.25 to 0.09-0.19) and stalls: `original` keeps aiming the hand at door_pos itself (it follows the handle
  instead of pushing past it); `facts` loses contact and ends back in stage 1 (13 of 15), re-approaching the handle.
  Qwen3.5-9B hand-insert `direction` 11/30, `facts` 4/30 (but `original` 27/30, far above Gemini's 12/30): most
  failures grasp and start carrying, the puck slips (carried low, z ~0.10), and the episode ends back in stage 1
  (14 of 19 direction, 16 of 26 facts) with Qwen repeating one action (often x = 0.0, the hand away from the puck)
  for 10+ steps (12 of 19, 18 of 26). Gemini quota ran out at 01:56 on 12-11 during stick-push `direction`; the
  queue waits for the ~16:00 reset.
  Gemma-4-E4B hand-insert `direction` / `facts` 14/30 each: 10 of 16 failures in each end back in stage 1 (the puck
  lost), the rest in carry; about half repeat one action for 10+ steps, mostly by echoing hand_pos as the action
  (9 of 16 direction, 6 of 16 facts), as on reach.
  Gemini stick-push: `original` 3 of 5 failures drag the stick away from the box (to x ~ -0.26), 2 push the box
  to x 0.40 but 0.02-0.03 off in y; `facts` all 5 end in stage 1 with the stick dropped (2 after moving the box
  close). **Gemini done on all 8 tasks (2026-12-11 17:38).** Program levels vs `original` (sum over 8 tasks, of 240):
  original 170, action 238, direction 237, facts 180.
  Qwen3.5-9B assembly: `original` never lifts the wrench (30 of 30). `facts` 0/30: 24 of 30 hold the wrench (stage 3)
  but drag it along the table near its start (y ~0.60, z 0.05) instead of carrying it to the stated target point
  (peg_pos x +0.12, peg_pos y ~0.82), repeating one action for 10+ steps in 27 of 30. `direction` 11/30: failures
  split between grasp (9) and carry (9).
  Gemma-4-E4B assembly: `original` never lifts the wrench (30 of 30). `direction` / `facts`: most failures hold
  the wrench (stage 3: 23 of 29, 20 of 30) and then echo hand_pos as the action for 10+ steps (22 of 29, 30 of 30),
  so the wrench never moves toward the peg.
  Push, local models: Qwen3.5 `original` 1/30 moves the puck in all 29 failures but not to the goal (median 0.28
  away); Gemma `original` 26/30 is its best push condition. `action` failures (Qwen 3, Gemma 5) knock the puck far off
  (median 0.67 from the goal). `direction` / `facts` failures mostly never move the puck and repeat one action,
  usually echoing hand_pos (Qwen 13 of 20 / 9 of 12, Gemma 7 of 10 / 11 of 14).
  Qwen3.5 button-press-topdown: all `direction` (19) and `facts` (30) failures stay in stage 1 (never over the
  button): Qwen sends the button's x, y with z below the button (e.g. 0.20 vs button 0.31), so the hand is blocked
  by the housing ~0.14 in front of it, and repeats that action 10+ steps (14 of 19, 28 of 30).
  Gemma button-press-topdown fails the same way: one action repeated 10+ steps in all 30 `facts` and 21 of 26
  `direction` failures.
  Qwen3.5 drawer-open: one action repeated 10+ steps in all 8 `original`, 11 of 20 `direction` and 29 of 30 `facts`
  failures. `facts` is also Gemini's weakest drawer-open condition (3/30).
  Gemma drawer-open: one action repeated 10+ steps in 24 of 28 `direction` and 26 of 30 `facts` failures.
  Qwen3.5 door-open: one action repeated 10+ steps in all 30 `original`, 14 of 23 `direction` and 27 of 28 `facts`
  failures.
  Gemma door-open: one action repeated 10+ steps in all 30 `original`, 13 of 14 `action`, 24 of 30 `direction`
  and 29 of 30 `facts` failures; its first `action` result below 25/30.
- Possible later: reorganise the scripts into `agents/ feedback/ learning/ eval/ scratch/` (proposed; not done).

---

### Meta-World representatives (one per family, `feedback_mw.py`, version `mw1`)
Program check without an LLM: follows its own suggested action, tuning seeds 31–100 (no noise / noise 0.02 on the hand target).
Level check (`check_levels.py`, seeds 31–50): no coordinates or commands in facts/direction, exact nesting: no problems on all 8.

| Family | Task | Check, no noise | Check, noise 0.02 | Gemini original / action / direction / facts | qwen |
|---|---|---|---|---|---|
| reach | reach | 70/70 (2.4 steps) | 70/70 | 30/30 (3.0) / 30/30 (2.3) / 30/30 (2.3) / 30/30 (2.4) (mw2 = mw3 text) | original 25/30; mw2 queued |
| grasp | pick-place | 70/70 (4.5) | 55/70 | grid via pick-place v1 (above) | via v1 |
| push | push | 59–69/70 (14–16) | 25–33/70 | paused; mw4 next | queued (mw4) |
| press | button-press-topdown | 70/70 (11.3) | 67/70 | paused; mw4 next (2 mw2 facts runs kept as record) | queued (mw4) |
| linear | drawer-open | 70/70 (11.0) | 64/70 | original 28/30; mw2: action 30/30, direction 30/30, facts **0/30**; mw4 pilot next (lanes paused) | queued (mw4) |
| rotate | door-open | 70/70 (13.7) | 33–39/70 | paused; mw4 next | queued (mw4) |
| insert | peg-insert-side | 66/70 (4.7) | 51/70 | grid via assembly v2 (above) | via v2 |
| tool | stick-push | 70/70 (8.0) | 61/70 | paused; mw4 next | queued (mw4) |

### Reliability gate before any LLM run (`bench_programs.py`, no LLM, seeds 1–100; 31–100 before 2026-12-08 night)
Rule (user, 12-07): no LLM experiments until the program solves every task it covers reliably: a failure means its
picture of the mechanics is wrong. Modes: **clean** (follow the program) gate ≥ 69/70; **perturbed** (4 random
moves near the object, random gripper, then the program) gate ≥ 90% (95% until 2026-12-09) of episodes where the object was not knocked
> 0.05 away (knocked ones reported apart); **noise** (0.02 per axis, 10% gripper flips) reported, not gated.
Decision (user, 12-07): stop fixing the task-specific programs; move hand-insert (grasp family) and assembly
(insert family) onto the generic `feedback_mw.py` with knowledge learned by `mw_build.sh`; pick-place already is.
The v-series programs and their runs stay as a record.

Latest full run (12-08, `mw_results/bench_all_1208.txt`; fixed layouts, all on the generic `feedback_mw.py`; 10 tuned
+ 8 held-out tasks; every knowledge file re-made by the current `analyze_mw.py`). **15 of 18 pass.**

| Task | Family (plan used) | Held out | Clean | Perturbed (not knocked) | Noise | Gate |
|---|---|---|---|---|---|---|
| reach | reach | | 70 | 49/49 | 70 | pass |
| reach-wall | reach | yes | 70 | 40/40 | 70 | pass (learned wall, routed over it) |
| pick-place | grasp | | 70 | 30/30 | 50 | pass |
| hand-insert | grasp | | 70 | 27/28 | 67 | pass |
| basketball | grasp | yes | 70 | **15/17** | 21 | fail (perturbed 88%; seeds 54, 63) |
| peg-insert-side | insert | | 70 | 21/21 | 60 | pass |
| assembly | insert | | 70 | **13/14** | 56 | fail (seed 54: recovery runs out of steps) |
| disassemble | insert | yes | 69 | 26/27 | 63 | pass |
| push | push (learned: hold) | | 70 | 29/30 | 60 | pass |
| push-back | push (learned: hold) | yes | 70 | 36/37 | 69 | pass |
| button-press-topdown | press | | 70 | 54/54 | 67 | pass |
| button-press | press | yes | 70 | 64/64 | 53 | pass |
| drawer-open | linear | | 70 | 67/67 | 68 | pass |
| drawer-close | linear | yes | 70 | 39/39 | 70 | pass |
| door-open | rotate | | 70 | (always moved) | 68 | pass |
| door-close | rotate | yes | 70 | (always moved) | 69 | pass |
| stick-push | tool | | 70 | (always moved) | 64 | pass |
| stick-pull | tool | yes | **0** | 0 | 0 | fail: tool pose learned from probes does not reproduce (the stick's end must hook the handle; only the stick's centre is observed) |

New tasks, batch 1 (12-08: press, linear, insert). **First try** = built by `mw_build.sh` and benched with the program
unchanged (`mw_results/bench_firsttry_batch1.txt`); **now** = after the fixes in the change log (`mw_results/bench_all_1208b.txt`).

| Task | Family | First try (clean / perturbed / noise) | Now | Gate now | Fix (kind) |
|---|---|---|---|---|---|
| button-press-topdown-wall | press | 70 / 54/54 / 65 pass | 70 / 54/54 / 65 | pass | - |
| button-press-wall | press | 64 / 65/65 / 43 | 70 / 65/65 / 53 | pass | strength after a failed short press (plan rule) |
| coffee-button | press | 0 / 56/70 / 40 | 70 / 68/70 / 64 | pass | same |
| handle-press | press | 70 / 20/22 / 65 | 70 / 20/22 / 65 | **fail** | - (perturbed handle overshoots; no coast learned for it) |
| handle-press-side | press | 70 / 30/35 / 66 | 70 / 29/35 / 65 | **fail** | - (same) |
| window-open | linear | 70 / 52/52 / 70 pass | 70 / 52/52 / 70 | pass | - |
| window-close | linear | no strength (error) | 70 / 49/49 / 59 | pass | build order: strength probes ran before the pose was learned (build bug) |
| handle-pull | linear | built 2026-12-09 | 100/100 | pass | was excluded for a Meta-World expert bug; patched in `mw_env.py` 2026-12-09 |
| handle-pull-side | linear | 0 / 2/46 / 0 | same | **fail** | open: same mechanic |
| peg-unplug-side | insert | 70 / 28/29 / 64 pass | 70 / 28/29 / 64 | pass | - |

First try 3/10 pass; now 6/9 (handle-pull excluded). **Study now 49 tasks: 27 built, 22 pass, 22 not built yet.**

`check_consistency.py --mw_all`: all 27 tasks with a usable model consistent (handle-pull skipped: no contact pose). `check_frozen.py` baselines saved for 17 tasks (12-08).

Peg-insert-side seeds 55, 89, 91 'failing in a full run but succeeding alone' was NOT state carry-over: llfbench builds
`metaworld.MT1(env)` with no seed, so each `gym.make` draws a new pool of 50 layouts from numpy's global random state
and `reset(seed)` only picks one of them. The same seed was a different layout in every process (replays ran other
layouts), and the LLM conditions of a task did not see the same layouts for the same seeds. Fixed 12-07 with
`mw_env.py` (layout pool 0 for bench / checks / eval / LLM runs; play uses its own pool = its seed_start). The table
above was measured before the fix; rerun pending. Noise is low for push (36) and door-open (29): the push height window
is ~5 mm (hand 0.060–0.065 above the puck moved it 98% of the time, 0.070–0.075 above it 33%), so 0.02 noise
per axis often sends the hand over the puck; this is precision, not mechanics (not gated).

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
Seeds (from 2026-12-08): LLM evaluation uses seeds above 100 (101–999); the earlier grids used 1–30. Seeds 1–100 are for program development (bench gate 31–100, traces, `check_frozen`). Play collection uses seeds 1000 and up.

---

## 3. Scripts

### Running the LLM
| File | What it does |
|---|---|
| `agent_meta.py` | The first basic runner: Gemini plays Meta-World with the env's own feedback. Read-only reference. |
| `llm_queue.sh` | Runs the condition grid (action, direction, facts with `feedback_mw.py`; original) for given tasks on seeds 101-130, one condition at a time; Gemini key rotation from `GEMINI_KEYS`; resumable. |
| `optimize_meta.py` | **Main runner.** An LLM plays Meta-World tasks. `--backend gemini` (default; Google API, needs `GEMINI_API_KEY`) or `--backend ollama --model <tag>` (local open models via the Ollama server; `--num_ctx`, default 16384, and `--think on/off`). Options: `--feedback_program` (replaces the env's feedback), `--fb_level facts/direction/action`, `--instruction env/program`. Writes `runs_root/<env>/run_XX/` (`steps.jsonl`, frames, `meta.json` with backend, model, quantisation and digest, `summary.json`) plus `aggregate.json`. Skips finished seeds when re-run. Stops cleanly when the daily Gemini quota runs out. Saves a copy of the program and knowledge file each run used. |
| `agent_alf.py` | Early experiment: an agent loop on LLF-Bench ALFWorld. Not part of the Meta-World work. |

### Feedback programs
All share one API: `make_spec`, `parse_state`, `infer_stage`, `Record`, `make_feedback`, `make_instruction`, `supports`.

| File | What it is |
|---|---|
| `feedback_hand_insert_v4.py` | **Current hand-insert program.** v3 with strict levels (see section 1): same plan and learned values, only the feedback text changed. |
| `mw_tasks.py` | Task knowledge for all 50 Meta-World tasks: what each observation key means, the family, the task in words (from its name). The only hand-written prior of the generic pipeline. Families: reach, grasp, push, press, linear, rotate, insert, tool. |
| `mw_play.py` | Generic play collector (any task): exploration per family (random macros / pokes / tool use; grasp / insert aim at the goal key or a random offset from it) or `--program` guided rounds; `--near_success` aims near where the object was at past successes; `--probe strength` (push family) measures push strength: hand at the learned contact pose ± a random offset, a random push of 0–0.15 past the contact point for 1–4 steps, then lift / hold / back off and watch. Writes `play_mw/<env>/`. Play seeds ≥ 1000 (strength probes 6000–6399). |
| `analyze_mw.py` | Generic analyzer → `knowledge_mw/<env>.json`. Reads all play of the task (`play_mw/<env>/` and, where it exists, `play_data/<env>/`). Robot facts; the table height away from the target (and a lower floor at the target if play shows one, e.g. a hole); the target (from goal keys, or located from `info['obj_to_target']` distances or success states; per axis an anchor + learned offset); success radius; contact model (best cell, then the best 5 mm sub-bin by push efficiency with no cliff next to it); contact tolerance and strength; grasp model (from `analyze_assembly.py`); for grasp / insert: rim (`place.xy_tol`), release heights (`place.release`), approach direction (`place.approach`). |
| `feedback_assembly_v3.py` | Assembly program v3: same plan and values as v2; step lines say where the placement point is relative to `peg_pos`; the instruction states the hold rate by carry height (96% at z ≥ 0.16 vs 79% below), the wrench held at 69% of successes, and the table line in the shared wording. 70/70 (6.7 steps). |
| `feedback_hand_insert_v5.py` | Hand-insert program v5: v4 + the two facts every grasp program states by the shared rules (hold rate by carry height: 82% at hand z ≥ 0.11 vs 61% below; puck held at 37% of successes). Plan unchanged (70/70, 5.5 steps). |
| `check_consistency.py` | Checks that every program states the same kinds of facts by the same rules (templates, R1 table height away from the target, R2 target / placement / contact point named by keys or defined relative to one, R3 gripper readings, R4 hold by carry height, R5 held at success, R6 contact tolerance + strength, R7 rim / release / from-above approach exactly when play showed them). Checks the generic program on the 8 representatives + hand-insert + assembly; `--mw_all` adds every built task. All 10 pass (12-07). |
| `feedback_mw.py` | One feedback program for every Meta-World task; one plan per family (written from a representative task), learned values per task. Same level rule and sentence templates as the task-specific programs. |
| `mw_feedback/` | The code of `feedback_mw.py` since the 2026-12-10 refactor, one module per concern: `knowledge` (knowledge file -> spec), `state` (observation parsing), `target`, `hold` (gripper and hold check), `contact` (push / press / slide / turn), `route` (walls, blocked rises), `plan` (stage + waypoint), `text` (instruction, facts, levels). A module imports only from modules above it. `feedback_mw.py` keeps the docstring and re-exports every name, so callers are unchanged. |
| `mw_check.sh` | Per task: re-analyze existing play, then the checks without an LLM (seeds 31–100, noise 0 and 0.02) and the level check (31–50). Writes `mw_results/<task>_check.txt`. |
| `mw_build.sh` | Per task: explore 400 → (target not learned yet: up to 3 × 400 near-success exploration) → (contact families: 400 contact-pose probes) → (push family, or a contact family still without a strength: 400 strength probes) → analyze → 2 guided rounds of 200 → analyze → check without an LLM on seeds 31–100. Log in `mw_results/<task>.txt`. |
| `bench_programs.py` | **Reliability gate** before any LLM run: every task on the generic program, no LLM, seeds 31–100, modes clean / perturbed / noise (see §1); prints the failing seeds. `--trace <task> <mode> <seeds>` prints one line per step (stage, action, hand, object). |
| `check_levels.py` | Level check for any program (no coordinates or commands below `action`; levels nest exactly), tuning seeds only. |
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
| `check_frozen.py` | Does a change alter the feedback a task's LLM runs got? Replays the program's own actions on seeds 31/47/63/79/95 and records the text at facts / direction / action; `--save <tasks>` snapshots to `mw_results/frozen/`, no flag compares (exit 1 on a change, first diff printed). Run after every change to `feedback_mw.py` / `analyze_mw.py` / knowledge; a CHANGED task's earlier LLM runs no longer describe the program. |
| `mw_env.py` | `make(env_name, layouts=0)`: every script makes Meta-World envs through it so a seed means the same layout in every process (llfbench otherwise draws the task's 50 layouts from numpy's global random state at `gym.make`). Pool 0 for evaluation, bench, checks and LLM runs (`optimize_meta.py`, `agent_meta.py`); `mw_play.py` uses pool = its `--seed_start` (≥ 1000), so play never holds the evaluation layouts. |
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
- **2026-12-10 (later):** **group A (fail only after the random opening moves: coffee-pull, plate-slide-back, -back-side, basketball, pick-out-of-hole).** Traces: in the three contact tasks (all on the learned hold plan) the HAND is trapped - under the cabinet overhang (rise blocked), on the cabinet roof / coffee machine over an object knocked under it - not the object. Kept: (fff) `feedback_mw.last_rise_block` + UNDER_CLEAR 0.06: once the hand was blocked rising, any waypoint that would rise again within 0.06 (x, y) of that place backs out the way it came instead (`rise_blocked` backed out one step, then the plan sent it up into the same overhang every other step). coffee-pull 21 -> 22/35, plate-slide-back-side 38 -> 40/46, plate-slide-back 25 -> 24/30; no task passes. Tried and reverted: hovering just above the blocked height while a grasp shift moves sideways (plate-slide-back 21/30, noise 91 -> 77); falling back from the hold plan to the push plan after 12 approach / grasp steps without a hold (every task worse; plate-slide-back clean 93/100). Start-pose rounds on soccer (seeds 18600-19799): no pose beats the current one (13/18 vs baseline 56% of 234) - not adopted, unchanged. Remaining failures there are geometric traps that differ per seed (mug under the spout, plate deep under the cabinet, ball out of reach, peg tipped). Full bench `mw_results/bench_all_startpose_sticky.txt`: **40/50**, no task changed outside the ones worked on.
- **2026-12-10 (commit):** program work stopped at 40/50; code, `knowledge_mw/` and `mw_results/` committed on `mw-contact-facts`. Not committed (size): `play_mw/` (1.1 GB play data), `runs_*` LLM run logs, `MUJOCO_LOG.TXT`. Next: refactor (must reproduce the bench exactly), then LLM runs on the 40 passing tasks.
- **2026-12-10 (held-out seeds):** program-only bench on evaluation seeds 101-130 (`BENCH_SEEDS=101-130 python bench_programs.py <tasks>`, new option; clean gate scales to 30/30), `mw_results/bench_all_seeds101-130.txt`: **38/50** under the same gate. Clean is unchanged: every task that passed on 1-100 is 30/30 clean. The perturbed gate flips on 1-3 episodes because only 5-25 episodes per task stay undisturbed: newly failing pick-place-wall 8/9, push-wall 8/9, door-unlock 22/25, peg-unplug-side 11/13, disassemble 11/14; newly passing pick-out-of-hole 10/11, plate-slide-back 11/11, -back-side 11/12. Report only: per the user, no task is left out of the LLM runs and nothing is tuned on seeds > 100 (the experiment measures program and agent together). Refactor started: `feedback_mw.py` split into the package `mw_feedback/` (knowledge, state, target, hold, contact, route, plan, text) by moving each definition unchanged; being checked side by side against the old file on all 50 tasks. **Result: identical.** Old and new run side by side on all 50 tasks, seeds 1-20, clean / perturbed / noise: 38,274 steps, stage and text at all three levels the same at every step (the checker was first shown to catch a one-word change). `check_frozen` output is byte-identical between old and new code. Its 10 CHANGED tasks (basketball, button-press-topdown-wall, button-press-wall, drawer-close, handle-press, handle-press-side, handle-pull-side, peg-unplug-side, reach-wall, window-close) predate the refactor: snapshots taken before later fixes, none of these tasks has LLM runs yet; re-save each when its LLM runs start.
- **2026-12-10 (plan):** refactor committed (`cc6d7a1`); step 2 (`analyze_mw.py` split) deferred to the next learner change. Drafted LLM round 1 (seeds 101-130, full grid, both models; revised per user to one passing task per family, 8 tasks: reach, hand-insert, assembly, push, button-press-topdown, drawer-open, door-open, stick-push) in §1 "Running now / next"; awaiting approval.
- **2026-12-10 (cleanup):** deleted the step screenshots (`frames/`, 2.4 GB, images only) of all 35 `runs_*_mw1..mw5_*` folders (older program versions; user). Kept their `steps.jsonl` (prompts and LLM replies), `meta.json` and `summary.json` (146 MB in all).
- **2026-12-10 (naming):** runs of the generic program are labelled `mw` (no number), e.g. `runs_push_mw_facts_qwen2.5-7b` (user).
- **2026-12-10 (push):** pushed to the team repo, branch `waitingweng/initial` (commit `f3e39d1`): every tracked file except `runs_*`, `play_data/`, `CLAUDE.md`, `.gitignore` and `testing.ipynb`, copied into `scripts/learned-feedback/` (the team repo has its own history and layout); that folder's README now describes the generic program. Local remote name: `team`.
- **2026-12-22 (~19:45, runs complete):** final redo pass over the 40 tasks finished at once (nothing left to redo; plate-slide original 30/30). Audit of all 264 run folders: 30 episodes each, 0 empty replies in 7,920 episodes. RUNNING paragraph replaced by DONE with totals. Watcher and scratch keeper stopped.
- **2026-12-22 (pick-place-wall Gemini done, ~19:43; all 40 tasks):** original 26/30, action 30/30, direction 30/30, facts 29/30; no empty replies in 120 episodes. Gemini has now run all 40 gate-passing tasks. `finish40.sh` stopped the launcher before pick-out-of-hole (its just-created folder held no episodes and was moved to `logs/invalid_episodes/`) and started the final redo pass (plate-slide original seed 129).
- **2026-12-22 (disassemble Gemini done, ~18:28):** original 3/30, action 30/30, direction 30/30, facts 30/30; no empty replies in 120 episodes. Gemini 39/40; pick-place-wall last, then the final redo pass.
- **2026-12-22 (door-unlock Gemini done, ~16:30):** original 30/30, action 30/30, direction 29/30, facts 25/30; no empty replies in 120 episodes. Gemini 38/40; disassemble next, then pick-place-wall and the final redo pass.
- **2026-12-22 (peg-unplug-side Gemini done, ~02:20):** original 10/30, action 27/30, direction 27/30, facts 20/30; no empty replies in 120 episodes. facts failures end in stage 1 (6), 2 (1), 3 (3) of 4. Gemini 37/40; door-unlock next.
- **2026-12-21 (faucet-close Gemini done, ~23:34):** original 30/30, action 30/30, direction 30/30, facts 28/30; no empty replies in 120 episodes. Gemini 36/40; peg-unplug-side running.
- **2026-12-21 (handle-pull-side Gemini done, ~22:10):** original 1/30, action 30/30 (5.9), direction 30/30 (6.9), facts 4/30 (17.8); no empty replies in 120 episodes. Gemini 35/40. facts: like handle-pull, Gemini keeps the hand at handle height (z ~0.05) instead of under the handle, so the handle barely rises (0.03 -> 0.06); 16 of 26 failures end in stage 1, 10 in stage 2. The Mac slept with the lid closed 12-21 00:28-21:31, so a whole quota day was lost; Gemini now expected to finish ~Dec 23.
- **2026-12-20 (handle-pull Gemini done, ~18:45):** original 18/30 , action 30/30 , direction 28/30 , facts 0/30 ; no empty replies. Gemini 34/40. facts 0/30 (28 end in stage 1): the contact point is stated as offsets from handle_pos (0.05 on its +y side, 0.02 below it, to lift the handle from under it), but Gemini aims at handle_pos itself, comes down on top and pushes the handle down (z 0.06 -> 0.02) instead of up; it repeats this up-down loop. A facts-level weakness (the stated offsets are right; direction/action give the move), not a bug. Next: handle-pull-side.
- **2026-12-20 (9-task table complete, ~11:50):** Gemma dial-turn original 30/30, action 30/30, direction 10/30, facts 4/30. The user's 9 tasks (reach, button-press-wall, bin-picking, pick-place, assembly, push, hand-insert, faucet-open, dial-turn) now have the full grid on all three models; 0 empty-reply episodes among the 3,240. Totals of 270 (original / action / direction / facts): Gemini 199 / 266 / 264 / 231; Qwen3.5-9B 172 / 266 / 98 / 89; Gemma-4-E4B 179 / 259 / 83 / 87. Local models now idle.
- **2026-12-20 (dial-turn Qwen3.5 done, ~09:15):** original 30/30 , action 30/30 , direction 18/30 , facts 13/30 . Next: Gemma dial-turn (last run of the 9-task table).
- **2026-12-20 (faucet-open Gemma-4 done, ~05:20):** original 30/30 , action 26/30 , direction 0/30 , facts 7/30 . Next: Qwen dial-turn (last task of the 9-task table).
- **2026-12-20 (~02:10, runner fix):** the night cleanup of the temp scratch folder deleted `usable_keys.py`, so at 00:32 the Gemini launcher saw no usable key and paused (keys were at the daily limit anyway; no episodes lost). Restored it (now never probes any key: it returns the 7 known working keys), keep durable copies of the runner scripts in `logs/runner/` (gitignored), and `keep_scratch.sh` puts back any missing file every 10 min. Gemini 33/40, on handle-pull.
- **2026-12-20 (faucet-open Qwen3.5 done, ~02:00):** original 30/30 , action 30/30 , direction 6/30 , facts 11/30 . Next: Gemma faucet-open.
- **2026-12-19 (window-close Gemini done, ~20:50):** original 30/30 , action 29/30 , direction 30/30 , facts 30/30 ; no empty replies. Gemini 33/40. Next: handle-pull.
- **2026-12-19 (button-press-wall Gemma-4 done, ~20:45):** original 17/30 , action 30/30 , direction 0/30 , facts 3/30 . Next: Qwen faucet-open.
- **2026-12-19 (handle-press-side Gemini done, ~19:50):** original 17/30 , action 29/30 , direction 30/30 , facts 4/30 ; no empty replies. Gemini 32/40. facts 4/30: 25 of 26 failures end in stage 1. Gemini presses handle_pos past the target point (to z~0.00, target = start z -0.10 ~0.07); the program then goes back to stage 1 with a contact point 0.04 below handle_pos, under the table (note 'The table stops the hand' 78 times), which facts never resolves. To fix after the runs (no program change mid-run). Next: window-close.
- **2026-12-19 (handle-press Gemini done, ~17:55):** original 19/30 , action 28/30 , direction 28/30 , facts 15/30 ; no empty replies. Gemini 31/40. Next: handle-press-side.
- **2026-12-19 (button-press-wall Qwen3.5 done, ~16:45):** original 23/30 , action 30/30 , direction 0/30 , facts 17/30 . Next: Gemma button-press-wall.
- **2026-12-19 (push):** pushed to the team repo, branch `waitingweng/initial` (commit `455562b`, signed, fast-forward from `f3e39d1`): same rule as 12-10 (tracked files except `runs_*`, `play_data/`, `CLAUDE.md`, `.gitignore`, `testing.ipynb`, copied into `scripts/learned-feedback/`): this file's results tables, `llm_queue.sh`, the `optimize_meta.py` runner fixes, 19 new and 10 updated frozen snapshots; README gained the grid-runner command.
- **2026-12-19 (commit):** committed the finished run folders since `557b7e3` (Gemini round 2 tasks through coffee-button, the redone invalid episodes, local pick-place and bin-picking), the runner fixes in `optimize_meta.py` (401/403 key drop, 503 and network retries, empty-reply retry) and three frozen snapshots. Left out: the folders still being written (Gemini handle-press, Qwen button-press-wall) and three iCloud conflict copies (`frames 2`).
- **2026-12-18 (~23:50, only the 40):** per the user, Gemini runs only the 40 gate-passing tasks; pick-out-of-hole, plate-slide-back and plate-slide-back-side are dropped from the plan (not run). A watcher (finish40.sh) stops the launcher once pick-place-wall is complete, then runs the final redo pass (plate-slide original seed 129, set aside after a timeout) over the 40 tasks. Gemini: 30/40 done; left handle-press (running), handle-press-side, window-close, handle-pull, handle-pull-side, faucet-close, peg-unplug-side, door-unlock, disassemble, pick-place-wall; about 2-3 days of quota (finish ~Dec 21).
- **2026-12-18 (bin-picking Gemma-4 done, ~22:35):** original 13/30, action 29/30, direction 0/30, facts 0/30 (direction: 21/30 episodes repeat one action 10+ times; facts: no such loops). Next: Qwen button-press-wall.
- **2026-12-18 (coffee-button Gemini done, ~21:20):** 30/30 in every condition (2-3.5 steps); no empty replies. Next: handle-press.
- **2026-12-18 (dial-turn Gemini done, ~20:50):** original 30/30, action 30/30, direction 30/30, facts 20/30; no empty replies. Gemini's part of the 9-task table is complete; it goes on with coffee-button and the other round-2 tasks.
- **2026-12-18 (bin-picking Qwen3.5 done, ~19:15):** original 24/30 , action 29/30 , direction 0/30 , facts 0/30 . Qwen repeats one action until the 30-step limit in direction and facts. Next: Gemma bin-picking.
- **2026-12-18 (faucet-open Gemini done, ~19:00):** original 30/30, action 30/30, direction 30/30, facts 24/30; no empty replies. Next: dial-turn.
- **2026-12-18 (button-press-wall Gemini done, ~17:45):** original 21/30, action 28/30, direction 30/30, facts 21/30; no empty replies. Overnight the Mac slept from 01:22 (lid closed; caffeinate cannot stop clamshell sleep) and the Gemini keys hit the daily limit at 22:19, so little ran until ~17:00. Next: faucet-open. Watcher and table scripts recreated (they had gone missing from the scratch folder).
- **2026-12-17 (coffee-push Gemini done, ~21:15):** original 28/30, action 30/30, direction 30/30, facts 16/30; no empty replies. Gemini launcher restarted (gemini_launcher2.sh) with button-press-wall first.
- **2026-12-17 (~21:00, 9-task comparison table first):** per the user, finish the 3-model table for reach, button-press-wall, bin-picking, pick-place, assembly, push, hand-insert, faucet-open, dial-turn (box-close left out: it failed the gate). Gemini: after coffee-push the launcher restarts with button-press-wall, faucet-open, dial-turn first, then the other 14 remaining tasks. Qwen3.5-9B and Gemma-4-E4B (thinking off): bin-picking, button-press-wall, faucet-open, dial-turn, one task at a time (Qwen then Gemma). Local runs do not use Gemini keys.
- **2026-12-17 (plate-slide-side Gemini done, ~19:30):** original 30/30, action 30/30, direction 30/30, facts 29/30; no empty replies. Next: coffee-push.
- **2026-12-17 (plate-slide Gemini done, ~18:40):** original 30/30, action 24/30, direction 23/30, facts 18/30: the first task where the program's feedback is worse than none. In failed `action` episodes Gemini follows the suggestions while pushing, but when the plate stops short (hand at y ~0.88, plate ~0.81) the program suggests lifting (z 0.15) to re-position, and Gemini instead keeps the hand low and pushes further in y, so it never re-positions (stage 1/2 at the end in 5 of 6 failures). The text "x = shelf_x x" is not a bug: it means "x of the key shelf_x" (the goal key is named shelf_x). One episode (original seed 129, a success) got one empty reply from a network timeout ("Operation timed out"), which the runner did not retry; moved to `logs/invalid_episodes/` for redo. **Runner fix:** `call_gemini` now waits 20 s and asks again on any other error (timeouts, connection resets) and asks again (max 2x) on an empty answer, so the agent is never given an empty reply. **TODO before the final commit:** a last pass of `llm_queue.sh gemini` over all tasks to redo any moved episode (now: plate-slide original seed 129), then re-run the empty-reply audit.
- **2026-12-17 (pick-place Gemma done, 12:50):** original 15/30, action 29/30, direction 17/30, facts 13/30; no empty replies. Unlike Qwen, few failures repeat one action (direction 2 of 13, facts 2 of 17): Gemma closes the gripper when told to open it and skips the small x/y corrections, so grasps miss or the puck is dropped, and the episode ends back in stage 1 (13 of 13 direction, 15 of 17 facts). Local queue idle.
- **2026-12-17 (pick-place Qwen3.5 done, 06:46):** original 7/30, action 30/30, direction 14/30, facts 2/30 (Gemini: 24/30/30/30); no empty replies. Failures stall in stage 1-2 (reach / grasp the puck): direction 12 of 16 and facts 23 of 28 repeat one action 10+ steps; original failures mostly wander (5 of 23 repeat). Gemma pick-place started. Gemini: quota ran out ~00:00 during plate-slide action (19/30); resumes ~16:00.
- **2026-12-16 (sweep-into Gemini done, ~21:10):** original 24/30, action 30/30, direction 30/30, facts 30/30; no empty replies. Next: plate-slide.
- **2026-12-16 (pick-place on local models, ~20:20):** per the user, `llm_queue.sh` runs pick-place (full grid, seeds 101-130) on qwen3.5:9b, then gemma4:e4b (THINK=off), alongside Gemini.
- **2026-12-16 (sweep Gemini done, ~20:05):** original 28/30, action 30/30, direction 30/30, facts 30/30; no empty replies. Next: sweep-into.
- **2026-12-16 (bin-picking Gemini done, ~18:55):** original 23/30, action 28/30, direction 24/30, facts 21/30; no empty replies; added to the round-2 table. Quota had run out 12-15 21:29 and came back ~16:35. Next: sweep.
- **2026-12-15 (redo done, 21:17):** the 64 invalid Gemini episodes were rerun (19:47-21:17, 8 busy-server waits, no empty replies). Check: all 80 Gemini conditions of the 20 finished tasks have 30 episodes and no step without a model reply. Gemini rows in both tables replaced. Changed cells: button-press-topdown facts 22->23; door-open original 20->19; stick-push original 25->23, action 29->30, facts 25->24; door-close original 26->27; push-back original 11->10; peg-insert-side action 26->30, facts 17->16; button-press-topdown-wall original 11->13. Corrected totals: round 1 (of 240) original 167, action 239, direction 237, facts 180; round 2 so far (12 tasks, of 360) 262 / 360 / 355 / 325. Round 2 resumed at 21:17 on 7 keys with bin-picking.
- **2026-12-15 (order revised, ~20:10):** per the user, the three gate-failing tasks (pick-out-of-hole, plate-slide-back, plate-slide-back-side) run last, after every gate-passing task: 15 priority tasks, then peg-unplug-side, door-unlock, disassemble, pick-place-wall, dial-turn, then the three.
- **2026-12-15 (new Gemini order, ~20:05):** per the user, after the redo Gemini runs 27 priority tasks first: reach-wall, bin-picking, shelf-place, pick-out-of-hole, peg-insert-side, push-back, sweep, sweep-into, plate-slide, plate-slide-back, plate-slide-side, plate-slide-back-side, coffee-push, button-press, button-press-topdown-wall, button-press-wall, coffee-button, handle-press, handle-press-side, window-open, window-close, handle-pull, handle-pull-side, door-close, door-lock, faucet-open, faucet-close (9 already done, so 18 new); then the other unfinished round-2 tasks (peg-unplug-side, door-unlock, disassemble, pick-place-wall, dial-turn). New in the grid: pick-out-of-hole, plate-slide-back, plate-slide-back-side (fail the dev gate; run per the user); `check_frozen.py --save` done for them.
- **2026-12-15 (push-wall Gemini done, 19:47):** original 12/30, action 30/30, direction 30/30, facts 24/30; added to the round-2 table. Redo of the 64 invalid episodes started at 19:47 as planned.
- **2026-12-15 (redo first, ~19:40):** per the user, the redo of the 64 invalid episodes now runs right after push-wall finishes (before peg-unplug-side); round 2 resumes after it on the usable keys (`prio_redo.sh`).
- **2026-12-15 (invalid episodes audit, ~18:20):** audited every episode (2,293 Gemini, 960 each local) for steps with an empty model reply (an API failure, not a model choice). Local models: none. Gemini: 64 finished episodes had at least one: 4 with all 30 empty (peg-insert-side action seeds 101-104, disabled key), 4 with 3, 7 with 2, 49 with 1 (503 "high demand" or a key disabled mid-episode); 21 of them failed. All 64 were moved to `logs/invalid_episodes/` (same folder layout; not in git) and will be redone with the fixed runner, which now never gives the agent an empty reply. Per condition: assembly facts 1, original 1; button-press-topdown action 3, facts 2, original 1; button-press-topdown-wall original 5; door-close direction 2, facts 2, original 3; door-lock action 1, original 1; door-open facts 3, original 3; drawer-open action 1, direction 1, original 1; peg-insert-side action 6, facts 1, original 1; push original 1; push-back original 3; reach facts 1; shelf-place action 2, facts 2, original 4; stick-push action 2, facts 3, original 4; window-open action 2, direction 1. **Until the redo, the tables above include these episodes; the numbers will be replaced after it.** The redo runs automatically after round 2 ends (`redo_pass.sh`: `llm_queue.sh gemini` over the 14 affected tasks; finished seeds are skipped, so only the 64 missing ones run, ~1,100 requests). Supersedes the earlier peg-insert-side TODO.
- **2026-12-15 (shelf-place Gemini done, ~17:55):** original 21/30, action 30/30, direction 28/30, facts 28/30; added to the round-2 table. Next: push-wall (6 keys).
- **2026-12-15 (key care + runner fix, ~17:35):** found that peg-insert-side `action` runs 01-04 (seeds 101-104) got an empty reply on all 30 steps: their key had been disabled (401) and the runner fed the agent empty replies instead of switching key. So the 26/30 in the round-2 table is really 26 of 26 valid episodes; **TODO: delete those 4 run folders and redo them once the queue has finished** (no other episode has more than 2 empty replies). `optimize_meta.py` now drops a key on 401/403 (disabled or invalid) and waits 20 s and asks again on 500/503 instead of returning an empty reply. Per the user (few keys left), the hourly key check is gentler: a key that ever answered 401 is never contacted again, keys in use are not probed (the runner handles their quota), and the others are probed at most every 3 h (`usable_keys.py`, state by key number only).
- **2026-12-15 (old runs deleted, ~17:30):** per the user, deleted all 88 pre-`mw` run folders: v1-v5 (per-task programs), mw1-mw5 (early generic-program runs) and `original` on seeds 1-30 (Gemini and qwen2.5-7b). Their results stay in the tables and change log here; the 65 that were in git can be restored with `git checkout 79f08a1 -- <folder>` (step files and summaries; frames were never committed). 23 untracked folders (mostly mw2-mw5 qwen2.5 and short Gemini checks, two hand-insert v5) are gone. Only `runs_*_mw_*` folders remain.
- **2026-12-15 (Gemini paused, 11:45):** every usable key ran out of daily quota around 23:15 on 12-14 (keys 14-16 and 20-23 'day'; 1-13 still refused per minute; 17-19, 24, 25 disabled). shelf-place action at 22/30 (21 successes). The Mac also slept 01:15-08:56 (the launcher had no `caffeinate`); added `caffeinate -i -w <launcher pid>`. Quota resets about 16:00; the launcher retests hourly and resumes.
- **2026-12-14 (door-lock Gemini done, ~20:35):** original 25/30, action 30/30, direction 30/30, facts 26/30; added to the round-2 table. Next: shelf-place. Key check 20:14: 6 of 25 usable.
- **2026-12-14 (local runs all done, 20:33):** Gemma stick-push original 17/30, action 30/30, direction 0/30, facts 0/30 (direction/facts: 18 and 20 of 30 episodes repeat one action 10+ steps). Round 1 is complete for all three models; totals of 240 (original/action/direction/facts): Gemini 170/238/237/180, Qwen3.5-9B 133/237/100/48, Gemma-4-E4B 143/218/62/60. Only Gemini round 2 is still running.
- **2026-12-14 (window-open Gemini done, ~19:04):** 30/30 in all four conditions; added to the round-2 table. Gemma stick-push direction finished 0/30; facts running.
- **2026-12-14 (button-press-topdown-wall Gemini done, ~18:00):** original 11/30, action 30/30, direction 30/30, facts 27/30; added to the round-2 table.
- **2026-12-14 (stick-push Qwen3.5 done, ~17:15):** original 23/30, action 30/30, direction 12/30, facts 0/30; Qwen3.5 has all 8 tasks. Gemma stick-push (the last local run) started.
- **2026-12-14 (peg-insert-side Gemini done, ~16:20):** original 12/30, action 26/30, direction 28/30, facts 17/30; added to the round-2 table. Took ~3 h: usable keys fell to 4 (13:13) and 2 (15:13), with a 1 h wait. Keys 17-19, 24, 25 now fail with 401 UNAUTHENTICATED "The bound service account is deleted or disabled" (ACCOUNT_STATE_INVALID): Google disabled them. 1-13 still refused per minute. 16:14 test: 7 of 25 usable (14-16, 20-23).
- **2026-12-14 (push-back Gemini done, ~13:00):** original 11/30, action 30/30, direction 30/30, facts 30/30; added to the round-2 table. Estimate: local done ~Dec 15 morning, Gemini ~Dec 18 (10-12 usable keys).
- **2026-12-14 (pick-place Gemini done, ~11:28):** original 24/30, action 30/30, direction 30/30, facts 30/30; added to the round-2 table.
- **2026-12-14 (door-open Gemma done, ~11:20):** original 0/30, action 16/30, direction 0/30, facts 0/30; added with notes. Local queue on stick-push (Qwen3.5, then Gemma), the last task.
- **2026-12-14 (usable keys only, 10:43):** per the user, Gemini now runs only on keys that answer. Key test (one tiny request each): keys 1-13 refused with "request limit per minute for a region" all morning (since ~06:00), 14-16 at or near their daily 500. A launcher (scratchpad, keys in env only) tests every key hourly (`logs/gemini_keys.log`, key numbers only) and restarts `llm_queue.sh gemini` with just the usable keys when the set changes; it waits while none works. First test: 1 of 16 usable (key 15, then out of daily quota). 11:19: user added 2 keys (18 total); usable 2 of 18 (the new keys 17, 18). 11:21: user added 3 more (21 total); usable 7 of 21 (14, 15, 17-21; 1-13 still refused per minute, 16 out for the day). 12:13: user added 4 more (25 total); usable 10 of 25 (16-25; 1-13 still refused per minute, 14-15 out for the day).
- **2026-12-14 (Gemini key rotation in the runner):** Gemini stalled ~06:10-10:30 at pick-place `original` run 21: 13 of the 16 keys returned 429 "request limit per minute for a region" while keys 14-16 worked, and the runner retried the same key (up to 30 waits per step), so the queue (which only switches keys when a whole run makes no progress) never moved on. `optimize_meta.py` now holds the whole `GEMINI_KEYS` pool: a per-minute 429 moves to the next key and it waits only when every live key was just refused; a daily-quota 429 drops that key and the run stops only when every key is out. Keys are masked in error messages. Retry behaviour only: prompts, replies and the episode logic are unchanged. Tested on dev seed 1 (scratch folder, deleted); queue restarted 10:33 (partial run_21 redone). About 3,230 requests used since the 12-13 16:00 reset.
- **2026-12-14 (door-open Qwen3.5 done, ~07:00):** original 0/30, action 30/30, direction 7/30, facts 2/30; added with notes. Local queue on Gemma door-open.
- **2026-12-14 (door-close Gemini done, 05:35):** original 26/30, action 30/30, direction 30/30, facts 24/30; added to the round-2 table. door-close took 5.5 h (direction alone 00:15-04:39): Google-side congestion overnight, about 340 rate-limit waits (mostly the 60 s fallback, no daily-quota detail) and 503 "high demand" errors; no key was out of quota for good. A 503 gives the agent an empty reply for that step (counted in `invalid_replies`: 7 of 120 door-close episodes had one).
- **2026-12-14 (drawer-close Gemini done, 00:05):** original 29/30, action 30/30, direction 30/30, facts 30/30; added to the round-2 table. Estimated finish: Gemini ~Dec 17 late (16 keys, if each is its own project), local ~Dec 15 evening.
- **2026-12-13 (button-press Gemini done, 23:17):** original 30/30, action 30/30, direction 29/30, facts 30/30; added to the round-2 table.
- **2026-12-13 (reach-wall Gemini done, 22:30):** original 29/30, action 30/30, direction 30/30, facts 30/30; round-2 table added under RUNNING.
- **2026-12-13 (drawer-open Gemma done, 22:10):** original 25/30, action 28/30, direction 2/30, facts 0/30; added with notes. Local queue on door-open (Qwen3.5 first).
- **2026-12-13 (Gemini round 2 started):** per the user, Gemini on all 40 tasks that pass the gate: the 32 not yet run were queued (list under RUNNING). `check_frozen.py --save` re-saved snapshots for the 32 (the 10 earlier CHANGED snapshots predated later fixes; none had LLM runs). Started 21:50 with 6 keys, restarted at ~22:00 with 13 keys and ~22:20 with 16 (no episode lost). Local queue continues in parallel.
- **2026-12-13 (drawer-open Qwen3.5 done, 18:37):** original 22/30, action 30/30, direction 10/30, facts 0/30; added with notes. Gemma drawer-open running.
- **2026-12-13 (button-press-topdown Gemma done, 11:24):** original 27/30, action 29/30, direction 4/30, facts 0/30; added with notes. Queue moved on to drawer-open (Qwen3.5 first).
- **2026-12-13 (queue restarted):** the local queue stopped ~00:30 when the previous Claude Code session ended, mid-episode in Gemma button-press-topdown `facts` (run_10 had no summary). Deleted that partial run_10 (the runner opens `steps.jsonl` in append mode, so a rerun would have added to the cut-off log) and restarted at 10:22; run_10 then finished normally. Note: after any interruption, delete run folders without `summary.json` before resuming.
- **2026-12-12 (button-press-topdown Qwen3.5 done):** original 30/30, action 30/30, direction 11/30, facts 0/30; added with notes.
- **2026-12-12 (push Gemma done):** original 26/30, action 25/30, direction 20/30, facts 16/30; added with notes.
- **2026-12-12 (iCloud sync off):** the user turned off iCloud Desktop sync (11:31); macOS moved the project into iCloud Drive, the editable `llfbench` install (pointing at `LLF-Bench/` in the repo) broke and the local queue skipped every condition after Qwen3.5 push (no folders were created). The project is back at `~/Desktop/research_projects/RL_project`, now local. Checked: git fsck clean, no tracked file missing, no cloud placeholders, all 1,800 round-1 episodes parse with matching step counts, no partial or empty folders; one old conflict copy `run_01 3` in `runs_drawer-open_mw5_facts_gemini-3.5-flash-lite` (mw5, not round 1). Local queue resumed (Gemma push, then the last 4 tasks). Qwen3.5 push: original 1/30, action 27/30, direction 10/30, facts 18/30.
- **2026-12-12 (assembly Gemma done):** original 0/30, action 30/30, direction 1/30, facts 0/30; added with notes.
- **2026-12-11 (assembly Qwen3.5 done):** original 0/30, action 30/30, direction 11/30, facts 0/30; added with notes.
- **2026-12-11 (Gemini round 1 done):** stick-push original 25/30, action 29/30, direction 30/30, facts 25/30; all 8 tasks done on Gemini (totals of 240: original 170, action 238, direction 237, facts 180). The queue's exit code 1 is from editing `llm_queue.sh` while it ran (zsh reads scripts lazily); harmless.
- **2026-12-11 (iCloud duplicate):** the repo is on the Desktop, which iCloud Drive syncs; it made a conflict copy `run_02 3` in `runs_stick-push_mw_direction_gemini-3.5-flash-lite` (seed 102 counted twice, same result: success in 7 steps) and some `frames 2` folders. Deleted the copy; no other round-1 folder has a duplicate seed.
- **2026-12-11 (hand-insert Gemma done):** original 18/30, action 30/30, direction 14/30, facts 14/30; added with notes.
- **2026-12-11 (hand-insert Qwen3.5 done):** original 27/30, action 30/30, direction 11/30, facts 4/30; added with notes. Gemini out of quota until ~16:00 (stick-push direction at 4/5).
- **2026-12-11 (round 1, door-open Gemini done):** original 20/30, action 30/30, direction 30/30, facts 15/30; added with notes. Qwen3.5 hand-insert direction 11/30.
- **2026-12-10 (layouts decision):** user keeps evaluation seeds 101-130 despite the layout overlap (env design); no new layout pool.
- **2026-12-10 (round 1, drawer-open Gemini done):** original 28/30, action 30/30, direction 27/30, facts 3/30; added with notes (a contradictory 'still on its way' note when blocked, to check on dev seeds). Gemini has used ~6,900 requests in round 1 so far.
- **2026-12-10 (reach Gemma done):** Gemma-4-E4B reach 30/30/21/30 (original/action/direction/facts); added with notes.
- **2026-12-10 (round 1, button-press-topdown Gemini done):** original 26/30, action 29/30, direction 30/30, facts 22/30; added with notes.
- **2026-12-10 (reach Qwen3.5 done; layout overlap found):** Qwen3.5-9B reach 30/30/28/24 (original/action/direction/facts). Found that seeds 101-130 map to 18 of the 50 layouts of pool 0, 16 of them used in dev seeds 1-100; noted under the round-1 table.
- **2026-12-10 (round 1, push Gemini done):** original 27/30, action / direction / facts 30/30; added to the table.
- **2026-12-10 (new local models):** downloaded qwen3.5:9b (7.6 GB) and gemma4:e4b (9.5 GB) with Ollama; both are thinking models: with thinking on, the 256-token reply cap is spent on reasoning and the answer is empty, so both run `--think off` (as qwen2.5, which has no thinking). Too big to load together on 16 GB, so one queue alternates them per task (qwen3.5 then gemma on each of the 8 tasks; summary in `logs/llm_queue_local_summary.log`). First qwen3.5 reach episodes ok.
- **2026-12-10 (round 1, assembly Gemini done):** original 2/30, action 30/30, direction 30/30, facts 25/30; added with notes. `llm_queue.sh` now takes any Ollama tag (suffix = tag with ':' -> '-') and THINK=on|off; qwen3.5:9b and gemma4:e4b downloading, queued on the 8 tasks.
- **2026-12-10 (qwen folders deleted):** user asked to delete all qwen round-1 folders (`runs_*_mw_*_qwen2.5-7b`, 7 folders: reach x4, hand-insert action/direction/facts); removed their rows from the round-1 table. Older mw1/mw2 qwen folders kept.
- **2026-12-10 (qwen stopped):** user stopped the qwen queue after hand-insert `action` 30/30, `direction` 7/30, `facts` 3/22 (run_23 left without a summary); qwen `original` hand-insert and the other 6 tasks not run. Gemini continues.
- **2026-12-10 (round 1, hand-insert Gemini done):** original 12/30, action / direction / facts 30/30 each; added to the round-1 table with a note on the original failures.
- **2026-12-10 (round 1 start):** `optimize_meta.py`: episodes reset with `mw_env.reset` (as the bench: clears the physics state the previous episode leaves, so a seed replays the same whatever ran before it); the program hash and snapshot now cover every local module the program loads (`feedback_mw.py` + `mw_feedback/` + `mw_tasks.py`, copied to `feedback_program_<sha>_files/`; a single-file program keeps its old hash). New `llm_queue.sh`. Pilots (push action, reach facts, reach original; seed 101, qwen) ran correctly and were deleted. qwen queue started on the 8 tasks; the `original` condition is named `runs_<task>_mw_original_<model>` because `runs_<task>_original_<model>` already holds seeds 1-30.
- **2026-12-10:** **start-pose learner** (user asked for it; `mw_play --probe start`, `analyze_mw.start_trials / start_focus / learn_start_pose`, `feedback_mw.frame_offset / floor_clamp / approach_stalled`, `mw_build.sh` step). The pose learned from single moves pools moves made after the object had moved, so for handles it landed on top of the grip bar. Start probes run ONE trial per episode from rest: offset from the object in the push frame (along u, across 'up' - world x for a vertical push - and sideways), approach (down / +-x / +-y) and gripper drawn; candidates = the 8 best cells of the pose-from-moves table (sideways direction drawn, a third centred), 20% at the current pose (baseline), 20% uniform; later rounds sample around the 10 best distinct neighbourhoods (successive halving); execution noise 5 mm (0.02 hid the precise poses). A trial counts only on env success (half way was too weak: lever-pull). Grouped by the COMMANDED offset + approach + gripper (what a program controls; the reached offset differs where the hand is blocked). Adopted only if the best neighbourhood's Wilson lower bound (>= 15 trials within 1.2 cm) beats the baseline's upper bound. The program uses the full frame and two in-episode rules only when a start pose was adopted: a contact point below the learned floor is aimed at the floor, and a sideways approach blocked going down at its start point moves in from there (the probe does the same). In `mw_build.sh` it runs (4 x 300 episodes, seeds 15000+) only if the clean check still fails. Results, rebuilt from scratch with the final code: **handle-pull 0 -> 100/100, 70/70; handle-pull-side 0 -> 100/100, 65/69** (seeds 15000-16199 / 16200-17399); lever-pull adopted a pose (23/33 in probes) but the program stays 0/100 - the level lever falls when touched and the hand then jams on the hinge housing; needs the rotate family's in-motion handling, not a start pose. Every other contact task's knowledge is unchanged except a new 'candidates' list the program does not read (checked by re-learning all 32). **Study: 40/50 pass; linear family 6/6.**
- **2026-12-09 (late night):** **handle-pull env bug fixed, task back in the study (50 tasks).** The bug is in Meta-World's scripted expert (installed `metaworld` package, not llfbench): `SawyerHandlePullV2Policy._desired_pos` returns `pos_handle[2]` (a number) instead of `pos_handle`; llfbench calls the expert every step for its feedback, so the step crashed. `mw_env.py` now replaces that method at import with the same logic returning the vector (40/40 probe episodes crashed before, 0/600 steps after). Removed from `mw_tasks.EXCLUDED`; old play (collected while crashing) moved aside; rebuilt with `mw_build.sh` + `pose_grid` (seeds 13800-14199) and `pose_approach` (14200-14599) probes. **Not solved: 0/100.** The learned contact pose swings with the data: 5 cm above the handle point (play counted the handle springing back as following a lift) -> 0/100; 2 cm under it, gripper closed, approached from -x -> **91/100** (55/70 perturbed); after re-running the guided rounds with that pose, 4.5 cm above (during a real lift the hand is above the handle point, which lies below the grip bar; at rest that pose lands on top of the bar) -> 0/100. The contact model cannot say 'come in from the side under the bar' - the same open problem as handle-pull-side. Kept in `analyze_mw.learn_contact`: a pose whose median position at the object's rest height is below the learned floor is not a candidate (it was only seen with the object already raised); this changes only handle-pull and handle-pull-side (all other tasks' knowledge byte-identical, checked). Tried and reverted: ignoring moves where the object springs back toward its start (changed 9 other tasks' poses); a world x, y side-offset learner for vertical pushes (never triggered: too few moves per 1 cm cell). Study: **38/50 pass**.
- **2026-12-09 (night):** **perturbed gate lowered to 90%** of undisturbed episodes (user; `bench_programs.GATE`). Same bench, now **38/49 pass**: assembly 22/24 (92%) and bin-picking 68/75 (91%) pass; next below the line are pick-out-of-hole 42/48 (87.5%), basketball 20/23 (87%), plate-slide-back 25/30, -back-side 38/46, coffee-pull 21/35. **Orientation checked: not available.** The LLF observation gives positions only (e.g. assembly: hand_pos, gripper, wrench_pos, peg_pos; box-close's box_pos is x, y only), so a program limited to what the agent sees cannot read the wrench's / peg's / hammer's / stick's turn. Only indirect inference is left (how the object's position moves relative to the hand while held), which `grasp_shift` already partly does.
- **2026-12-09 (evening):** (ccc) **carry-wall top** (`analyze_mw.learn_carry_walls`): the highest blocked hand within 0.03 of the wall's face, not the 90th percentile of all blocked hands. push-wall's top was 0.089 while pucks carried at 0.11 still hit the wall, and rising there while wedged flung the puck off the table; now 0.155. (The max over ALL blocked hands gave basketball 0.40 and broke it, 0/100: blocks far from the face are not the wall.) push-wall 89/100 → **100/100, 49/50 (pass)**; bin-picking, basketball, pick-place-wall, shelf-place re-learned, unchanged. (ddd) `feedback_mw.route`: a waypoint within the learned depth of a wall the EMPTY HAND met is at the face, not beyond it - no routing over (coffee-pull: the mug stands at the machine, 0.003 past the face; the hand hovered at 0.45 above it all episode). Carried-object walls still route (shelf-place's place point is just past the shelf front; exempting those too cost shelf-place 10 clean episodes). coffee-pull clean 96 → 100/100, perturbed 14 → 21/35. Tried and reverted: over-the-top-then-down for such waypoints (95/100, 16/35). (eee) push family: no push is started or continued while the object moves > 5 mm a step more than 30 deg off the push line (`SETTLE`; soccer: the hand nudged the ball coming down beside it and then pushed it while it rolled sideways). plate-slide 19/21 → **99/100, 21/21 (pass)**; soccer unchanged (50-55/100: even lined-up pushes deflect the ball ~30 deg and it rolls away). Tried and reverted: bin-picking grasp shifts cycling through other sides after the toward-target shifts (the open finger lands on the bin's front wall when the block lies against it; +y alone fixed 3 of 7 failing seeds, cycling 0-2). Full bench `mw_results/bench_all_walls_settle.txt`: **36/49 pass** (push-wall, plate-slide new; none flipped to fail; button-press-wall 86 → 84/86, basketball 21 → 20/23). Afterwards tried in copies and not adopted: grasp shift along the target direction's main axis only (plate-slide-back 25 → 26/30, -back-side 38 → 41/46, but bin-picking 68 → 65/75; no gate change); shift limit 0.08 / 0.10 (no change); carry walls ignored by the empty hand (no change: basketball's high travel comes from the learned sweep height). `check_frozen`: 10 tasks' feedback text changed (re-learned knowledge), 16 unchanged.
- **2026-12-09 (later):** (zz) **fixed axes measured from each episode's start** (`analyze_mw.learn_fixed_axes`): the range test used absolute coordinates, so an object that starts anywhere in a 0.1 box never got its fixed axes. handle-pull-side's handle only moves up, but the push direction pointed 0.047 sideways toward the target point and pulled the hand off the rising handle. Now x, y fixed there; 13 passing tasks gained axes they truly never move along (press, linear, door-lock / unlock); re-learned and benched: no change beyond +-1 episode. (aaa) new play probes in `mw_play.py`: `--probe pose_wide` (sideways offsets uniform +-0.08), `pose_approach` (start at the learned contact pose, approach direction uniform from down / +-x / +-y), `pose_grid` (start offsets uniform +-0.1 in x, y and -0.04..+0.03 in height around the object's point). Run on handle-pull-side and lever-pull (seeds 12000-12399, 12400-12799, 12800-13199, 13200-13799; tags pose_wide, pose2, pose_approach, pose_grid). (bbb) handle-pull-side, findings: the best place for the hand is 4 cm to +x of the handle point, level with it (80% of 25 first lifts from there led to success vs 11% under the point); coming down onto the point lands on the handle. Tried and reverted (no bench change, still 0/100): a learned world-frame side offset for vertical pushes (it found that place), and switching to a sideways approach after two blocked descents (the hand got level with the handle, then slid along it on the lift). Not solved. lever-pull 0 → 2/100. Full bench `mw_results/bench_all_fixedaxes.txt`: **34/49 pass**, unchanged (drawer-close 35 → 34/35, lever-pull 0 → 2/100).
- **2026-12-09:** (ww) **reset fix in the LLM runner too (user approved):** `mw_env.reset(env, seed)` = reset + clear joint velocities and solver warm start; used by `bench_programs.py` and `agent_meta.py` (runs already in progress keep the old code until restarted). LLM results from before this change are not exactly comparable episode by episode. (xx) carry steps are capped at the learned `max_step_kept` after the carry floor and wall routing (those could raise the waypoint past it; basketball seed 73 made a 0.27 step). Tried and reverted: (1) a sideways line-up after a push jam (plate-slide seed 71: the plate drifted 0.09 sideways and jammed on the cabinet frame; the rule moved it into line but cost coffee-push its pass, 100 → 96 clean, and plate-slide 19 → 17/21); (2) letting the approach-side learner use objects that never leave the table (found no required side in plate-slide's play: play never pushed in from off-axis near the target). Remaining basketball failures: the ball rolls out of the hand's reach (y < 0.4, seed 54) or slips from an off-centre grip during the carry (seed 73). (That full bench was stopped: it loads the program per task and would have mixed in the next change.) (yy) `feedback_mw.drag_count`: seen in the episode (contact plan), if while positioning the object moves with the hand, away from the target, two steps in a row, with the hand 0.03-0.07 above it (on top of it), the hand rises and the contact point moves 0.02 further back per such run (up to 0.06) (plate-slide-side seed 60: the hand landed on the plate's rim and pulled it 0.09 the wrong way). plate-slide-side 14/15 → 15/15 (pass). Narrowed after first tries: any height also caught button-press's spring-back (72 → 58/73); one step also caught a nudge during the random moves (plate-slide 19 → 15/21). Full bench `mw_results/bench_all_drag.txt`: **34/49 pass**, none flipped to fail (button-press 72 → 71/73, plate-slide-back-side 39 → 38/46).
- **2026-12-08 (night 7):** (tt) **bench made reproducible per seed.** Metaworld's reset leaves MuJoCo joint velocities (`qvel`) and the solver warm start (`qacc_warmstart`) from the previous episode in the same env, so an episode's contacts depended on which seed ran before it (peg-unplug-side seed 43: success alone or after 18, fail after 42). `bench_programs.py` now zeroes both after reset and calls `mj_forward`. **`agent_meta.py` (LLM runs) reuses one env across runs and has the same leak; not changed (needs the user's OK).** Full bench `mw_results/bench_all_reproducible.txt`: 32/49 (coffee-push and peg-unplug-side now pass; pick-place 45/48 and plate-slide 19/21 now fail - their earlier passes partly depended on the previous seed). (uu) hold plan: an object that slid > 0.01 per step for two steps in the same direction (on its own, e.g. a knocked puck rolling) is aimed at where it will be when the hand arrives (distance / learned max move per step, at most 5 steps). pick-place 45 → 46/48 (pass). Variants tried: always leading (bin-picking clean 100 → 96), leading only with the hand > 0.06 away (never fired). Full bench `mw_results/bench_all_lead.txt`: **33/49 pass**, no task flipped to fail (bin-picking 69 → 68/75, push-wall 47 → 46/50).
  (vv) Tried and reverted: a placement search (when the placed object stops > 0.01 above the target near it in x, y, try 8 sideways offsets of 0.012 / 0.02). It fired in assembly seed 13 but the ring never dropped: the program tracks the wrench's handle, and a knock turns the wrench (rotation is not observed), so the hole is further off. assembly stays 22/24.
- **2026-12-08 (night 6):** (rr) `feedback_mw.grasp_shift`: seen in the episode, if the hand going down over the object is stopped twice while still above the learned hover height (something above the object, not the object), the grasp point shifts 0.02 toward the target per two such steps, up to 0.06, to grip the part sticking out (plate-slide-back: the plate knocked under the cabinet's overhang); the 'stopped above the closing height, close there' rule no longer fires above hover height. (ss) hold plan: an object whose z is a learned fixed axis is held at the learned grasp height (plate-slide-back-side seed 15: hand 0.15 above the plate, dragging it). Tried and reverted: the travel floor in the approach stage; shifting every blocked step. Full bench `mw_results/bench_all_graspshift.txt`: 32/49 (unchanged); plate-slide-back perturbed 11 → 23/31, plate-slide-back-side 26 → 38/45; small losses in tasks that already fail: bin-picking 68 → 67/73, box-close 30 → 28/100 clean, coffee-pull 15 → 14/36.
- **2026-12-08 (night 5):** (oo) the learned plan choice (contact vs hold, `learn_plan`) now covers every contact family, not only push; `mw_build.sh` runs grasp exploration and hold rounds for all of them (inert until hold rounds exist). (pp) handle-pull-side diagnosed, not fixed: the handle is a bar along x near the table; in all play the hand was never below it, and lifting moves followed only 11–41% of the time whatever the gripper or sideways offset (its rises were mostly rebounds after being pressed). It needs targeted probing; parked. (qq) `feedback_mw.rise_blocked`: seen in the episode, if the hand was sent straight up twice and rose < 3 mm, it backs out 0.06 toward where it came from (plate-slide seeds 1, 69: pushed past the plate under the overhang). plate-slide 20/22 → 21/22 (**pass**). Diagnosed, not fixed: plate-slide-back (perturbation pushes the plate under the cabinet's overhang, the hold plan's descent is blocked), coffee-push (strong push + coast sends the mug past the target into the machine), plate-slide-side seed 60 (hand lands on the plate's rim and drags it). Full bench `mw_results/bench_all_backout.txt`: **32/49 pass**, no regressions (soccer 15→16/39 and coffee-pull 13→15/36 perturbed also improved).
- **2026-12-08 (night 4):** (ll) `feedback_mw.dead_point`: a hinged object (learned circle) that has not moved 5 mm after 3 push steps is pushed along its circle instead of toward the target (dial-turn seeds 8, 59: the knob faced the hand, so the push pressed on the axle). dial-turn 98 → 100/100. (mm) `locate_target` also fits a target that never varied in play when the episode's first distance reading contradicts it by > 5 mm (handle-press seed 49: the handle started 0.02 lower than in play). (nn) press / slide steps aim half the success radius short of the target (a press cannot be undone; the handle ran 0.024 past it). handle-press 29/31 → 31/31, handle-press-side 39/45 → 44/45: both pass. First full bench found two regressions, fixed: reach / reach-wall 0/100 (the target fit compared the reading with the object, but reach moves the hand; now only when the object is the mover) and button-press 97/100 (aimed 0.01 short with 0.021 to go, the hand stopped pressing; now shortened only when more than two success radii remain). Re-run `mw_results/bench_all_press_rotate.txt`: **31/49 pass**, no regressions. Fully solved families: reach 2/2, press 7/7. rotate 7/8 (lever-pull), linear 4/5 (handle-pull-side).
- **2026-12-08 (night 3):** the user freed seeds 1–30 too: the bench gate now runs on seeds **1–100** (`bench_programs.SEEDS`), clean gate ≥ 99/100 (still at most one failure), perturbed ≥ 95% of undisturbed, noise reported only. Full bench running → `mw_results/bench_all_seeds1-100.txt`. Earlier bench files are on 31–100.
  Bench bug fixed: in perturbed mode, when the random moves themselves solved the task before step 3 (coffee-button: 60 of 100 episodes), the 'knocked' flag was never set for that episode and the previous episode's value was used (on a worker's first episode it crashed). Such episodes now count as disturbed (`kn = True` until step 3). Earlier perturbed counts may include these leaked episodes; full bench re-run on 1–100.
  Corrected full bench on 1–100 (`mw_results/bench_all_seeds1-100.txt`): **28/49 pass**, no errors. Same pass set as on 31–100 except dial-turn (98/100 clean). Only reach is a fully solved family; rotate 6/8, press 5/7, linear 4/5, grasp 4/8, push 4/12, insert 2/5, tool 1/2.
- **2026-12-08 (night 2):** (gg) **seed policy:** LLM evaluation moves to seeds above 100 (user's decision); seeds 1–100 are for program development. `CLAUDE.md` updated; the evaluation scripts' default seeds are unchanged, so new runs must pass seeds >100. (hh) checkpoint after the push fixes: full bench in `mw_results/bench_all_push_fixes.txt`, 27/49 pass; the only regression against `bench_all_grasp_fixes.txt` is coffee-push (perturbed 12/13). (ii) the rotate plan now uses the learned sideways approach (`side_approach` in `decide_moving`), plus fresh guided rounds (`play_mw_round3`) for door-unlock, dial-turn and lever-pull: dial-turn 25 → 69/70, 53/53 (**pass**), door-unlock 48 → 55, lever-pull 0.
  (jj) `feedback_mw.position_floor`: seen in the episode, not learned. If the empty hand is sent sideways while positioning and twice in a row advances < 4 mm, it travels CLEAR above that height until it is over where it is going; never applied when moving in onto the contact point. door-unlock 55 → 70/70, 62/62 (**pass**). Full re-bench `mw_results/bench_all_rotate_fixes.txt`: **29/49 pass**, no regressions; `check_frozen` shows the same 6 changed tasks as after the push fixes (none new).
  (kk) lever-pull diagnosed, not fixed. The lever is spring-loaded: when the hand loses contact it springs back to rest in one step (a 'setback', after 40–60% of the lifting steps in all 1,800 play episodes, wherever the hand was). The hand loses contact by being flung sideways off the bar while pushing along the straight line to the target, about 45° into the pivot. Tried and reverted: (1) pushing along the learned hinge tangent (lever-pull still 0; door-open 70 → 0); (2) counting a push that is followed by a setback as failed in `learn_contact` (pose moved 5.75 → 3.75 cm toward the pivot, still 0/70). Deferred like stick-pull. `bench_programs.py` gained `BENCH_PROGRAM=<file>` to bench a variant program.
- **2026-12-08 (evening):** push-family fixes. (cc) contact-pose refinement scores each 5 mm sub-bin by its worst
  case (lowest of it and its neighbours) - the old 'no cliff next to it' rule dropped plate-slide's best height
  (0.055-0.060 above the plate, 0.93) and picked 0.0625 where the clean hand slid over it: plate-slide 0 -> pass,
  soccer 29 -> 40. (dd) walls need jams spread >= 0.04 across their face (`MIN_WALL_SPAN`), and opposite walls on one
  axis within 0.05 of each other are a pinned hand, not walls (plate-slide-back's and coffee-pull's false walls over
  the object): coffee-pull 0 -> 63. (ee) approach side to the contact point by a statistical test (side's 95% lower
  bound above down's upper bound) instead of a fixed 15-point margin. (ff) `locate_target`: where the target varies
  between episodes and is not observed (learned spread > 0.01) but the env reports the object's distance to it
  (info obj_to_target), the target is fitted online to this episode's readings, held near the learned point by its
  spread: plate-slide-back 0 -> 70/70 clean, plate-slide-back-side 60 -> 70. `mechanics_table.py` ->
  `mw_results/mechanics.md`: per task, the plan skeleton and every learned mechanic switched on, with its evidence.
  Tried and removed: a sideways re-approach to the grasp point when the descent is blocked (play never showed which
  side works once blocked). Checkpoint (re-learn all, check_frozen, bench all) running.
- **2026-12-08 (afternoon):** checkpoint after the grasp fixes: every task re-learned, full bench
  (`mw_results/bench_all_grasp_fixes.txt`): 28/48 pass. (bb) the stall floor (x) now also covers 'place' steps:
  push-wall learned a carrying wall whose top (from low carries in play) was too low and fell 48 -> 25; with the
  floor it is 64/70. Grasp family first try -> now: shelf-place 7 -> pass, pick-place-wall 60 -> pass, bin-picking
  0 -> 70 (44/48 perturbed), pick-out-of-hole 70 (33/36), box-close 21 -> 18. Feedback text changed (check_frozen)
  for basketball, peg-unplug-side (new sweep height; perturbed 28/29 -> 27/29, now fails the gate by one episode),
  reach-wall (wall-crossing check; still passes) and handle-pull-side (rebuilt earlier); the other 22 unchanged.
- **2026-12-08 (day):** grasp-family fixes (all generic; each switches on only where play or the episode shows it).
  (x) `feedback_mw.carry_floor`: two carry steps in a row in which the held object did not advance toward where
  the hand was sent -> carry at least CLEAR above that height for the rest of the episode (bin-picking: the cube
  dragged into the bin's side). (y) `analyze_mw.learn_carry_walls`: walls from carrying moves that were blocked
  (shelf-place's shelf front +y 24%, pick-place-wall +y 48%, bin-picking +x 28%, basketball +y 24%; the other
  grasp tasks <= 8%); `route` now checks the height at which the straight path crosses a wall (it skipped any wall
  when the destination was above its top). (z) `analyze_mw.learn_sweep`: the height above an object at rest that an
  open hand must pass sideways not to move it (most tasks 0.06-0.08; box-close 0.14, the lid's handle); used for
  the sideways part of the approach. (aa) `rose_with_hand`: an object that rose at least half as much as a lifting
  closed hand counts as held even outside the learned grip offsets (box-close's lid swings on its handle).
  Results so far: bin-picking 0 -> 70/70 clean (44/48 perturbed), shelf-place 7 -> pass, pick-place-wall 60 -> pass,
  box-close 21 -> 18 (open: the lid swings over the hand and pries the fingers open), pick-out-of-hole 33/36
  perturbed (physics jams). Full re-learn + check_frozen + bench of all tasks running.
- **2026-12-08 (morning):** batch 2 built (all 22 remaining tasks, program frozen); ~41,000 play episodes, none cut
  short by the env. First-try gate bench (`mw_results/bench_firsttry_batch2.txt`): 6/22 pass - sweep, sweep-into,
  coffee-push, door-lock, faucet-open, faucet-close. Close: pick-out-of-hole (70 clean, 33/36 perturbed),
  plate-slide-side (70, 8/9). Failing by family: grasp 0/5 pass (bin-picking 0, shelf-place 7, box-close 21,
  pick-place-wall 60), push 4/10 (plate-slide, plate-slide-back, coffee-pull 0; soccer 29, push-wall 48), rotate 3/6
  (lever-pull 9, dial-turn 25, door-unlock 48), hammer 32. **Study: 49 tasks, all built, 28 pass.** Fixes next.
- **2026-12-08 (late night):** env-bug scan of the 22 unbuilt tasks (40 exploration episodes each, seeds 20000+):
  no env errors in any. hammer moved from family `tool` to `insert` in `mw_tasks.py`: it has no separate tool key
  (the hammer is the held object, the nail is not observed), so the tool explorer crashed. All 22 now building with
  the program frozen (6 parallel queues); first-try results to follow.
- **2026-12-08 (night):** (u) learned approach path to the contact point (`analyze_mw.learn_approach_path`,
  `feedback_mw.side_approach`; pose probes now also come in sideways): every current contact task keeps 'down'.
  (v) **handle-pull excluded** (user decision): Meta-World's scripted expert for it returns a scalar near the handle,
  llfbench's wrapper computes that expert every step and returns no observation (148 of 400 probe episodes); see
  `mw_tasks.EXCLUDED`. `mw_play.py` now ends an episode when the env returns no observation and counts it.
  (w) handle-pull-side still 0/70: an open hand lifts the handle 1-2 cm and slips off; candidate fix: the push
  family's learned push-vs-hold choice for every contact family (not done yet). 49 tasks: 27 built, 22 pass.
- **2026-12-08 (later):** batch 1 of the 32 remaining tasks (press 5, linear 4, insert 1) built with the program
  frozen; first try 3/10 pass (table in section 1). Fixes: (r) press / slide push by one learned object step (precise,
  a press past the target cannot be undone) and switch to the learned strength only after a step started at the
  contact point did not move the object (`short_press_failed`): coffee-button 0 -> 70, button-press-wall 64 -> 70;
  using the strength always broke handle-press (70 -> 36, pressed past its target). (s) `mw_build.sh`: strength
  probes only once the contact pose is known; if it is learned only from the rounds, late strength probes (11400-11799)
  and a third round (11800-11999) - window-close now passes. (t) `bench_programs.py` / `check_consistency.py` accept
  any task (generic program by default; tasks without a usable model skipped). Open: handle-pull / handle-pull-side
  (lift from below: probes and plan only come down from above), handle-press(-side) perturbed. Full bench 22/28.
  `mw_build.sh` lost its execute bit when rewritten from Python (builds exited at once); fixed with chmod.
- **2026-12-08:** (l) **push plan learned from play** (`analyze_mw.learn_plan`, `feedback_mw.plan_choice`): push tasks
  also get grasp exploration (`mw_play.py --explorer grasp`, seeds 9800-10199) and guided rounds with the grasp plan
  ('hold', seeds 10200-10599, `FEEDBACK_PLAN`); the plan that reached the target more often in guided play is kept.
  push contact 0.82 vs hold 0.95, push-back 0.28 vs 0.90 -> both hold. Measured cause: with open fingers the puck
  followed the hand only toward -y; held (closed around it) it followed every direction. push-back 67/70, 26/37 ->
  **70/70, 36/37, noise 69**; push 27/30 -> **29/30**. A world-frame contact pose was tried first: push-back 69/70
  clean but 9 perturbed (a pull fixed toward -y cannot move a knocked puck back), so not used. Hold-plan data is kept
  out of the contact pose and strength tables (it made 'closed right over the puck' push's contact pose). (m) contact
  pose cell scored by its worst needed direction (45-degree sectors with >= 5% of moves) only when the pooled best
  fails some direction (< 0.5): no current task changed. (n) held-model prior pools a thin cell (< 5 moves) with its
  neighbours. (o) **fixed object axes** (`learn_fixed_axes`): axes the object never moves along are left out of the
  push direction (stick-pull's thermos point stays at z 0.13, goal at z 0.02: pushes pointed 25 degrees into the
  table; drawer-close's direction was tilted 16 degrees). (p) **tool probes** (`--probe tool_pose`, `tool_strength`,
  seeds 10600-11399, in `mw_build.sh`): stick-pull now has a tool pose and strength (all 18 pass the consistency
  check) but still 0/70 - the learned pose does not reproduce. The tool family now pushes with the learned
  strength, as push did (stick-push unchanged 70/70). (q) all knowledge re-made with the current analyzer; full bench
  15/18 (`mw_results/bench_all_1208.txt`); `check_consistency` uses the plan the program uses.
- **2026-12-07 (after midnight):** (i) **walls** (`analyze_mw.learn_walls`, `feedback_mw.route`): a wall is a
  place where program-guided play jammed (hand still for 3 steps, sent >= 0.06 away, touching nothing) in >= 2.5% of
  guided episodes, in one direction, with the hand seen past it. reach-wall: 28/400 episodes jammed toward +y at
  y~0.79, stuck hands up to z 0.16; the other 17 tasks 0-7 scattered jams at the edge of the reach -> no wall.
  (Random-play stuck points could not tell walls from the reach edge or fixtures.) Plan, every family: while not past
  a wall and the waypoint is beyond it, rise to the highest stuck height + 0.04, cross, then go on; always over (width
  unknown). New fact line (where moves got stuck and how high stuck hands were) and a 'stopped where moves got stuck'
  note. reach-wall 60/70 -> **70/70, 40/40, noise 70/70 (pass)**. (j) `check_frozen.py` + baselines for the 17 tasks:
  with routing switched off only reach-wall's text differs - the other 16 are word for word the same. (k) qwen
  queue2 stopped (it ran the old mw2 program).
- **2026-12-07 (late night):** (g) **strength probes for every contact family** (only 2 command bins from the pose
  probes left drawer-close's push too short, 18/70 -> 70/70). (h) **approach probes** (`mw_play.py --probe approach`,
  grasp / insert, seeds 9500-9799, a `mw_build.sh` step): grasp, carry to a side of the target drawn uniformly, move in.
  Play never brought basketball's ball in from above; with the probes basketball 60 -> 70/70 clean, and disassemble
  0 -> 69/70 (enough successes to learn its target: it was a data gap, not a plan gap). Line-up statistics now come
  only from approaches on the required side. 12 of 18 tasks pass the gate (table in section 1); held-out: 4 of 8 pass
  with no task-specific code (button-press, drawer-close, door-close, disassemble; basketball clean 70 but perturbed 88%).
- **2026-12-07 (night):** mechanics added to the generic pipeline, each learned from play (no task names in code):
  (a) **approach side** (`analyze_mw.learn_approach`, replaces 'from above'): moves toward the target with the object
  near it, binned by the side it came from; a side is required when it made progress >= 2x as often as other sides
  (two-proportion z >= 3). peg-insert-side +x (73% vs 24%), assembly +z (80% vs 30%), hand-insert +z (50% vs 22%),
  pick-place none (-y 91% vs 85%: only where pucks start). The program lines the object up on that side, then moves in
  (peg-insert-side: carried sideways it hit the box next to the hole). Stated as a fact (R7).
  (b) **per-axis distance scale** (`analyze_mw.fit_scale`): basketball's env distance counts z twice (pooled fit
  error 0.0006 vs 0.099 isotropic); the isotropic fit had put the target at z 0.57 instead of 0.30. Stated in the
  success line; `feedback_mw.tdist` uses it.
  (c) **push height window** (`contact.vp_window`, `feedback_mw.in_window`): a push starts only with the hand inside
  the learned height window (push 0.060-0.070 above the puck); a push already moving the object continues.
  (d) **contact-pose probes** (`mw_play.py --probe pose`, seeds 5000-5399, now a `mw_build.sh` step for every
  contact family): start offsets uniform in a box around the object in the object->target frame. Exploration alone
  found button-press's pose only by luck (a 24-move cell 0.16 in front of the button, 0/70); with the probes: 70/70.
  Strength probes now follow the learned object->target direction (any family, may be vertical).
  (f) **pooled target fit** (`analyze_mw.pooled_fit`): target = anchor + offset fitted over all play at once from
  the env distance; mirror solutions resolved toward the anchor, the goal key preferred unless clearly better. When
  the object stays in one plane, per-episode fits were wrong: door-close had x = goal + 0.997, z = goal - 2.5 (now
  goal + (0.10, 0.24, 0.20), error 0.0008, in the door's plane); stick-pull z 0.244 (now exactly goal_pos).
  (e) bench: an object that fell off its support (dropped > 0.02 below its start height) counts as knocked (hand-insert seeds 41,
  99: the puck fell where the open hand cannot reach).
  Bench on fixed layouts: peg-insert-side now passes (70/70, perturbed 21/21, noise 63 from 52); push 70 / 28 of 30
  (seeds 71, 95: an oblique start tips the puck, which rolls away; a stricter start rule fixed 71 but cut noise
  33 -> 16, so not kept); assembly 13/14 (seed 54: recovery from a bad grasp runs out of steps).
  Held-out so far: button-press 70/70 (after pose probes); drawer-close 70/70 check; reach-wall 60/70 (wall: no
  obstacle model, as predicted); basketball 60/70 after the scale fix (rebuild running); push-back 18/70 and door-close
  (no contact pose) rerunning with pose probes; disassemble 0/70 (15 successes in 400 episodes; success is 'lifted
  clear', which a point target does not express: plan gap); stick-pull building.
- **2026-12-07 (evening):** (1) layout fix: same seed = same layout everywhere (`mw_env.py`, used by
  bench / checks / eval / `optimize_meta.py` / `agent_meta.py` / `mw_play.py`). LLM runs before this saw random layouts per
  process (still valid samples, but conditions were not seed-matched). The qwen button-press-topdown mw2 facts run in
  progress started before the fix. (2) Held-out test of the family plans: one task per family the program was never
  tuned on, built with `mw_build.sh` and benched without changing the program: reach-wall, basketball (grasp), push-back,
  button-press (press), drawer-close (linear), door-close (rotate), disassemble (insert), stick-pull (tool).
- **2026-12-07 (later):** generic program fixed by learned mechanics; hand-insert and assembly now run on it (the
  task-specific programs are a record only; bench and check_consistency use the generic program for every task).
  New mechanics, each learned from play by `analyze_mw.py`, stated in the instruction (R7) and used by the plan:
  (1) **contact height cliff** (push): the coarse cell midpoint (hand 0.065 above the puck) sat on a cliff (0.060–0.065:
  98% moved, 0.070–0.075: 33%); the contact pose is now the best 5 mm sub-bin by object advance per hand advance
  (lower 95% bound), skipping sub-bins next to a cliff; cells < 100 moves keep the midpoint. Push 0.02/0.065 →
  0.0275/0.0625 behind/above: clean 59–66 → 70, perturbed 20/29 → 28/28, steps 15.6 → 13.1. Drawer-open 0.04 →
  0.0325 above the handle (a first version scored plain success rate and picked 0.0475, where the hand rests on the
  handle and drags it: 0/70; scoring by advance fixed it). (2) **rim** (hand-insert): a downward move got the puck in
  83% within 0.06 of the target in x, y vs 25% farther → line up over the target first. (3) **release**
  (hand-insert): 0.05–0.06 above the target, opening the gripper got the puck in 75% vs 10% kept closed (the
  fingers cannot follow it into the hole) → open there. (4) **approach from above** (assembly, hand-insert): one step
  before success the object was 0.087 / 0.06 above the target → lift to the learned line-up height (0.13 / 0.09
  above), line up, then go down (assembly 3/70 → 70/70: carried low, the wrench hit the peg). Pick-place (comes up
  to a goal in the air) and peg-insert-side (sideways) learn none of these and are unchanged. (5) The table height
  is measured away from the target (hand-insert: 0.088; within 0.08 of the hole the hand went to 0.037, a separate
  fact); R1 uses the same definition. Assembly's target needed successes: random play gets ~0.4% (13 in 3,200
  episodes, scattered); `analyze_mw` now also reads `play_data/<env>/` (older play, 274 successes) → wrench point at
  peg x +0.122, y +0.002 (spread 0.007 / 0.011); success radius from a learned target = 95th percentile of success
  distances (was the max: 0.255 → 0.088). Recovery: a held object that does not move for 3 place steps is let go
  and re-grasped; an open hand that stops above the learned closing height closes there. New play: assembly
  explore 7000–8199, near-success 8200–9399; hand-insert / assembly `mw_build.sh` (explore 1000–1399, rounds
  3000–3199 / 4000–4199). Checks: check_consistency ALL CONSISTENT (10 tasks), check_levels no problems. Bench: 8/10
  pass (table in §1); still failing: assembly perturbed 14/16, peg-insert-side clean 67/70.
- **2026-12-07:** reliability gate (`bench_programs.py`, table in §1) before any further LLM runs; all Gemini runs
  stay paused until the programs pass. Generic-program mechanics fixes: grasp approach rises, moves over, then comes
  down (a low sideways approach swept the object up to 0.7 m away); grasp closes only below the height learned from
  play (`close_max_start_dz`); numbers in scientific notation parsed. Decision: hand-insert (grasp) and assembly
  (insert) move onto `feedback_mw.py`; `mw_build.sh hand-insert` / `assembly` started (play seeds ≥ 1000).
- **2026-12-06 22:30:** contact-family fixes after drawer-open facts kept failing (version names unchanged per the user;
  contact-family runs go out as `mw4`; reach stays `mw2`, text identical). Findings from the failed Gemini episodes: (1)
  mw3 facts let Gemini compute the contact point exactly, but (2) it then pulled from 0.03 short: going straight at the
  handle at its height the hand is stopped in front of it, and in simulation no pull size moves the drawer from there,
  while from the program's above-then-down approach every pull size works. Changes (all contact families: press,
  linear, rotate, push, tool): `analyze_mw.learn_contact_tolerance` → instruction states how often a move toward the
  target moved the object with the hand within 0.02 / 0.02–0.04 / 0.04–0.08 of the contact point (drawer-open
  95/65/61%); `learn_strength` generalised to every contact family (object→target direction, hand or held tool,
  closest offset band 0–0.03, cells ≥ 10) and the strength fact is stated for all of them (push's separate tolerance
  clause removed); new Note when the hand was sent somewhere, moved < 0.01 and stopped short ("…something is in the
  way there"); program fix `stalled()`: two push/slide steps without the object moving → not in contact, rise and
  come down onto the point (from Gemini's blocked start the program now succeeds 5/5 in 15–16 steps; before, the
  drawer never moved). `check_consistency.py` R6 checks the tolerance and strength facts. Checks (no noise / noise
  0.02, seeds 31–100): drawer-open 70 / 64, button-press-topdown 70 / 69, door-open 70 / 33, push 59 / 30, stick-push
  70 / 61; check_levels no problems on all five; check_consistency ALL CONSISTENT; reach, pick-place,
  peg-insert-side texts identical to before. Push no-noise dropped to 59 (was 64–69) — the stall rule may cost
  push steps; to look at. Partial mw3 / mw4 runs (drawer-open 3 + 4, button-press 1, door-open 0) were on texts now
  superseded and are kept as a record. Gemini lanes A and B paused; qwen continues (hand-insert v5).
- **2026-12-06 21:10:** contact-family facts fixed (`feedback_mw.py` → **mw3**). Gemini drawer-open mw2 facts was 0/30:
  every episode used all 30 steps; the state line said only "the hand is 0.15 from the contact point (just above it)",
  a distance with no definition, so the contact point could not be found and Gemini moved the hand to the drawer's
  target point instead. Now the position line defines the contact point relative to the object key, as R2 already
  required for target points, e.g. "The hand is 0.14 sideways from the contact point (over drwr_pos, 0.04 above it)
  and +0.06 from it in z" (same 'sideways + z' form as the other stages). `check_consistency.py` R2 now also flags an
  undefined 'contact point'. Checks: check_levels no problems (drawer-open, button-press-topdown, door-open, push,
  stick-push); check_consistency ALL CONSISTENT; on identical states, reach, pick-place and peg-insert-side texts and
  all instructions are unchanged; only position-stage lines of the contact families (press, linear, rotate, push,
  tool) changed; the plan is unchanged (text only). Version names: contact-family tasks run as mw3; reach stays mw2 (its text is identical).
  Because direction/action contain the facts lines, drawer-open's mw2 direction/action (30/30, 30/30) are not the
  same text as mw3; on the user's instruction only drawer-open facts is rerun now. Queues: lane A
  (`queue3.sh`, a 4th field limits the levels) = drawer-open mw3 facts, then button-press-topdown and stick-push mw3;
  lane B = door-open and push mw3; qwen's contact tasks switched to mw3. The 2 button-press-topdown mw2 facts runs
  (both failed at 30 steps) are kept as a record.
- **2026-12-06 17:40:** push strength learned from new play. `mw_play.py --probe strength`: 400 probe episodes
  (seeds 6000–6399, `play_mw/llf-metaworld-push-v2/play_strength.jsonl`). `analyze_mw.learn_strength` (push family):
  per (hand offset from the contact pose, how far past the contact point the hand is sent) the puck's advance and
  whether contact is kept; each push size scored by expected advance over 20 steps (lost contact = 2 steps to
  reposition). Result: the program pushed too gently (hand sent ~0.06 past → ~0.015/step); best is ~0.11 past
  (~0.045/step); 0.14 past loses contact (kept 28% vs 67%); pushes work up to ~0.06 off the pose (old start gate 0.025
  was tighter than the noise, so the hand dithered). The contact pose is learned without the probe episodes (they are
  centred on it and biased the pose table). `feedback_mw.py`, push family only: start the push within the learned
  tolerance, push by the learned best size (smaller when a smaller push covers the remaining distance), and the
  instruction states the strength fact; `strength.best_cmd` is required knowledge for the push family; `mw_build.sh`
  runs the probes for push-family tasks. Checks: push 65–69/70 no noise (was 47), 28–33/70 noise 0.02 (was 7); repeat
  runs of identical code vary (env not reproducible across processes, like reach). Tried and reverted: direct low
  repositioning (25/70). Other families untouched: on identical states in one process, the 7 other representatives'
  instructions and all 3,100+ step texts are identical to the pre-change program; check_levels push: no problems;
  check_consistency: ALL CONSISTENT. Push queued as `mw2` (Gemini lane A, qwen). The coast fact (56%) is an average of
  two behaviours: a free puck often keeps gliding (~95%/step) or stops at once; left as learned.
- **2026-12-06 15:52:** push / door-open diagnosed: under noise both lost contact ~2.2 times per
  episode and spent ~80% of steps re-positioning. Play shows the object keeps moving on its own (no contact: puck next
  step = 0.57 x last step, door 0.17 x) and the door moves on a circle (hinge 0.48 -x / 0.11 +y of door_pos at reset,
  radius 0.39, fit error 0.4 mm). `analyze_mw.py` learns `coast` (push, rotate) and `hinge` (rotate); `feedback_mw.py`
  states both as task facts and gives the rotate family its own plan (`decide_moving`: predict the coast while
  positioning, no lift unless the path hits the door, gentler pushes near the target). door-open 70/70, noise 39/70
  (was 12/70); queued. Push: every plan variant tried did worse than the common contact plan, so push keeps it (plus
  the coast fact): 47/70, noise 7/70; still held back. Other families unchanged: texts of pick-place, button-press-
  topdown, drawer-open, peg-insert-side, stick-push byte-identical before/after; reach's instruction identical (its
  step texts vary run to run: the reach env is not reproducible from the seed). `check_consistency.py`: all consistent.
- **2026-12-06 15:03:** Levels made consistent across ALL programs. One rule list, enforced by the new
  `check_consistency.py` (all 11 program/task pairs pass): R1 the table height is the lowest hand height in play (the generic
  program had said 0.14–0.25 for reach, drawer-open, door-open, button-press-topdown: fixtures/slow moves, now ~0.05 and a
  'stopped above the table' note); R2 step lines name the target by observation keys or restate its learned definition;
  R3 hold/miss gripper readings only if they differ; R4 hold rate by carry height where the carry table shows ≥ 10 points;
  R5 held-at-success for grasp/insert. New versions: hand-insert v5, assembly v3, generic program `mw2` (all plans
  unchanged; checks re-run). The `mw1` runs (reach both models, drawer-open qwen facts/direction, Gemini facts 7/30) used
  the old text and stay as a record. Queues restarted as `queue2.sh` with 10 keys: Gemini lane A = mw2 reach,
  drawer-open, button-press-topdown, stick-push; lane B = assembly v3, hand-insert v5; qwen = assembly v3, hand-insert v5,
  then the mw2 tasks. push and door-open still held back.
- **2026-12-06 14:32:** Assembly `facts` was not consistent with hand-insert v4 `facts`: hand-insert's
  step lines name the target by an observation key (`goal_pos`) and its instruction says where the hand can go (table /
  hole); assembly's said only "the placement point" (defined once in the instruction) and only the floor height. Added
  `feedback_assembly_v3.py` with both facts (placement point = 0.12 on the +x side of peg_pos in every carry/place line;
  hold rate 96% at hand z ≥ 0.16 vs 79% below, from the carry table). Plan unchanged (70/70, 6.6 steps, same as v2).
- **2026-12-06 02:21:** Representative builds finished. Contact model in `analyze_mw.py` is now a
  success-rate table over the hand's pose relative to the object (failed pushes counted); the target fallback picks the
  point whose success positions are most consistent (fixed door-open, which had learned a hand target). `feedback_mw.py`
  describes the contact point in world directions ("just above it", "on its -y side") and pushes by aiming one learned
  object step ahead. Checks: see the representatives table. Gemini reach grid done: 30/30 at every level (original
  30/30, 3.0 steps). Queued drawer-open, button-press-topdown, stick-push (Gemini lane A, qwen); push and door-open
  held back until they are reliable under noise.
- **2026-12-06 01:42:** Strict grid complete for both models. qwen: hand-insert action 30/30 (6.5 steps),
  direction 11/30 (10.8), facts 6/30; assembly action 30/30 (6.5), direction 22/30 (7.0), facts 0/30. At `direction`
  qwen applied the relative move to hand_pos correctly in only 9% (hand-insert) / 4% (assembly) of steps vs 80% for
  Gemini; it repeated its previous action in 28% / 50% of steps, and in assembly 37% had x, y right but z wrong.
  Pick-place Gemini original 17/30 (7.7). Gemini now runs 2 lanes with separate keys (9 keys: 5 + 4); lane A started
  reach (`runs_reach_mw1_<level>_<model>`), lane B waits for the representative builds; qwen continues with pick-place,
  then the representatives.
- **2026-12-06 01:14:** Started the all-Meta-World extension: `mw_tasks.py` (keys + family for all 50 tasks,
  from a probe of one reset observation each), `mw_play.py`, `analyze_mw.py`, `feedback_mw.py`, `mw_build.sh`,
  `check_levels.py`; `eval_feedback_oracle.py --no_expert`. Generic pipeline writes `play_mw/` and `knowledge_mw/`, so
  the task-specific `play_data/` and `knowledge/` (used by the running grid) are untouched. Test on 40 play episodes:
  following the program gives reach 20/20, button-press-topdown 20/20, drawer-open 20/20, push 16/20 (seeds 31–50).
  Building the 8 representatives (reach, pick-place, push, button-press-topdown, drawer-open, door-open,
  peg-insert-side, stick-push).
- **2026-12-06 00:30:** Pick-place Gemini: `facts` 30/30 (4.7 steps), `direction` 29/30 (4.3), `action` 30/30 (3.9);
  `original` running (4/5 so far). The newest key hit its daily quota; the queue moved to the next key.
- **2026-12-06 00:22:** Pushed branch `waitingweng/initial` to github.com/WilliamLi0623/CommE5069-Team19 (2 signed
  commits, both Verified on GitHub; `main` untouched). Code in `scripts/learned-feedback/`, summary in
  `results/learned-feedback/`. Signing key `~/.ssh/id_ed25519_signing` is set only in that clone's git config.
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
