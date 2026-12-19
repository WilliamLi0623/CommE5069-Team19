# Learned-dynamics feedback programs (waitingweng)

Feedback programs for LLF-Bench Meta-World tasks whose knowledge of the env is learned from scripted play only:
one generic program for all 50 tasks (`feedback_mw.py`), and the earlier task-specific programs (hand-insert,
assembly, pick-place). A program never reads the scripted expert, `observation['feedback']`,
`observation['instruction']` or constants from the env source. Results: [results/learned-feedback](../../results/learned-feedback/README.md).
`PROJECT_STATUS.md` in this folder is the detailed log (tables, change log); file names there refer to this folder.

## Setup

- LLF-Bench at commit `fce2e11` (https://github.com/microsoft/LLF-Bench) with `patches/llf-bench-local.diff`
  applied (see `patches/README.txt`), installed with `pip install -e`.
- Tested with Python 3.10 (the LLF-Bench/Meta-World env); not tested on 3.11 yet.
- Gemini: set `GEMINI_API_KEY` in the environment. Open models: Ollama at `localhost:11434`.
- Run every command from this folder: scripts find `knowledge/` and each other relative to it.

## Generic program (all 50 Meta-World tasks)

`feedback_mw.py` is the entry point; its code is in `mw_feedback/` (knowledge, state, target, hold, contact, route,
plan, text). One plan per task family (reach, grasp, insert, push, press, linear, rotate, tool), with the values
for each task learned from play into `knowledge_mw/<env>.json`.

```bash
bash mw_build.sh <task>                 # play (mw_play.py, seeds >= 1000) -> analyze_mw.py -> knowledge_mw/
python bench_programs.py <task> ...     # no LLM: clean / perturbed / noise on seeds 1-100
BENCH_SEEDS=101-130 python bench_programs.py <task> ...   # the same on evaluation seeds (check only)
python check_frozen.py                  # has the feedback text changed since a task's LLM runs started?
```

Bench without an LLM (gate: clean >= 99%, perturbed >= 90% of undisturbed episodes): **40/50 tasks pass** on
seeds 1-100 (`mw_results/bench_all_startpose_sticky.txt`), 38/50 on seeds 101-130
(`mw_results/bench_all_seeds101-130.txt`). The failures and their causes are in `PROJECT_STATUS.md`.
`mw_env.py` patches a bug in Meta-World's handle-pull expert that crashed every step of that task.

## Pipeline (task-specific programs)

```bash
# 1. play without expert or env feedback (seeds >= 1000; evaluation uses 1-100)
python collect_play.py --env_name llf-metaworld-pick-place-v2 --episodes 1000 --seed_start 1000 --tag explore
# 2. learn dynamics -> knowledge/<env>.json and a readable _report.txt
python analyze_pick_place.py            # analyze_play.py (hand-insert), analyze_assembly.py (assembly)
# 3. program-guided play rounds with noise, then re-run step 2
python collect_play.py --env_name llf-metaworld-pick-place-v2 --program feedback_pick_place_v1.py \
    --noise 0.02 --episodes 400 --seed_start 3000 --tag v1_round1
# 4. check the program without an LLM (follows its own suggested action)
python eval_feedback_oracle.py --program feedback_pick_place_v1.py --env_name llf-metaworld-pick-place-v2 --seeds 31-100
# 5. LLM runs: one condition = one level (facts | direction | action) or the env's original feedback
python optimize_meta.py --env_names pick-place --n_runs 30 --no_display --backend gemini \
    --feedback_program feedback_pick_place_v1.py --fb_level facts --instruction program \
    --runs_root runs_pick-place_v1_facts_gemini-3.5-flash-lite
# 6. the full grid (original, action, direction, facts; seeds 101-130) for a list of tasks, one condition at a time;
#    finished episodes are skipped, so it can be stopped and re-launched. Gemini keys come from GEMINI_KEYS.
GEMINI_KEYS=... ./llm_queue.sh gemini reach push pick-place      # or: THINK=off ./llm_queue.sh qwen3.5:9b reach
```

LLM results (success counts per task, model and condition) are in the tables of `PROJECT_STATUS.md`.

`play_data/`, `play_mw/` and `runs_*` are not in git (raw logs). Each run folder holds `meta.json` (model, level, program
hash) and `steps.jsonl` per seed.

## Feedback levels (same rule in every program)

- `facts`: stage and its goal in words, the current state, what happened, and what past play showed. No commands
  and no number that gives a target or a move.
- `direction`: facts + `Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper`.
- `action`: direction + `Suggested next action: [x, y, z, g]`.

Each level is exactly the level below plus that one line.

## Task-specific programs (earlier)

| Task | Program | Knowledge from |
|---|---|---|
| hand-insert | `feedback_hand_insert_v4.py`, `_v5.py` | 1,200 play episodes |
| assembly | `feedback_assembly_v2.py`, `_v3.py` | 1,800 play episodes |
| pick-place | `feedback_pick_place_v1.py` | 1,800 play episodes |

`feedback_hand_insert_v3.py` and `feedback_assembly_v1.py` are the earlier versions; their levels are not strict
(assembly v1 gave the placement coordinates at every level).

## Not done yet

- Runs are driven by command-line arguments, not config files, and do not log the git commit hash (they log the
  feedback program's hash).
