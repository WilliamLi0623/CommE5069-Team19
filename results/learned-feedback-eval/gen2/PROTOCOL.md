# Gen-2 and the fresh-layout retest: protocol

Written on 2026-12-11 before any of the runs below started. Results go in `README.md` in this folder.

## What is being tested

1. **Gen-2.** Gen-1 states each signed gap as `<mover> is <mover - reference> from <reference>`
   ("The hand is +0.07 in x ... from stick_pos"). The sign is the opposite of the way the mover has to go.
   On stick-push (facts, seeds 101-130) Qwen3.5-9B went from 19/30 under Gen-0 to 8/30 under Gen-1, and its
   first move reached the stick in 4/30 episodes instead of 18/30. Gen-2 states the same gap from the mover's
   side, `<reference> is <reference - mover> from <mover>` ("stick_pos is -0.07 in x ... from hand_pos").
   Nothing else in the text changes, and the planner is untouched.
2. **Gen-0 vs Gen-1 vs Gen-2 on layouts none of them was developed on.** The Gen-1 redesign was derived from
   failures on seeds 101-130 and was then evaluated on the same seeds.

## Why "new seeds" is not enough

`reset(seed)` picks one of 50 fixed layouts per task, and the pick depends on the seed alone
(`fresh_layout_seeds.py`). Seeds 101-130 cover 18 distinct layouts. Of seeds 201-230, 15 select a layout that
seeds 101-130 already used. The retest therefore uses the 32 seeds from 201 upward that each select a different
one of the 32 layouts never used by seeds 101-130:

`201 202 204 205 206 209 218 219 222 223 233 235 237 238 239 247 248 251 253 256 257 258 267 270 282 283 300 307 311 326 355 360`

## Programs

| Name | File | sha256 (first 12) |
|---|---|---|
| Gen-0 | `feedback_mw.py` (branch `waitingweng/initial`, as on the cluster) | `88c72993b4fc` |
| Gen-1 | `feedback_mw_gen1.py` | `5356fb6a3d51` |
| Gen-2 candidate a | `feedback_mw_gen2a.py`: new direction on the approach line only | `1b41d418ffac` |
| Gen-2 candidate b | `feedback_mw_gen2b.py`: new direction on every signed state line | `9e05274aabc2` |

`replay_feedback.py` replays the 540 recorded Gen-1 episodes (11,840 steps) through each candidate: the text differs
from Gen-1 on the state line only, and the signed triple is Gen-1's negated. Candidate a is byte-identical to Gen-1
on the five tasks that have no approach stage.

## Checks done before the GPU runs (no GPU; Slurm job 8388)

- `replay_feedback.py --expect approach|all`: both candidates pass on the 540 recorded Gen-1 episodes.
- `fresh_layout_seeds.py --verify` on the nine tasks: development seeds with the same predicted layout start
  identically, and no fresh seed shares a start observation with a development seed. Seven tasks show 32 distinct
  start observations for the 32 fresh seeds; drawer-open and drawer-close show 30.
- Following its own suggested action (no LLM), each of the four programs solves 32/32 fresh seeds on each task.

## Runs

All runs: facts level, `enable_thinking=false`, temperature 0, 30 steps, `run_vllm_eval.sbatch`, one GPU each.
Models: `Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it`. Tasks (the nine Gen-1 was run on): reach, hand-insert,
assembly, push, button-press-topdown, drawer-open, door-open, stick-push, drawer-close.

**Development seeds 101-130** (choose the Gen-2 candidate; these seeds stay development data)

| Run | Program | Tasks | Episodes per model |
|---|---|---|---|
| D-b | candidate b | all nine | 270 |
| D-a | candidate a | hand-insert, assembly, push, stick-push (the tasks with an approach stage) | 120 |

**Fresh-layout seeds** (the retest; 32 episodes per task, 288 per model and program)

| Run | Program |
|---|---|
| F-0 | Gen-0 |
| F-1 | Gen-1 |
| F-2 | Gen-2, the candidate chosen below; submitted only if it passes the gate |

## Rules fixed in advance

- **Choosing Gen-2.** Score each candidate by its successes on the development seeds over the nine tasks and both
  models (540 episodes). For candidate a, the five tasks without an approach stage take Gen-1's recorded counts,
  because its text there is identical. The higher score is Gen-2. If the scores differ by 5 episodes or fewer,
  candidate b is Gen-2, because it uses one direction on every line.
- **Gate for the fresh seeds.** Gen-2 is run on the fresh seeds only if, on the development seeds, Qwen3.5-9B
  stick-push is at least 15/30 (Gen-0 19, Gen-1 8) and the 540-episode score is at least Gen-1's 210. If the gate
  fails, F-2 is not run and Gen-0 vs Gen-1 is reported alone.
- **No further edits.** After F-0 and F-1 start, no program is changed on the basis of fresh-seed results. Any
  later version needs layouts outside both seed sets.
- **Analysis.** Per model, the 288 episodes are paired by task and seed. Reported: successes per program and task,
  and an exact two-sided McNemar test for Gen-1 vs Gen-0, Gen-2 vs Gen-1 and Gen-2 vs Gen-0, with no correction
  for the number of tests. The two models are not pooled.
- **Reading the result.** The fresh-seed numbers answer whether the Gen-1 and Gen-2 text changes help on unseen
  layouts of the same nine tasks. They say nothing about unseen tasks: every task here has its own learned
  knowledge file.
