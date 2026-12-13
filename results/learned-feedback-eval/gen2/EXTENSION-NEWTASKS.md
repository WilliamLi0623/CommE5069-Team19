# Extension 2: Gen-0 against Gen-1 on 27 Meta-World tasks outside the twelve evaluated so far

Written on 2026-12-12 (Taipei), before any run below was submitted. The commit that adds this file is the
`CODE_COMMIT` recorded in every job of this extension. This file does not change `PROTOCOL.md`, its Amendment 1, or
`EXTENSION-MODELS.md`; "A4", "A5" and "A7" below are the items of Amendment 1 of `PROTOCOL.md`. Results will go into
a separate file in this folder.

No success count of any run on these tasks existed when this file was written, and none was read. The only runs
read for the design of this extension are the published nine-task records (`README.md` in this folder), which are
used to test the analysis script and nothing else.

## Question

Q1: for each of the two models, does the Gen-1 facts text change the number of solved episodes relative to the
Gen-0 facts text on Meta-World tasks that are in no earlier LLM evaluation reported in this repository and whose
runs were not used when the Gen-1 text was designed, on 20 start layouts per task?

This registration holds Q1 only. No third program is part of it. A further program version may be added only by an
amendment to this file that is committed before any success count of this extension is read.

## Relation to earlier work

- The Gen-1 text was designed from the failure analysis of the twelve evaluated tasks on seeds 101-130
  (`../FAILURE-ANALYSIS.md`). No run of a bed task was used for it. The bed tasks are still not independent of that
  design: every bed task belongs to a plan family (push, press, linear, rotate, or one of the families without a
  position stage) that has a task among the twelve, and the Gen-1 text is written for the plan of its family. So the
  bed is described as "tasks outside the twelve evaluated", never as "tasks unrelated to the design of Gen-1".
- The bed tasks are in no LLM evaluation reported in this repository. That is not the same as "never run with an
  LLM": `mw_results/frozen` at `f3e39d1` holds feedback snapshots for 13 bed tasks, and that tree saves a snapshot
  when LLM runs of a task start. So the author of the generic program may have run Gen-0 with an LLM on those tasks
  while developing it. No such run is used here, none is in the result notes, and none involved Gen-1.
- All 50 Meta-World tasks were benchmarked without an LLM on seeds 1-100 while the planner and the per-task
  knowledge files were developed. Both programs share the planner and the knowledge files, so this bears first on
  the absolute success rates of both; these runs do not test whether it also changes the difference between the
  texts (as in the limits of `README.md`). Bed membership uses the no-LLM check on seeds 101-130 (below).
- Of the 20 bed layouts, 9 are development layouts (selected by seeds 101-130, the seeds the nine tasks were
  developed and first run on) and 11 are among the 32 fresh layouts of the nine-task retest. This does not matter
  for the claim, because no run of a bed task was used to design the Gen-1 text; it is stated so that the reader
  can see it.
- The rule of `PROTOCOL.md` ("any later version needs layouts outside both seed sets") is not touched: no program
  changes in this extension. Gen-0 and Gen-1 are the programs of the earlier runs.

## What is held fixed

- **Programs.** Gen-0 `feedback_mw.py` (sha256 first 12: `88c72993b4fc`; on commit `f3e39d1`, not on `main`) and
  Gen-1 `feedback_mw_gen1.py` (`5356fb6a3d51`). The planner, the knowledge files and the instruction text are the
  same in both.
- **Evaluator.** `run_vllm_eval.sbatch` (`ba2e4daae4c8`) and `run_vllm_meta.py` (`098bf0e319d6`), unchanged. The
  action parser is unchanged. The job script of `submit_newtasks_jobs.sh` refuses to submit if either hash differs.
- **Settings.** Facts level, at most 30 steps, temperature 0, `max_tokens` 256, the `vllm serve` arguments of the
  job script, vLLM 0.34.0, thinking off through `TEMPLATE_KWARGS='{"enable_thinking":false}'`, one run per program,
  one GPU per job.
- **Models.** Qwen3.5-9B (`Qwen/Qwen3.5-9B`, tag `qwen3.5-9b`) and Gemma-4-E4B-it (`google/gemma-4-E4B-it`, tag
  `gemma-4-e4b`). No model is added after any result has been read.
- **Node.** Both programs of one model run on the same node: Qwen3.5-9B on `gpu-8-vm`, Gemma-4-E4B-it on
  `gpu-1-vm`. The node of every job is recorded from the Slurm accounting. The two nodes are not assumed to give
  identical numerics; no comparison is made between runs on different nodes.
- **Run roots.** `runs_newtasks/<tag>-gen0` and `runs_newtasks/<tag>-gen1`, which did not exist when this file was
  written; the submit script refuses a root that already holds episodes. Nothing is written under `runs/` or `runs_fresh32/`.

## Test bed

Start from the 50 Meta-World tasks. Remove (a) the 12 tasks already evaluated with these programs: reach,
hand-insert, assembly, push, button-press-topdown, drawer-open, door-open, stick-push, box-close, drawer-close,
door-unlock, hammer; (b) pick-place, which had an earlier LLM run; (c) every task whose row in
`scripts/learned-feedback/mw_results/bench_all_seeds101-130.txt` at commit `f3e39d1` (Gen-0 following its own
suggested action, no LLM) is FAIL and that is not already removed: pick-place-wall, basketball, push-wall, soccer,
coffee-pull, lever-pull, peg-unplug-side, disassemble, stick-pull. Box-close, door-unlock and hammer are FAIL in
that file as well and are removed under (a). The 12 tasks of (a) are the two 8-task suites of
`results/learned-feedback-eval/README.md` section 1 (Gen-0 only, seeds 101-130) and the nine-task runs of Gen-0 and
Gen-1; pick-place is from `PROJECT_STATUS.md` at `f3e39d1`, which reports LLM runs of it. The result notes of this
repository hold no LLM run of any other task with these programs. `mw_results/frozen` at `f3e39d1` holds snapshots
for 13 bed tasks (reach-wall, peg-insert-side, push-back, button-press-topdown-wall, button-press-wall,
button-press, coffee-button, handle-press-side, handle-press, handle-pull-side, window-open, window-close,
door-close); `check_frozen.py` saves a snapshot when LLM runs of a task start (see "Relation to earlier work"). In
the tables these 13 tasks are marked, so that the reader can see whether a result depends on them.

The bed has 28 tasks. It was derived from the file by
`python newtasks_bed.py --verify-bench <file>`, which agrees with the list below. The family of every task was read
from `mw_tasks.py` at `f3e39d1` and agrees with the plan group.

| Plan | Family in `mw_tasks.py` | Tasks |
|---|---|---|
| no position stage (5) | reach, grasp, insert | reach-wall+, bin-picking\*, shelf-place, pick-out-of-hole\*, peg-insert-side+ |
| push plan (8) | push | push-back+, sweep, sweep-into, plate-slide\*, plate-slide-back\*, plate-slide-side\*, plate-slide-back-side\*, coffee-push\* |
| press plan (6) | press | button-press+, button-press-topdown-wall+, button-press-wall+, coffee-button+, handle-press\*+, handle-press-side\*+ |
| linear plan (4) | linear | window-open+, window-close+, handle-pull, handle-pull-side\*+ |
| rotate plan (5) | rotate | door-close+, door-lock, faucet-open, faucet-close, dial-turn\* |

\* = fails the gate of `bench_all_seeds1-100.txt` (see below). + = has a snapshot in `mw_results/frozen` at `f3e39d1`
(13 tasks; see "Relation to earlier work").

The bed contains no task of the tool plan (stick-push is the tool task of the earlier runs). Bed membership rests on
the no-LLM check on seeds 101-130 at `f3e39d1`. 11 of the 28 bed tasks fail the gate in
`mw_results/bench_all_seeds1-100.txt` (the benchmark on the tuning seeds): bin-picking, pick-out-of-hole,
plate-slide, plate-slide-back, plate-slide-side, plate-slide-back-side, coffee-push, handle-press, handle-press-side,
handle-pull-side, dial-turn. The gate change of 2026-12-09 in `bench_programs.py` concerns the perturbed threshold
only (0.95 to 0.90); the clean gate (99), which is the one the bed uses, is unchanged. In the tables by plan group
below these 11 tasks are marked with an asterisk, so that the reader can see how much any result depends on them or on
one group. Within a group the tasks are variants of one another.

`scripts/learned-feedback-eval/newtasks_bed.py` holds the list (`BED_TASKS`, grouped by plan) and the seeds; the
submit script and `summarize_newtasks.py` take them from the same values.

## Layouts and seeds

20 seeds per task, one seed per distinct start layout: `401 403 404 405 406 407 408 409 410 411 412 413 414 415 416
417 418 419 420 421`. Seed 402 selects the same layout as seed 401 and is not used. The layout of a seed is the rule
of `fresh_layout_seeds.py` (`layout_index`; the layout depends on the seed alone and is the same for every task).
The seeds of the nine-task fresh retest (201-360) are not used again.

| Seed | Layout | Class |
|---|---|---|
| 401 | 31 | fresh |
| 403 | 15 | development |
| 404 | 5 | development |
| 405 | 2 | development |
| 406 | 26 | fresh |
| 407 | 42 | fresh |
| 408 | 45 | development |
| 409 | 33 | development |
| 410 | 9 | development |
| 411 | 13 | development |
| 412 | 18 | development |
| 413 | 48 | fresh |
| 414 | 27 | fresh |
| 415 | 49 | fresh |
| 416 | 16 | fresh |
| 417 | 38 | fresh |
| 418 | 20 | fresh |
| 419 | 39 | fresh |
| 420 | 1 | development |
| 421 | 41 | fresh |

"Development" means a layout that seeds 101-130 select (18 layouts); "fresh" means one of the 32 fresh layouts of the
nine-task retest. The two sets cover all 50 layouts, so every layout of a new seed is in one of them: 9 of the 20 are
development layouts and 11 are fresh layouts for the nine old tasks. 28 tasks x 20 seeds = 560 episodes per run
before the readiness check; 540 after it (below).

## Readiness check (blocking, no GPU)

Before any GPU job: for Gen-0 and Gen-1, every bed task and the 20 bed seeds, the planner follows its own suggested
action (`bench_programs.run((task, "clean"), seeds)`, the mode of the no-LLM benchmark). At every step the facts,
direction and action texts are rendered and the level invariants of `check_levels.py` are checked (no coordinate
pair in facts and direction, no command word in facts, direction = facts + `Next:` line, action = direction +
`Suggested next action` line). The job is `newtasks_readiness.sbatch`, which runs `newtasks_readiness.py` on a CPU
node.

A task is removed from the bed for all arms, before any GPU job, if under either program any exception or any
invariant break occurs, or if the planner solves fewer than 18 of the 20 bed seeds. The planner is shared by the two
programs, so the solved counts are the same for both; the script prints a note if they are not. Removed tasks are
named here, with the reason, before the commit that the jobs cite. If fewer than 20 tasks remain, the extension is
reported descriptively with no tests. Tasks are removed for readiness reasons only; no success count of an LLM run
enters this decision, and none exists.

**Result of the readiness check** (Slurm job `8414`, 2026-12-12, no GPU, 2 minutes 16 seconds; program hashes as
above; `bench_programs.py` `1f472ba7b1e6`, `check_levels.py` `d41a8642306a`, `mw_env.py` `f7477fd3bf02`,
`mw_tasks.py` `11a2c8f34839`; the invariants were checked in the same process, step by step):

- 27 tasks stay. For each of them, under both programs: no exception, no invariant break, and the planner solves 20
  of 20 seeds, except pick-out-of-hole with 19 of 20 (seed 417 fails). The solved counts are the same under the two
  programs for every task.
- **dial-turn is removed** from the bed for all arms: under both programs the direction text is not the facts text
  plus the `Next:` line (20 times in 147 steps) and the action text is not the direction text plus the
  `Suggested next action` line (7 times). The planner solves it 20 of 20, so the removal is for the invariant break
  only.

The bed of this extension is therefore these 27 tasks (the STAY list), in this order:
`reach-wall+bin-picking+shelf-place+pick-out-of-hole+peg-insert-side+push-back+sweep+sweep-into+plate-slide+plate-slide-back+plate-slide-side+plate-slide-back-side+coffee-push+button-press+button-press-topdown-wall+button-press-wall+coffee-button+handle-press+handle-press-side+window-open+window-close+handle-pull+handle-pull-side+door-close+door-lock+faucet-open+faucet-close`.
27 tasks x 20 seeds = 540 episodes per run. Wherever this file says "28 bed tasks" for a run or a test, the 27 tasks
of the STAY list are meant; the 28 tasks are the list before the check.

## Tests and multiplicity

Per model, the episodes of Gen-1 and Gen-0 are paired by (task, seed). The two models are never pooled.

- **T1, task level (primary).** For each bed task t, d_t = successes under Gen-1 minus successes under Gen-0 over
  the 20 seeds. The test is the exact two-sided sign-flip test over the d_t of the tasks: the probability, over all
  sign assignments, of a sum of at least the observed absolute sum. Tasks with d_t = 0 carry no weight.
- **T2, layout level.** For each seed (one per layout), the number of bed tasks solved under Gen-1 minus under
  Gen-0; the exact two-sided sign-flip test over the 20 seeds.
- **T3, episode level.** The exact two-sided McNemar test over all (task, seed) pairs, computed by `mcnemar` of
  `summarize_gen2.py` (`02238a9749c8`, unchanged).
- **Family.** The models whose two arms are both finished under "Stop rules", determined from the Slurm state and
  the run roots only. Before the first run of `summarize_newtasks.py` that reads a success count, the list of models
  in `--models` is written into the results file and into the message of the commit that fixes it. A run with another
  list is not used or reported, and the success counts of a model outside the list are not read. Holm over the models, separately for
  T1 and for T2. T3 is reported raw. The family is a new choice for this extension, not part of A4. In a family of
  one the Holm values equal the raw values, and the results file says so. No correction is applied across this
  extension and the other extensions, and every line's results are reported.
- **Floor rule, stated first.** Per model, the number of bed tasks with any success under either program is reported.
  If fewer than 6 tasks have d_t different from 0, the tests are listed without a reading.
- **Established.** A difference is established for a model when T1 and T2 are below 0.05 raw and after Holm, T3 is
  below 0.05, and the three have the same direction. In every other case the sentence is "not established"; when no
  test is below 0.05 raw, it is "no difference shown". T3 can veto an established sentence; it cannot support one
  alone.
- **Sentences.** Exactly one per model, the first that applies, in this order: (1) fewer than two finished arms
  ("not tested (unfinished)"); (2) fewer than 20 bed tasks after the readiness check ("descriptive only"); (3) fewer
  than 6 tasks with d_t different from 0, or an invalid-reply share above 5% for either arm ("floor rule or invalid
  replies: tests listed without a reading"); (4) established: "On these N tasks (the readiness-removed ones named),
  Gen-1 solved X of M episodes against Y for Gen-0 (T1, T2, T3 and the Holm values); the Gen-1 text solved more|fewer.
  This says nothing about other tasks."; (5) no test below 0.05 raw: "no difference shown"; (6) otherwise: "not
  established". No sentence across models is written beyond one count ("N of K models established"). The wording of
  `reading()` in `summarize_newtasks.py` is the same.
- **Invalid replies.** If more than 5% of the steps of either arm of a model are invalid replies, that model's tests
  are listed without a reading (as R0 of `EXTENSION-MODELS.md`). The share is reported for every arm.
- **Descriptive, no test.** Per task: successes under both programs, d_t, and the pairs solved only under one
  program. Tables by plan group (the five groups of the bed table). The number of tasks with d_t above, below and
  equal to 0.

## Replies

Counted per model and arm from the stored raw replies, by `scan` of `summarize_models.py` (the definitions of
`EXTENSION-MODELS.md`, E9): replies; replies without an `Action:` label; replies in which a parsed value lies beyond
1 or -1 and is clipped; invalid replies; replies with arithmetic inside the action, at any step and on the first
reply of an episode. The share of invalid steps per arm is given. The parser is not changed.

It is stated in advance that Gen-1 replies of Gemma-4-E4B-it held arithmetic inside the action on the nine tasks
that the parser misreads (12 first replies, `README.md`), which works against Gen-1 for that model. If this happens
on the new tasks it works in the same direction. Totals with the (task, seed) pairs removed from both arms (first
reply with arithmetic, and any reply with arithmetic) are given as a description; the tests use all episodes.

## What will not be claimed

- That Gen-1 helps in general, on other tasks, on tasks of the tool plan, on other layout pools, or at levels other
  than facts. The bed has no tool-plan task.
- That the bed tasks are unrelated to the design of Gen-1, or that they were never run with an LLM (see "Relation
  to earlier work").
- That a difference grows, shrinks or disappears with model size or between the two models. The models are not
  pooled or compared by a test.
- Anything about absolute capability, thinking mode, or the effect of the parser.
- That these runs measure run-to-run variation: each program is run once per model.
- That the 28 tasks are independent draws from a population of tasks. T1 treats each task as one unit, but the
  tasks of a plan group (8 push, 6 press) are variants of one another, so a result may rest on one or two groups;
  the tables by plan group are descriptive and show this. A sentence of an established difference is about these
  tasks and these 20 layouts only.
- Anything for models other than the two tested.
- A cause for any difference. Per-group tables are descriptive.

## Stop rules

- No program, prompt, parser, task list (apart from the readiness removals named above), seed list or setting is
  changed after the first job is submitted, and no model is added after any result has been read.
- **Order of reading.** No success count of this extension is read before all four runs have finished or the
  cut-off 2026-12-16 24:00 Taipei has passed. Before that, checks read only the job state and exit code, the log
  lines for start, server ready and finish, the fields `finished_normally`, `invalid_replies`, `steps` and `wall_s`,
  and the raw replies. Success lines of the job log, `aggregate.json` and `summary_*.tsv` files are not opened.
- An arm is finished when its run root holds the 540 expected (task, seed) episodes of the STAY list, each with `finished_normally` true, written by the expected program. A model with
  fewer than two finished arms is not tested; the Holm family is the models with two finished arms. Unfinished arms
  are reported as unfinished and their partial episodes are not counted.
- A job that stops early is resubmitted (A7) with the same job name, node, `MODEL_ID`, `MODEL_TAG`, tasks, seeds,
  program, `TEMPLATE_KWARGS`, `CODE_COMMIT` and run root, through `submit_newtasks_jobs.sh` with `RESUME=1` (the
  script refuses a run root that already holds episodes unless `RESUME=1` is set; an empty or log-only root passes). A job that exits at start
  because the GPU is in use (exit code 2 of the job script) is resubmitted and is not a failed run. A run root with
  missing or unexpected seeds, or with a program hash other than those above, is reported and not used.
- A run in which any raw reply contains `<think>` is void; it is moved to `<run root>_void` and not read, and it is
  repeated once with corrected arguments. If the repeat is void too, that model is unfinished and its counts are not
  read. For every job the model-server log is read for the vLLM version (0.34.0) and for `enable_thinking` false; a
  job without both is void. The results file lists every job id, node, state, resubmission and void run, and states
  it if the episodes of one arm ran on two nodes.
- Every job needs a yes from the team member who owns the cluster account, for the job list and for the node, before
  it is submitted. Expected time and queue state are not used to submit one arm of a model only.

## Analysis script

`scripts/learned-feedback-eval/summarize_newtasks.py` is new and is committed with this file. It imports `load`,
`mcnemar` and `holm` from `summarize_gen2.py` without changing it, and `scan` from `summarize_models.py`, which now
takes an optional task list (its `--check` still passes). `--models` has no default; `--tasks` replaces the bed
after the readiness check and must equal the STAY list named in the "Readiness check" section of this file; any
other value is not used or reported (the script prints this at the start). The script stops with PROBLEMS and exit status 1, without a
test, when an arm of a listed model is incomplete. `--selftest <stored runs_fresh32>` checks, without a cluster, the
exact sign-flip routine against `sign_flip` of `summarize_gen2.py` on the stored nine-task records of both models
(0.012055 for Qwen3.5-9B and 0.134533 for Gemma-4-E4B-it), McNemar against the published p-values, and the task-level
routine on small hand-computable cases.

## Jobs

All jobs use `run_vllm_eval.sbatch` in `/u701/x366li/llf/team-learned-feedback` through
`submit_newtasks_jobs.sh`, with the tasks and seeds above (the tasks after the readiness removals, if any).
Expected times are an estimate from about 9 to 10 seconds per facts-level episode in the earlier runs; episodes that
fail run to 30 steps and take longer, so they may be off by 20%.

| Job | Name | Model | Program | Tasks | Seeds | Run root | Node | Expected hours |
|---|---|---|---|---|---|---|---|---|
| N0-q | `tlf-new-qwen-gen0` | Qwen3.5-9B | Gen-0 | 27 tasks (STAY list) | 401, 403-421 | `runs_newtasks/qwen3.5-9b-gen0` | gpu-8-vm | 1.6 |
| N1-q | `tlf-new-qwen-gen1` | Qwen3.5-9B | Gen-1 | same | same | `runs_newtasks/qwen3.5-9b-gen1` | gpu-8-vm | 1.6 |
| N0-g | `tlf-new-gemma-gen0` | Gemma-4-E4B-it | Gen-0 | same | same | `runs_newtasks/gemma-4-e4b-gen0` | gpu-1-vm | 1.5 |
| N1-g | `tlf-new-gemma-gen1` | Gemma-4-E4B-it | Gen-1 | same | same | `runs_newtasks/gemma-4-e4b-gen1` | gpu-1-vm | 1.5 |

Total about 6.2 GPU hours (540 episodes per run).

## Amendment 1

Written on 2026-12-12 after an independent review of the text above. At that time job `8415` (N0-q) was running
and jobs `8416`, `8417` and `8418` were queued. No success count of any job of this extension had been read. This
amendment changes no program, prompt, parser, task list, seed list, setting or test. It corrects statements of fact
and completes rules. Where it differs from the text above, this amendment applies.

**H1. Earlier evaluations.** "In no earlier LLM evaluation reported in this repository" (Q1 and "Relation to earlier
work") is wrong and is replaced by "in no earlier evaluation with the Gen-0 or Gen-1 facts text". Eight tasks of the
STAY list appear in the multi-task distillation note (`results/mt-distill/README.md`): faucet-close, window-close
and button-press as held-out tasks, and faucet-open, window-open, door-lock, plate-slide and coffee-push as training
tasks, all with Qwen3-1.7B, without a feedback program and on other seeds. No such run is used here, and none
involved Gen-0 or Gen-1. The opening sentence "No success count of any run on these tasks existed" is read as "No
success count of any Gen-0 or Gen-1 run on these tasks existed". The statement that the tree at `f3e39d1` "saves a
snapshot when LLM runs of a task start" is corrected: `check_frozen.py --save` writes a snapshot when it is run by
hand, and a snapshot is not a record that an LLM run exists. The sentence "So the author of the generic program may
have run Gen-0 with an LLM on those tasks while developing it" is withdrawn. The 13 tasks stay marked so that the
reader can see whether a result depends on them. The title's "outside the twelve evaluated so far" means outside
the twelve tasks evaluated with these programs.

**H2. Gate facts.** `mw_results/bench_all_seeds1-100.txt` at `f3e39d1` is an older benchmark (2026-12-08, 95%
perturbed gate, an earlier program version). The benchmark of the program as run on seeds 1-100 is
`mw_results/bench_all_startpose_sticky.txt` (90% perturbed gate). In it 3 of the 28 bed tasks fail the gate:
pick-out-of-hole, plate-slide-back and plate-slide-back-side. The 11 tasks marked with an asterisk are those that
fail in the older file; the mark is descriptive, enters no test and is kept. The 3 tasks are named in a line under
the tables. The sentence "the clean gate (99), which is the one the bed uses, is unchanged" is withdrawn. The gate
word of `bench_all_seeds101-130.txt`, which decides bed membership under (c), is: clean at least 99% of the 30
seeds and perturbed at least 90% of the undisturbed episodes, with Gen-0 following its own suggested action and no
LLM. Of the 9 tasks removed under (c), soccer, lever-pull and stick-pull fail the clean mode; the other six are
removed on the perturbed ratio. The readiness check runs the clean mode only.

**H3. Layouts.** "The seeds the nine tasks were developed and first run on" is replaced by "the seeds on which the
Gen-1 text was designed and first evaluated". The sentence "This does not matter for the claim, because ..." is
replaced by: no run of a bed task was used to design the Gen-1 text. Bed membership was decided by a no-LLM
benchmark on seeds 101-130, so on the 9 development layouts the planner is known to solve each bed task, and on the
other 11 it is checked by the readiness check only. "Fresh" means not selected by seeds 101-130 and says nothing
about the planner.

**H4. Task list of the analysis.** `newtasks_bed.py` holds the 28 tasks before the readiness check, the groups, the
seeds and the marks. `submit_newtasks_jobs.sh` holds the 27-task STAY list and the seeds as literal strings; it does
not read `newtasks_bed.py`. With this amendment `summarize_newtasks.py` holds the STAY list as a constant, uses it
as the default and refuses any other `--tasks` value (exit status 1, no table, no test). A result computed with
another list, or taken from a run that exits with PROBLEMS, is not used or reported. The results file prints the
sha256 (first 12) of `summarize_newtasks.py`.

**H5. Tags.** The `MODEL_TAG` of each job (the served-model name) is `<tag>-gen0-newtasks` or
`<tag>-gen1-newtasks`, with the tags `qwen3.5-9b` and `gemma-4-e4b`. The tags without suffix name the run roots and
are the values of `--models`. A resubmission keeps the same `MODEL_TAG`.

**H6. Sentences.** The sentences written in the results file are those of the "Sentences" item with the values
copied from the tables, with these fixed additions. (a) The floor rule (fewer than 6 tasks with d_t different from
0) takes precedence over the invalid-reply case; the invalid-reply shares are stated on the line above. (b) The
established sentence ends: "Gen-1 solved more episodes on U tasks and fewer on D tasks (V tasks equal)", with U, D
and V the numbers of tasks with d_t above, below and equal to 0. (c) The line above an established sentence names
the task removed by the readiness check (dial-turn) and gives T1, T2 and T3 with the Holm values. Sentence (1) is
written as "not tested (unfinished)" with the reason. `reading()` of `summarize_newtasks.py` was changed with this
amendment to print (a) and (b); the sentence "The wording of `reading()` ... is the same" is withdrawn. T1 weights
each task by the size of d_t, so a task with a large d_t counts for more than a task with a small one. The sum of
the d_t, the sum of the layout differences and the number of pairs solved only under Gen-1 minus those solved only
under Gen-0 all equal X minus Y (X and Y the episodes solved under Gen-1 and Gen-0), so the three tests have the
same direction by construction. "Same direction" is therefore not a further condition, and "more" or "fewer"
follows the sign of X minus Y.

**H7. Family and order of reading.** A run of `summarize_newtasks.py` that exits with PROBLEMS prints no success
count; it is the check of "finished" and may be made once the jobs have ended or the cut-off has passed. The Holm
family is every model whose two arms are finished under "Stop rules", with no exclusion for the floor rule, the
invalid-reply share or any sentence; the raw p-values of every model in the family enter the Holm values of all.
If the script exits with PROBLEMS for a listed model, that model is unfinished, the list is written again without
it, and the PROBLEMS output is reported. The list of `--models` is written into the results file and into a commit
message before the first run that prints a success count.

**H8. Stop rules.** If any raw reply of an arm contains `<think>` or `</think>`, both arms of that model are void.
They are listed with their job ids, and both are repeated once with the same single change of arguments, named in
the results file, which may correct only the thinking-off setting. The cut-off 2026-12-16 24:00 Taipei is not moved;
a repeat not finished by then is unfinished. A job that cannot start on its node for a reason outside the
configuration is resubmitted on the same node; the node of a model is not changed without an amendment made before
any success count is read. An arm in which any episode has a `code_commit` other than
`45adb6f888466c214527c8ff2acac514ccb724df` in `meta.json` is not used and is reported. All results of this extension
are reported whatever the outcome, including unfinished and void arms, in one table for the two models with the
same columns and with every job id, resubmission and void run.
