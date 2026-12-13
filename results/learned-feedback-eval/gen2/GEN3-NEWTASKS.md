# Gen-3 on the 27 external Meta-World tasks (pre-registered comparison)

Written on 2026-12-13 UTC, after Gen-3 passed its development-seed screen (`GEN3-GATE-RESULTS.md`) and before either Gen-3 job below was submitted. The commit that adds this file is the `CODE_COMMIT` recorded in both jobs. No Gen-3 run on these 27 tasks existed when this file was written. Results will go into `GEN3-NEWTASKS-RESULTS.md` in this folder.

## Relation to `EXTENSION-NEWTASKS.md` and `GEN3-GATE.md`

- **Eligibility from `GEN3-GATE.md`:** On seeds 101-130, Gen-3 (`feedback_mw_gen3.py`, sha256 `3450d61bfd17`) passed both gate criteria (`135.83` vs. Gen-1's `123.00`, and `Qwen3.5-9B stick-push` `5.33` vs. `5.33`), making it eligible under `GEN3-GATE.md` ("What follows") for a single separately registered evaluation on the 27 external tasks of `EXTENSION-NEWTASKS.md`.
- **Separate registration with earlier counts known:** `EXTENSION-NEWTASKS.md` allowed an added program only by an amendment committed before its success counts were read; those counts (`EXTENSION-NEWTASKS-RESULTS.md`, commit `87d2d31`) have already been read. As fixed in `GEN3-GATE.md`, this run is therefore **a new comparison registered with the Gen-0 and Gen-1 results on these 27 tasks already known**, not part of Extension 2.
- **Role of the stored Gen-0 and Gen-1 runs:** Gen-0 and Gen-1 are not re-run; this registration reuses the stored runs under `runs_newtasks/<tag>-gen0` (jobs `8415`, `8417`) and `runs_newtasks/<tag>-gen1` (jobs `8416`, `8418`), on the same nodes (`gpu-8-vm` for `Qwen3.5-9B`, `gpu-1-vm` for `Gemma-4-E4B-it`).
- **Rule of `PROTOCOL.md`:** `GEN3-GATE.md` departed from `PROTOCOL.md`'s "No further edits" rule by running Gen-3 on the development seeds 101-130 (`GEN3-GATE.md` had no confirmatory standing). This evaluation runs Gen-3 on the 27 external tasks (`BED_TASKS` minus `dial-turn`) and the 20 seeds (`401, 403-421`), none of whose runs were used to design Gen-3.

## Question

**Primary question (Q1):** For each of the two models (`Qwen3.5-9B` and `Gemma-4-E4B-it`, analyzed separately and never pooled), does the Gen-3 facts text (`feedback_mw_gen3.py`) change the number of solved episodes relative to the stored Gen-1 facts text (`feedback_mw_gen1.py`) across all 27 STAY tasks of `EXTENSION-NEWTASKS.md` on the 20 registered start layouts (`540` paired episodes per arm)?

No other program version is part of this registration, and no subset of the 27 tasks is chosen or excluded.

## What Gen-3 changes on these 27 tasks

`feedback_mw_gen3.py` (`3450d61bfd17`) is `feedback_mw_gen1.py` (`5356fb6a3d51`) with `FLIP = "position"`: only the **position**-stage state line is written from the mover's side (`The contact point (...) is <P - hand_pos> from hand_pos; ...` instead of `The hand is <hand_pos - P> from the contact point (...); ...`). Every other stage, note, knowledge file, contact point definition, planner rule, and instruction text matches Gen-1.

Across the 27 STAY tasks (`newtasks_bed.py`, verified against `mw_tasks.py` and `knowledge_mw/*.json`), the tasks partition structurally into two fixed subsets:

- **17 tasks that use the `contact` plan and include a `position` stage ("position tasks"):**
  `plate-slide`, `plate-slide-side`, `coffee-push` (push family with `plan.choice = "contact"`);
  `button-press`, `button-press-topdown-wall`, `button-press-wall`, `coffee-button`, `handle-press`, `handle-press-side` (press family);
  `window-open`, `window-close`, `handle-pull`, `handle-pull-side` (linear family);
  `door-close`, `door-lock`, `faucet-open`, `faucet-close` (rotate family).
- **10 tasks whose plans never enter a `position` stage ("same-text tasks"):**
  `reach-wall` (`reach` family), `bin-picking`, `shelf-place`, `pick-out-of-hole` (`grasp` family), `peg-insert-side` (`insert` family), plus the 5 push-family tasks whose `knowledge_mw` selects `plan.choice = "hold"` (`push-back`, `sweep`, `sweep-into`, `plate-slide-back`, `plate-slide-back-side`). On all 10 tasks, Gen-3's feedback text equals Gen-1's text at every step.

In the stored Gen-1 trajectories (`runs_newtasks/*-gen1`, `1,080` episodes / `24,659` steps), `position`-stage steps appeared in all `17` position tasks and in `0` steps of all `10` same-text tasks for both models (Slurm job `8519`).

## What is held fixed

- **Tasks (all 27 STAY tasks, unchanged order):**
  `reach-wall+bin-picking+shelf-place+pick-out-of-hole+peg-insert-side+push-back+sweep+sweep-into+plate-slide+plate-slide-back+plate-slide-side+plate-slide-back-side+coffee-push+button-press+button-press-topdown-wall+button-press-wall+coffee-button+handle-press+handle-press-side+window-open+window-close+handle-pull+handle-pull-side+door-close+door-lock+faucet-open+faucet-close`.
  (`dial-turn` was removed by the Extension 2 readiness check in job `8414` for invariant breaks and remains excluded here.)
- **Seeds (20 seeds, 20 distinct layouts):** `401, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421` (`540` episodes per run).
- **Evaluator & job script:** Cluster `run_vllm_eval.sbatch` (`ba2e4daae4c8`) and cluster `run_vllm_meta.py` (`098bf0e319d6`, from commit `6909491`). The later parser-flag `run_vllm_meta.py` (`72965e530af4`) and `action_parser.py` in this branch are **not** run.
- **Inference settings:** `facts` level, `max_steps = 30`, `temperature = 0`, `max_tokens = 256`, vLLM `0.34.0`, `TEMPLATE_KWARGS='{"enable_thinking":false}'`, one run per model, one GPU per job.
- **Nodes (matching the stored Gen-0 and Gen-1 runs of each model):** `Qwen3.5-9B` on `gpu-8-vm` (same node as `8415`, `8416`); `Gemma-4-E4B-it` on `gpu-1-vm` (same node as `8417`, `8418`). No cross-node comparison is made.
- **Run roots:** `runs_newtasks/qwen3.5-9b-gen3` (`MODEL_TAG=qwen3.5-9b-gen3-newtasks`) and `runs_newtasks/gemma-4-e4b-gen3` (`MODEL_TAG=gemma-4-e4b-gen3-newtasks`), neither existing before submission.

## No-GPU checks before submission

1. **Cluster no-GPU verification on the 27 tasks (`gen3_check/g3n_cpu_check.sh`, Slurm job `8519` on `gpu-8-vm`, `2026-12-13 07:13:00–07:15:48 UTC`, `rc=0`):**
   - `replay_feedback.py --reference feedback_mw_gen1.py --candidate feedback_mw_gen3.py --expect position` across all `1,080` stored Gen-1 episodes (`24,659` steps) of both models: state line changed on all `13,840` `position`-stage steps and on `0` steps of every other stage (`approach 6,110`, `carry 989`, `complete 400`, `grasp 618`, `place 588`, `press 409`, `push 937`, `reach 354`, `slide 217`, `turn 197`); all checks passed.
   - Stage breakdown verified `17` tasks with `position`-stage steps and the exact same `10` tasks without for both `qwen3.5-9b-gen1` and `gemma-4-e4b-gen1`.
   - `newtasks_readiness.py --programs feedback_mw_gen1.py,feedback_mw_gen3.py --tasks <STAY> --workers 4`: all `27` STAY tasks kept (`0` removed, `0` exceptions, `0` `check_levels.py` invariant breaks; Gen-3 planner solves `20/20` on `26` tasks and `19/20` on `pick-out-of-hole` seed `417`, identical to Gen-1).
   - Knowledge file byte-identity check: `27/27` stored knowledge files in each of the four `runs_newtasks` roots (`qwen3.5-9b-{gen0,gen1}`, `gemma-4-e4b-{gen0,gen1}`) match current `knowledge_mw/*.json`; both Gen-1 snapshots match `feedback_mw_gen1.py`; full tree hash `248deefa5ea5`.
2. **Analysis script stand-in & unit-test check (`gen3_check/g3n_standin_test.sh`, Slurm job `8522` on `gpu-2-vm`, `2026-12-13 07:57:31–07:58:30 UTC`, `rc=0`, earlier run `8521`, using `summarize_gen3_newtasks.py` sha256 `b254d5f90ebd`):**
   - `tests/test_summarize_gen3_newtasks.py` (`8` test functions, sha256 `d5b90088a4a7`): passed locally (`0 failed of 8`) and on cluster (`0 failed of 8`).
   - `--references-only` reproduced registered `EXTENSION-NEWTASKS-RESULTS.md` counts (`Qwen3.5-9B`: Gen-0 `187`, Gen-1 `235`; `Gemma-4-E4B-it`: Gen-0 `141`, Gen-1 `165`).
   - Stand-in case A (`Gen-3 = Gen-1`): `540/540` identical episode pairs per model, `sum_d = 0`, `p = 1.0`, `outcome = "complete"`.
   - Stand-in case B (`Gen-3 = Gen-0`): triggered `**DEFECT**` (`400` same-text pairs with prompt differing first), `outcome = "not made"`, `exit 1`.
   - Stand-in case C (wrong `--expect-commit`): `Outcome: NOT MADE`, `exit 1`.

## Jobs

| Run | Job name | Model | Run root | Node | Episodes | Expected GPU hours |
|---|---|---|---|---|---:|---:|
| N3-q | `tlf-new-qwen-gen3` | `Qwen/Qwen3.5-9B` | `runs_newtasks/qwen3.5-9b-gen3` | `gpu-8-vm` | 540 | ~1.3 |
| N3-g | `tlf-new-gemma-gen3` | `google/gemma-4-E4B-it` | `runs_newtasks/gemma-4-e4b-gen3` | `gpu-1-vm` | 540 | ~1.3 |

Total expected GPU time: ~`2.6` GPU hours (based on Gen-1 jobs `8416` `1h 17m 34s` and `8418` `1h 14m 12s`). Both jobs require explicit approval from the cluster account owner before submission.

## Analysis plan, tests, and multiplicity

Implemented in `scripts/learned-feedback-eval/summarize_gen3_newtasks.py` (`b254d5f90ebd`):

- **Primary comparison (Gen-3 vs. stored Gen-1, per model, never pooled):**
  - **T1 (task level, primary):** for each task $t \in \text{STAY}$, $d_t = \text{successes}(\text{Gen-3}) - \text{successes}(\text{Gen-1})$ over the 20 seeds; exact two-sided sign-flip test over the 27 $d_t$ values (`d_t = 0` carries no weight).
  - **T2 (layout level):** per seed $s$ (one seed per layout), tasks solved under Gen-3 minus Gen-1; exact two-sided sign-flip test over the 20 seeds.
  - **T3 (episode level):** exact two-sided McNemar test over the `540` `(task, seed)` pairs.
  - **Holm family:** models whose Gen-3 arm finishes all 540 episodes normally (determined from Slurm accounting, run roots, and `meta.json` before any success count is read). Holm adjustment applies across `--models`, separately for `T1` and `T2`; `T3` stays raw. No correction is applied across this document and `EXTENSION-NEWTASKS.md` or `GEN3-GATE.md`.
- **Same-text defect guard (before any reading):** On the `10` same-text tasks (`200` pairs per model), Gen-3's text is identical to Gen-1's at every step as long as replies match. Any pair where a prompt differs first (`prompt_first > 0`) flags `**DEFECT**`, sets `outcome = "not made"`, leaves all test p-values `None`/blank, and exits `1`.
- **Fixed reading rules (matching `EXTENSION-NEWTASKS.md` Amendment 1 H6):**
  1. Floor rule (`< 6` tasks with $d_t \neq 0$) takes precedence over invalid-reply share `> 5%`.
  2. Invalid-reply share `> 5%` of steps in either Gen-3 or Gen-1 lists tests without a reading.
  3. All raw `p1, p2, p3 >= 0.05`: `"no difference shown"`.
  4. `max(p1, p1_holm, p2, p2_holm, p3) < 0.05` and same sign across sums/discordant pairs: `"established: on these 27 tasks (dial-turn removed in the earlier readiness check) Gen-3 solved X of 540 episodes against Y for Gen-1 (T1, T2 below 0.05 raw and after Holm, T3 below 0.05); the Gen-3 text solved more|fewer. Gen-3 solved more episodes on U tasks and fewer on D tasks (V tasks equal). This says nothing about other tasks."`
  5. Otherwise: `"not established"`.
- **Reference reproduction guard:** Before reading any Gen-3 episode, the script verifies that stored Gen-0 and Gen-1 runs reproduce the registered `EXTENSION-NEWTASKS-RESULTS.md` counts (`187, 235` and `141, 165`); any mismatch aborts (`exit 1`) before outputs are written.
- **Secondary and descriptive summaries (not in the primary Holm family):**
  - **Gen-3 vs. stored Gen-0** across the 27 tasks (`successes/540`, `only Gen-3 / only Gen-0`, raw unadjusted `T1`/`T2`/`T3`).
  - **`17` position vs. `10` same-text subsets** and **5 plan-group tables** (counts, `sum d_t`, discordant pairs, and episode trace first-difference breakdown).
  - **Reply audit (`scan` of `summarize_models.py`):** reply count, missing `Action:` label, clipped values, invalid count, and arithmetic replies (`arith_first`, `arith_any`), plus descriptive totals omitting pairs whose stored/Gen-3 replies contain arithmetic.

## Stop rules and order of reading

- **Cut-off:** `2026-12-16 24:00` Taipei. No program, prompt, parser, task list, seed list, or setting changes after the first job is submitted.
- **Node & early-stop resubmission (`RESUME=1`):** Each model must run only on its registered node (`gpu-8-vm` for `Qwen3.5-9B`, `gpu-1-vm` for `Gemma-4-E4B-it`); any run on another node is void/disqualified, and a model's node is not changed without an amendment committed before any success count is read. If a job stops early or hits a busy GPU (exit code `2`), it is resubmitted on the **same node** with identical parameters and `RESUME=1` after checking that no foreign `feedback_program_*.py` snapshot exists in the run root.
- **Void `<think>` / vLLM rule & unfinished outcomes:** Any raw reply containing `<think>` or `</think>`, or any job missing vLLM `0.34.0` or `enable_thinking: False` in its server log, voids that arm (moved to `<run root>_void` and repeated once with corrected arguments). If the single allowed repeat is also void, fails Step 2, or misses the `2026-12-16 24:00` Taipei cut-off, that model is marked `"not tested (unfinished)"`, excluded from `--models`, and its partial/void success counts are not read. If neither model passes Step 2, Step 3 (`summarize_gen3_newtasks.py`) is not run, no success counts are read, and the outcome is `"not made"`.
- **Order of reading:**
  1. While jobs run: check ONLY Slurm state, episode `summary.json` count, first `meta.json` identity fields, and `.err`/`.out` header/error lines; never open `summary.json` success flags, episode/success lines in `logs/*.out`, `aggregate.json`, or `summary_*.tsv`.
  2. After jobs finish, before reading any score: run `gen3_check/g3n_finalcheck.sh <qwen_jobids> <gemma_jobids>` via no-GPU `srun` covering **every** job ID that contributed episodes (including any `RESUME=1` resubmissions), verifying `COMPLETED 0:0`, registered node, vLLM `0.34.0`, `non-default args` matching `8416`/`8418` apart from `port` and `served_model_name` (any other argument difference must be resolved/reported to the account owner before Step 3), `540/540` episodes, `feedback_program_sha = 3450d61bfd17`, `code_commit = <CODE_COMMIT>`, `0` `<think>`, and matching 27 knowledge copies.
  3. Run `summarize_gen3_newtasks.py --runs runs_newtasks --models <finished_models> --expect-commit <CODE_COMMIT> --out g3n_out` once on the cluster.
  4. Independently recompute all primary and secondary counts, layout/task/McNemar p-values, Holm adjustments, and episode comparisons from raw `summary.json`, `meta.json`, and `steps.jsonl` files (importing none of `summarize_gen3_newtasks.py`, `summarize_newtasks.py`, or `summarize_gen2.py`), confirming `0` mismatches before writing `GEN3-NEWTASKS-RESULTS.md`.

## What will not be claimed

- That Gen-3 generalizes broadly beyond these 27 Meta-World tasks, to other models, to the `tool` plan, to held-out layout pools outside these 20 layouts, or to levels other than `facts`.
- That the 27 tasks are independent samples (tasks within push/press/linear/rotate groups are variants of one another).
- That any change relative to Gen-1 on the 17 position tasks establishes a causal mechanism without accounting for same-text run-to-run variation (`reply_first`) or arithmetic parsing behavior.
- Any formal Holm-controlled confirmation for `Gen-3 vs. Gen-0` (reported descriptively alongside raw p-values only).

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw.py` (cluster / `f3e39d1`, not on `main`) | `88c72993b4fc` |
| `mw_feedback/*.py` and `knowledge_mw/*.json` (cluster tree) | `248deefa5ea5` |
| `run_vllm_meta.py` (cluster copy that runs, commit `6909491`) | `098bf0e319d6` |
| `run_vllm_meta.py` (copy in this branch, not run) | `72965e530af4` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `mw_env.py` (cluster) | `f7477fd3bf02` |
| `mw_tasks.py` (cluster) | `11a2c8f34839` |
| `newtasks_bed.py` (cluster copy imported by script / repo copy) | `61865179eb62` / `b6889089be75` |
| `summarize_gen2.py` (imported) | `02238a9749c8` |
| `summarize_models.py` (imported) | `3dc980b63901` |
| `replay_feedback.py` (`--expect position`) | `36b633da288a` |
| `summarize_gen3_newtasks.py` | `b254d5f90ebd` |
| `tests/test_summarize_gen3_newtasks.py` | `d5b90088a4a7` |
