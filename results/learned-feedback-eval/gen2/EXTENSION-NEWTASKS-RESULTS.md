# Extension 2 results: Gen-0 against Gen-1 on tasks outside the twelve evaluated with these programs

Registration: [EXTENSION-NEWTASKS.md](EXTENSION-NEWTASKS.md) with Amendment 1. This file has two parts. The first
part (family, jobs, checks) was committed before any success count of this extension was read, as H7 requires. The
results are added after that commit.

## Holm family

`--models qwen3.5-9b,gemma-4-e4b`

Determined from the Slurm state and the run roots only (2026-12-12 16:50 UTC): each of the two models has two
finished arms under "Stop rules", that is, the 540 expected (task, seed) episodes of the STAY list per arm, each
finished normally and written by the expected program. No model was dropped and none is unfinished. Holm is applied
over the two models, separately for T1 and for T2; T3 is reported raw.

Analysis script: `scripts/learned-feedback-eval/summarize_newtasks.py`, sha256 (first 12) `7458fd0f4d1d`, run as
`python summarize_newtasks.py --runs runs_newtasks --models qwen3.5-9b,gemma-4-e4b` on a copy of the episode
records (`meta.json`, `steps.jsonl` and `summary.json` of the 2,160 episodes; archive of 6,480 files made on the
cluster on 2026-12-12 16:46 UTC, sha256 `a7ec82ab32a0a92f2c74ea63b78c75cfb60ab9cdc47bf977afc7c091cbbaf71e`).

## Jobs

Times are UTC on 2026-12-12. All jobs ran once; there was no resubmission and no void run.

| Job | Slurm id | Name | State | Submitted | Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|---|
| readiness check (no GPU) | `8414` | `tlf-newtasks-ready` | COMPLETED 0:0 | 12:03:19 | 12:03:19 | 12:05:35 | 0:02:16 | gpu-8-vm |
| N0-q | `8415` | `tlf-new-qwen-gen0` | COMPLETED 0:0 | 12:12:19 | 12:12:19 | 13:37:33 | 1:25:14 | gpu-8-vm |
| N1-q | `8416` | `tlf-new-qwen-gen1` | COMPLETED 0:0 | 12:12:19 | 13:37:33 | 14:55:07 | 1:17:34 | gpu-8-vm |
| N0-g | `8417` | `tlf-new-gemma-gen0` | COMPLETED 0:0 | 12:12:19 | 12:24:20 | 13:43:48 | 1:19:28 | gpu-1-vm |
| N1-g | `8418` | `tlf-new-gemma-gen1` | COMPLETED 0:0 | 12:12:19 | 13:43:48 | 14:58:00 | 1:14:12 | gpu-1-vm |

- The four runs were submitted together after the readiness check had passed and after the approval of the job list
  and the two nodes. Each arm ran on one node, and both arms of a model ran on the same node.
- GPU time of the four runs: 5 hours 16 minutes (registered estimate: about 6.2 hours).

## Checks of the four arms

Read from the job state, the start, ready and finish lines of the job logs, the server logs, and the fields
`finished_normally`, `invalid_replies`, `steps`, `wall_s` and the raw replies. No success count was read for this
table.

| Arm | Job | Episodes finished normally | Steps | Invalid replies | Replies with `<think>` or `</think>` | Mean `wall_s` per episode | Program | `code_commit` | vLLM, `enable_thinking` |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B, Gen-0 | `8415` | 540 of 540 | 12,059 | 0 | 0 | 9.14 s | `88c72993b4fc` | `45adb6f` | 0.34.0, False |
| Qwen3.5-9B, Gen-1 | `8416` | 540 of 540 | 10,863 | 0 | 0 | 8.37 s | `5356fb6a3d51` | `45adb6f` | 0.34.0, False |
| Gemma-4-E4B-it, Gen-0 | `8417` | 540 of 540 | 13,230 | 0 | 0 | 8.26 s | `88c72993b4fc` | `45adb6f` | 0.34.0, False |
| Gemma-4-E4B-it, Gen-1 | `8418` | 540 of 540 | 12,716 | 0 | 0 | 7.90 s | `5356fb6a3d51` | `45adb6f` | 0.34.0, False |

Every arm holds the 20 registered seeds (401, 403 to 421) on each of the 27 tasks of the STAY list, and every episode
records `code_commit` `45adb6f888466c214527c8ff2acac514ccb724df`. The server log of every job names vLLM 0.34.0 and
shows `default_chat_template_kwargs` `{'enable_thinking': False}`. The invalid-reply share is 0 for every arm, so the
5% rule does not apply to either model.

## Analysis

`python summarize_newtasks.py --runs runs_newtasks --models qwen3.5-9b,gemma-4-e4b` (`7458fd0f4d1d`), run on
2026-12-12 16:50 UTC, after the commit `4afce67` that fixes the family above. It exited with status 0 and printed no
PROBLEMS. The tables below are its output; the CSV files hold the p-values with six decimals.

The numbers were recomputed from the raw records by two programs written independently of the script, one with
dynamic programming over the distribution of the signed sum and one by full enumeration of the sign assignments.
Both agree with the script on every count and every p-value. A second run of the script gives an identical output,
and on a copy of the records with the run folders of the Gen-1 arms renamed the output does not change, so the
episodes are paired by (task, seed) and not by folder order. The 20 seeds select 20 distinct layouts.

## Results

Tasks: the 27 tasks of the STAY list; dial-turn was removed by the readiness check (job `8414`) before any run.
Each model has 540 pairs of episodes, one per (task, seed). d_t is the number of successes under Gen-1 minus the
number under Gen-0 on task t (20 seeds). No arm is unfinished or void. All results of this extension are in this
file. No correction is applied across this extension and the other extensions.

### Both models

| Model | Gen-0 | Gen-1 | Solved only under Gen-1 | Solved only under Gen-0 | Tasks with any success (Gen-0, Gen-1) | Tasks with d_t above / below / equal to 0 | T1 p (Holm) | T2 p (Holm) | T3 p | Invalid replies, share of steps (Gen-0, Gen-1) | Reading |
|---|---|---|---:|---:|---|---|---|---|---|---|---|
| Qwen3.5-9B | 187 of 540 | 235 of 540 | 119 | 71 | 26 of 27 (23, 25) | 17 / 6 / 4 | 0.2513 (0.5025) | 0.0005 (0.0010) | 0.0006 | 0, 0 | not established |
| Gemma-4-E4B-it | 141 of 540 | 165 of 540 | 72 | 48 | 20 of 27 (19, 20) | 10 / 7 / 10 | 0.4568 (0.5025) | 0.0082 (0.0082) | 0.0353 | 0, 0 | not established |

T1 is the exact sign-flip test over the d_t of the 27 tasks (the primary test), T2 the exact sign-flip test over
the 20 layouts, T3 the exact McNemar test over the 540 pairs. Holm is over the two models, separately for T1 and
for T2; T3 is raw. Jobs: `8415` and `8416` (Qwen3.5-9B, gpu-8-vm), `8417` and `8418` (Gemma-4-E4B-it, gpu-1-vm), each
run once; no resubmission and no void run.

### Sentences

Fixed in the registration ("Sentences" with H6), one per model, the first that applies.

- **Qwen3.5-9B.** Floor: 26 of the 27 tasks have a success under either program, and 23 tasks have d_t different
  from 0, so the floor rule (fewer than 6) does not apply. The invalid-reply share is 0 for both arms. T1: sum of
  the d_t +48, p = 0.2513 (Holm 0.5025). T2: 20 layouts, sum of the differences +48, p = 0.0005 (Holm 0.0010). T3:
  119 pairs solved only under Gen-1 and 71 only under Gen-0, p = 0.0006. T2 and T3 are below 0.05; T1, the primary
  test, is not. Reading: **not established**.
- **Gemma-4-E4B-it.** Floor: 20 of the 27 tasks have a success under either program, and 17 tasks have d_t different
  from 0, so the floor rule does not apply. The invalid-reply share is 0 for both arms. T1: sum of the d_t +24,
  p = 0.4568 (Holm 0.5025). T2: 20 layouts, sum of the differences +24, p = 0.0082 (Holm 0.0082). T3: 72 pairs solved
  only under Gen-1 and 48 only under Gen-0, p = 0.0353. T2 and T3 are below 0.05; T1, the primary test, is not.
  Reading: **not established**.

0 of 2 models established.

A difference is established only when T1 and T2 are below 0.05 raw and after Holm and T3 is below 0.05; T3 and T2
cannot stand in for T1. T1 weights each task by the size of its d_t (H6). The largest are, for Qwen3.5-9B,
window-close -19, plate-slide -16, plate-slide-back-side +16 and button-press-topdown-wall +14, and for
Gemma-4-E4B-it, window-close +20, button-press-topdown-wall +11, handle-press -10 and plate-slide-back -8. This
describes the weights of the test and names no cause.

### Successes by task: Qwen3.5-9B

| Plan | Task | Gen-0 | Gen-1 | d_t | only Gen-1 | only Gen-0 |
|---|---|---:|---:|---:|---:|---:|
| no position stage | reach-wall+ | 17/20 | 15/20 | -2 | 0 | 2 |
| no position stage | bin-picking* | 0/20 | 0/20 | +0 | 0 | 0 |
| no position stage | shelf-place | 1/20 | 2/20 | +1 | 2 | 1 |
| no position stage | pick-out-of-hole* | 1/20 | 7/20 | +6 | 6 | 0 |
| no position stage | peg-insert-side+ | 7/20 | 7/20 | +0 | 3 | 3 |
| push plan | push-back+ | 1/20 | 7/20 | +6 | 6 | 0 |
| push plan | sweep | 11/20 | 12/20 | +1 | 1 | 0 |
| push plan | sweep-into | 15/20 | 8/20 | -7 | 1 | 8 |
| push plan | plate-slide* | 19/20 | 3/20 | -16 | 0 | 16 |
| push plan | plate-slide-back* | 7/20 | 11/20 | +4 | 7 | 3 |
| push plan | plate-slide-side* | 4/20 | 14/20 | +10 | 11 | 1 |
| push plan | plate-slide-back-side* | 0/20 | 16/20 | +16 | 16 | 0 |
| push plan | coffee-push* | 2/20 | 3/20 | +1 | 2 | 1 |
| press plan | button-press+ | 13/20 | 12/20 | -1 | 0 | 1 |
| press plan | button-press-topdown-wall+ | 0/20 | 14/20 | +14 | 14 | 0 |
| press plan | button-press-wall+ | 11/20 | 18/20 | +7 | 9 | 2 |
| press plan | coffee-button+ | 16/20 | 20/20 | +4 | 4 | 0 |
| press plan | handle-press*+ | 8/20 | 1/20 | -7 | 0 | 7 |
| press plan | handle-press-side*+ | 1/20 | 8/20 | +7 | 7 | 0 |
| linear plan | window-open+ | 7/20 | 7/20 | +0 | 2 | 2 |
| linear plan | window-close+ | 19/20 | 0/20 | -19 | 0 | 19 |
| linear plan | handle-pull | 1/20 | 3/20 | +2 | 2 | 0 |
| linear plan | handle-pull-side*+ | 0/20 | 6/20 | +6 | 6 | 0 |
| rotate plan | door-close+ | 10/20 | 19/20 | +9 | 9 | 0 |
| rotate plan | door-lock | 7/20 | 10/20 | +3 | 5 | 2 |
| rotate plan | faucet-open | 8/20 | 11/20 | +3 | 5 | 2 |
| rotate plan | faucet-close | 1/20 | 1/20 | +0 | 1 | 1 |

| Plan | tasks | Gen-0 | Gen-1 | sum d_t | only Gen-1 | only Gen-0 |
|---|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 26/100 | 31/100 | +5 | 11 | 6 |
| push plan | 8 | 59/160 | 74/160 | +15 | 44 | 29 |
| press plan | 6 | 49/120 | 73/120 | +24 | 34 | 10 |
| linear plan | 4 | 27/80 | 16/80 | -11 | 10 | 21 |
| rotate plan | 4 | 26/80 | 41/80 | +15 | 20 | 5 |
| **all** | 27 | 187/540 | 235/540 | +48 | 119 | 71 |

\* fails the gate of the older no-LLM benchmark `bench_all_seeds1-100.txt`; + has a snapshot in `mw_results/frozen` at `f3e39d1`. Both marks are descriptive and enter no test. In the benchmark of the program as run on seeds 1-100, `bench_all_startpose_sticky.txt`, these bed tasks fail the gate: pick-out-of-hole, plate-slide-back, plate-slide-back-side (H2).

### Successes by task: Gemma-4-E4B-it

| Plan | Task | Gen-0 | Gen-1 | d_t | only Gen-1 | only Gen-0 |
|---|---|---:|---:|---:|---:|---:|
| no position stage | reach-wall+ | 17/20 | 17/20 | +0 | 0 | 0 |
| no position stage | bin-picking* | 0/20 | 0/20 | +0 | 0 | 0 |
| no position stage | shelf-place | 4/20 | 2/20 | -2 | 1 | 3 |
| no position stage | pick-out-of-hole* | 10/20 | 10/20 | +0 | 2 | 2 |
| no position stage | peg-insert-side+ | 3/20 | 3/20 | +0 | 2 | 2 |
| push plan | push-back+ | 10/20 | 11/20 | +1 | 3 | 2 |
| push plan | sweep | 7/20 | 9/20 | +2 | 3 | 1 |
| push plan | sweep-into | 8/20 | 9/20 | +1 | 2 | 1 |
| push plan | plate-slide* | 3/20 | 9/20 | +6 | 7 | 1 |
| push plan | plate-slide-back* | 16/20 | 8/20 | -8 | 0 | 8 |
| push plan | plate-slide-side* | 0/20 | 0/20 | +0 | 0 | 0 |
| push plan | plate-slide-back-side* | 0/20 | 0/20 | +0 | 0 | 0 |
| push plan | coffee-push* | 2/20 | 1/20 | -1 | 1 | 2 |
| press plan | button-press+ | 10/20 | 11/20 | +1 | 1 | 0 |
| press plan | button-press-topdown-wall+ | 1/20 | 12/20 | +11 | 11 | 0 |
| press plan | button-press-wall+ | 3/20 | 6/20 | +3 | 4 | 1 |
| press plan | coffee-button+ | 8/20 | 3/20 | -5 | 2 | 7 |
| press plan | handle-press*+ | 15/20 | 5/20 | -10 | 1 | 11 |
| press plan | handle-press-side*+ | 0/20 | 0/20 | +0 | 0 | 0 |
| linear plan | window-open+ | 2/20 | 3/20 | +1 | 1 | 0 |
| linear plan | window-close+ | 0/20 | 20/20 | +20 | 20 | 0 |
| linear plan | handle-pull | 14/20 | 13/20 | -1 | 2 | 3 |
| linear plan | handle-pull-side*+ | 0/20 | 0/20 | +0 | 0 | 0 |
| rotate plan | door-close+ | 0/20 | 0/20 | +0 | 0 | 0 |
| rotate plan | door-lock | 5/20 | 4/20 | -1 | 3 | 4 |
| rotate plan | faucet-open | 3/20 | 9/20 | +6 | 6 | 0 |
| rotate plan | faucet-close | 0/20 | 0/20 | +0 | 0 | 0 |

| Plan | tasks | Gen-0 | Gen-1 | sum d_t | only Gen-1 | only Gen-0 |
|---|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 34/100 | 32/100 | -2 | 5 | 7 |
| push plan | 8 | 46/160 | 47/160 | +1 | 16 | 15 |
| press plan | 6 | 37/120 | 37/120 | +0 | 19 | 19 |
| linear plan | 4 | 16/80 | 36/80 | +20 | 23 | 3 |
| rotate plan | 4 | 8/80 | 13/80 | +5 | 9 | 4 |
| **all** | 27 | 141/540 | 165/540 | +24 | 72 | 48 |

\* fails the gate of the older no-LLM benchmark `bench_all_seeds1-100.txt`; + has a snapshot in `mw_results/frozen` at `f3e39d1`. Both marks are descriptive and enter no test. In the benchmark of the program as run on seeds 1-100, `bench_all_startpose_sticky.txt`, these bed tasks fail the gate: pick-out-of-hole, plate-slide-back, plate-slide-back-side (H2).

The tasks of a plan group are variants of one another (8 push, 6 press), so the 27 tasks are not independent draws
and a sum may rest on one or two groups. The tables by plan group are descriptive.

### Replies

Counted from the stored raw replies by `scan` of `summarize_models.py` (definitions of E9 of `EXTENSION-MODELS.md`).
The parser is not changed.

| Arm | Replies | Without an `Action:` label | With a value beyond 1 or -1 (clipped) | Invalid | With arithmetic inside the action | Episodes whose first reply has arithmetic | Episodes with arithmetic at any step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B, Gen-0 | 12,059 | 12,059 | 15 | 0 | 0 | 0 | 0 |
| Qwen3.5-9B, Gen-1 | 10,863 | 10,863 | 39 | 0 | 0 | 0 | 0 |
| Gemma-4-E4B-it, Gen-0 | 13,230 | 13,230 | 26 | 0 | 30 | 30 | 30 |
| Gemma-4-E4B-it, Gen-1 | 12,716 | 12,716 | 0 | 0 | 7 | 1 | 7 |

No reply of either model carries an `Action:` label, so every reply is read as its first four numbers.

The registration stated in advance that arithmetic inside the action had occurred in Gen-1 replies of
Gemma-4-E4B-it on the nine tasks, and that on the new tasks it would work in the same direction. The counts on
these tasks are the other way round: 30 episodes under Gen-0 and 1 under Gen-1 have a first reply with arithmetic
(7 episodes under Gen-1 at any step), so the statement made in advance does not describe these runs. Description,
not a test (the tests use all episodes): without the 31 pairs whose first reply has arithmetic in either arm,
Gemma-4-E4B-it solved 125 episodes under Gen-0 and 148 under Gen-1 of 509; without the 37 pairs with arithmetic at
any step, 125 and 147 of 503. Qwen3.5-9B has no such reply, so its totals do not change.

### Limits

The items of "What will not be claimed" of the registration apply unchanged. In particular: the reading is about
these 27 tasks and these 20 layouts; nothing is said about other tasks, about tasks of the tool plan, about a cause
of any difference, or about a difference between the two models; the two models are not pooled or compared; each
program was run once per model, so run-to-run variation is not measured.

### Files

| File | Content |
|---|---|
| `newtasks_tests.csv` | per model: totals, floor numbers, T1, T2, T3 with the Holm values, reading |
| `newtasks_per_task.csv` | per model and task: successes under both programs, d_t, pairs solved under one program only |
| `newtasks_replies.csv` | per arm: the reply counts of the table above |
