# Gen-3 on the 27 external Meta-World tasks: results

Registration: [`GEN3-NEWTASKS.md`](GEN3-NEWTASKS.md) (`CODE_COMMIT`: `0deb6a75e55521909539825ade0bd7539e1b9f56`, adding `summarize_gen3_newtasks.py` sha256 `b254d5f90ebd` for `feedback_mw_gen3.py` sha256 `3450d61bfd17`). This file has two parts. The first part (Holm family, jobs, submission hashes, and Step 2 pre-score audit checks) is committed before any success count of Gen-3 on these 27 tasks is read; the results are added after that commit.

## Holm family

`--models qwen3.5-9b,gemma-4-e4b`

Determined from the Slurm state, run roots, `meta.json`, and server logs only (`2026-12-13T09:19:24Z`, before any success count or summary file was opened): each of the two models has `540/540` expected `(task, seed)` episodes finished normally on its registered node under `feedback_mw_gen3.py` (`3450d61bfd17`), recording `code_commit = 0deb6a75e55521909539825ade0bd7539e1b9f56`, vLLM `0.34.0`, `enable_thinking = False`, and `0` `<think>` replies. Neither model was dropped or unfinished. Holm adjustment applies across the two models separately for `T1` and `T2`; `T3` stays raw.

## Jobs & submission hashes

Times are UTC on `2026-12-13`. Both jobs ran once on their registered nodes via `gen3_check/submit_gen3_newtasks.sh` (sha256 `0b19f37bc76d7b8834ecb1757428fd06e19856537a45d51e8975bd5d62b69972`); there was no resubmission (`RESUME=1`) and no void run.

- Cluster hashes printed immediately prior to submission (`2026-12-13T08:02:56Z`):
  - `098bf0e319d6  run_vllm_meta.py` (registered evaluator, commit `6909491`)
  - `ba2e4daae4c8  run_vllm_eval.sbatch`
  - `3450d61bfd17  feedback_mw_gen3.py`
  - `5356fb6a3d51  feedback_mw_gen1.py`
  - `88c72993b4fc  feedback_mw.py`
  - `f7477fd3bf02  mw_env.py`
  - `248deefa5ea5` tree of `mw_feedback/*.py` (9 files) and `knowledge_mw/*.json` (50 files)

| Job | Slurm id | Name | State | Submitted / Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|
| `N3-q` | `8523` | `tlf-new-qwen-gen3` | `COMPLETED 0:0` | `08:02:57` | `09:13:32` | `01:10:35` | `gpu-8-vm` |
| `N3-g` | `8524` | `tlf-new-gemma-gen3` | `COMPLETED 0:0` | `08:02:57` | `09:18:53` | `01:15:56` | `gpu-1-vm` |

Total GPU time: `2:26:31` (`2.44` GPU-hours).

## Pre-score checks of the two arms (Step 2)

Read at `2026-12-13T09:19:24Z` on `gpu-2-vm` (`gen3_check/g3n_finalcheck.sh 8523 8524` + `ext_infra_check.py`) from Slurm accounting, server/job logs, `meta.json`, `steps.jsonl` `<think>` scan, and non-score `summary.json` fields only. Zero success counts were read for this table.

| Model (Arm) | Job | Node | Episodes finished normally | Steps | Invalid replies (share) | `<think>` replies | Prompt tokens | Completion tokens | Eval wall (s) | vLLM, `enable_thinking` | Program sha256 | `code_commit` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `Qwen3.5-9B` (Gen-3) | `8523` | `gpu-8-vm` | `540 of 540` | `9,772` | `0 (0.00%)` | `0` | `43,229,870` | `243,258` | `4,107.0` (`7.61`/ep) | `0.34.0`, `False` | `3450d61bfd17` | `0deb6a75` |
| `Gemma-4-E4B-it` (Gen-3) | `8524` | `gpu-1-vm` | `540 of 540` | `12,704` | `0 (0.00%)` | `0` | `58,726,059` | `319,449` | `4,351.5` (`8.06`/ep) | `0.34.0`, `False` | `3450d61bfd17` | `0deb6a75` |

- Every arm holds all `27` STAY tasks × `20` registered BED seeds (`401, 403-421`), `max_steps = 30`, `temperature = 0.0`, `max_tokens = 256`, `feedback_level = facts`, `0` stderr traceback/error lines.
- Non-default `vllm serve` arguments in jobs `8523` and `8524` match Gen-1 jobs `8416` and `8418` apart from `port` (`8523`/`8524`) and `served_model_name` (`qwen3.5-9b-gen3-newtasks`/`gemma-4-e4b-gen3-newtasks`).
- Both run roots contain the exact `27` knowledge-file copies as in the stored Gen-1 run roots and snapshot `feedback_program_3450d61bfd17.py`.

---

## Results (`summarize_gen3_newtasks.py`, `b254d5f90ebd`)

Run once after commit `9ffcdac` (`Slurm` job `8532` on `gpu-2-vm`, `2026-12-13T09:20:11Z`, exit status `0`), reproducing the stored reference counts (`Qwen3.5-9B`: Gen-0 `187`, Gen-1 `235`; `Gemma-4-E4B-it`: Gen-0 `141`, Gen-1 `165`). Same-text pairs with prompt differing first: **`0`** (`outcome: complete`).

### Primary summary: Gen-3 against stored Gen-1 (`27` STAY tasks × `20` layouts = `540` pairs per model)

| Model | Gen-0 | Gen-1 | Gen-3 | `sum d_t` (3-1) | Only Gen-3 / Only Gen-1 | Tasks `d_t` up / down / eq | T1 `p` (Holm) | T2 `p` (Holm) | T3 `p` (raw) | Invalid replies (Gen-1, Gen-3) | Reading |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| `Qwen3.5-9B` | 187/540 | 235/540 | 267/540 | +32 | 84 / 52 | 9 / 5 / 13 | 0.3376 (0.6753) | 0.0064 (0.0129) | 0.0076 | 0, 0 | **not established** |
| `Gemma-4-E4B-it` | 141/540 | 165/540 | 163/540 | -2 | 32 / 34 | 5 / 6 / 16 | 0.9473 (0.9473) | 0.9025 (0.9025) | 0.9022 | 0, 0 | **no difference shown** |

- **Fixed sentences (primary test T1 = exact task-level sign-flip, primary; T2 = layout-level sign-flip; T3 = McNemar; Holm over `2` models separately for T1 and T2):**
  - **`Qwen3.5-9B`:** `26` of `27` tasks have any success under either program (`Gen-1` `25`, `Gen-3` `26`), `14` tasks have $d_t \neq 0$ (`9` up, `5` down), invalid-reply share is `0.00%` for both arms. `T1`: `sum d_t = +32`, `p = 0.3376` (`Holm = 0.6753`); `T2`: `20` layouts, `sum diff = +32`, `p = 0.0064` (`Holm = 0.0129`); `T3`: `84` only Gen-3 and `52` only Gen-1, `p = 0.0076`. `T2` and `T3` are below `0.05`, whereas `T1` (the primary task-level test) is not (driven by opposite large weights such as `window-close+` `+19`, `window-open+` `+9`, `button-press+` `+8` vs. `door-close+` `-17`). Reading: **`not established`**.
  - **`Gemma-4-E4B-it`:** `21` of `27` tasks have any success under either program (`Gen-1` `20`, `Gen-3` `19`), `11` tasks have $d_t \neq 0$ (`5` up, `6` down), invalid-reply share is `0.00%` for both arms. `T1`: `sum d_t = -2`, `p = 0.9473` (`Holm = 0.9473`); `T2`: `p = 0.9025` (`Holm = 0.9025`); `T3`: `32` only Gen-3 and `34` only Gen-1, `p = 0.9022`. None of the tests is below `0.05`. Reading: **`no difference shown`**.
  - `0` of `2` models established (`gen3_newtasks_tests.csv` holds six-decimal p-values).

### Secondary & descriptive comparisons (outside the primary Holm family)

- **Gen-3 against stored Gen-0 (`27` STAY tasks, raw unadjusted p-values only):**
  - `Qwen3.5-9B`: `267/540` vs. `187/540` (`141` only Gen-3, `61` only Gen-0, `sum d_t = +80`; raw `T1 p = 0.026265`, `T2 p = 0.000015`, `T3 p < 0.000001` (about `1.8e-08`; the `0.000000` in `gen3_newtasks_tests.csv` is this value at six decimals)).
  - `Gemma-4-E4B-it`: `163/540` vs. `141/540` (`74` only Gen-3, `52` only Gen-0, `sum d_t = +22`; raw `T1 p = 0.411560`, `T2 p = 0.090576`, `T3 p = 0.060938`).

- **Episode trace comparison (Gen-3 against stored Gen-1, [`gen3_newtasks_episodes.csv`](gen3_newtasks_episodes.csv)):**
  - `Qwen3.5-9B`: on the `10` same-text tasks (`200` pairs), **`200/200` identical throughout** (`0` prompt-first, `0` reply-first); on the `17` position tasks (`340` pairs), `340/340` differed first in the prompt (`0` reply-first; `84` Gen-3 only, `52` Gen-1 only).
  - `Gemma-4-E4B-it`: on the `10` same-text tasks (`200` pairs), **`200/200` identical throughout** (`0` prompt-first, `0` reply-first); on the `17` position tasks (`340` pairs), `340/340` differed first in the prompt (`0` reply-first; `32` Gen-3 only, `34` Gen-1 only).

**About the "Plan" column of the tables below.** It is the plan group of `EXTENSION-NEWTASKS.md` (`newtasks_bed.py`), kept so that the tables can be set next to those of that extension. Five tasks listed there under "push plan" (`push-back`, `sweep`, `sweep-into`, `plate-slide-back`, `plate-slide-back-side`) are run by the program with the grasp plan (stages approach, grasp, carry, place; `plan.choice = "hold"` in `GEN3-NEWTASKS.md`), which has no position stage: they are the same-text tasks of that group. The "push plan" rows of the group tables therefore hold three position tasks and five same-text tasks, and their differences come from the three position tasks alone.

### Successes by task and plan group: `Qwen3.5-9B`

Source: [`gen3_newtasks_per_task.csv`](gen3_newtasks_per_task.csv). `*` = fails the older `bench_all_seeds1-100.txt` gate; `+` = snapshot in `mw_results/frozen` at `f3e39d1`. In `bench_all_startpose_sticky.txt`, `pick-out-of-hole`, `plate-slide-back`, and `plate-slide-back-side` fail the gate.

| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | `d_t` (3-1) | only Gen-3 | only Gen-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| no position stage | `reach-wall+` | same text | 17/20 | 15/20 | 15/20 | +0 | 0 | 0 |
| no position stage | `bin-picking*` | same text | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| no position stage | `shelf-place` | same text | 1/20 | 2/20 | 2/20 | +0 | 0 | 0 |
| no position stage | `pick-out-of-hole*` | same text | 1/20 | 7/20 | 7/20 | +0 | 0 | 0 |
| no position stage | `peg-insert-side+` | same text | 7/20 | 7/20 | 7/20 | +0 | 0 | 0 |
| push plan | `push-back+` | same text | 1/20 | 7/20 | 7/20 | +0 | 0 | 0 |
| push plan | `sweep` | same text | 11/20 | 12/20 | 12/20 | +0 | 0 | 0 |
| push plan | `sweep-into` | same text | 15/20 | 8/20 | 8/20 | +0 | 0 | 0 |
| push plan | `plate-slide*` | position | 19/20 | 3/20 | 5/20 | +2 | 5 | 3 |
| push plan | `plate-slide-back*` | same text | 7/20 | 11/20 | 11/20 | +0 | 0 | 0 |
| push plan | `plate-slide-side*` | position | 4/20 | 14/20 | 17/20 | +3 | 3 | 0 |
| push plan | `plate-slide-back-side*` | same text | 0/20 | 16/20 | 16/20 | +0 | 0 | 0 |
| push plan | `coffee-push*` | position | 2/20 | 3/20 | 9/20 | +6 | 8 | 2 |
| press plan | `button-press+` | position | 13/20 | 12/20 | 20/20 | +8 | 8 | 0 |
| press plan | `button-press-topdown-wall+` | position | 0/20 | 14/20 | 13/20 | -1 | 4 | 5 |
| press plan | `button-press-wall+` | position | 11/20 | 18/20 | 19/20 | +1 | 2 | 1 |
| press plan | `coffee-button+` | position | 16/20 | 20/20 | 18/20 | -2 | 0 | 2 |
| press plan | `handle-press*+` | position | 8/20 | 1/20 | 8/20 | +7 | 8 | 1 |
| press plan | `handle-press-side*+` | position | 1/20 | 8/20 | 5/20 | -3 | 3 | 6 |
| linear plan | `window-open+` | position | 7/20 | 7/20 | 16/20 | +9 | 11 | 2 |
| linear plan | `window-close+` | position | 19/20 | 0/20 | 19/20 | +19 | 19 | 0 |
| linear plan | `handle-pull` | position | 1/20 | 3/20 | 3/20 | +0 | 2 | 2 |
| linear plan | `handle-pull-side*+` | position | 0/20 | 6/20 | 5/20 | -1 | 3 | 4 |
| rotate plan | `door-close+` | position | 10/20 | 19/20 | 2/20 | -17 | 0 | 17 |
| rotate plan | `door-lock` | position | 7/20 | 10/20 | 10/20 | +0 | 4 | 4 |
| rotate plan | `faucet-open` | position | 8/20 | 11/20 | 12/20 | +1 | 3 | 2 |
| rotate plan | `faucet-close` | position | 1/20 | 1/20 | 1/20 | +0 | 1 | 1 |

| Plan / Subset | Tasks | Gen-0 | Gen-1 | Gen-3 | `sum d_t` (3-1) | only Gen-3 | only Gen-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 26/100 | 31/100 | 31/100 | +0 | 0 | 0 |
| push plan | 8 | 59/160 | 74/160 | 85/160 | +11 | 16 | 5 |
| press plan | 6 | 49/120 | 73/120 | 83/120 | +10 | 25 | 15 |
| linear plan | 4 | 27/80 | 16/80 | 43/80 | +27 | 35 | 8 |
| rotate plan | 4 | 26/80 | 41/80 | 25/80 | -16 | 8 | 24 |
| subset: `position` | 17 | 127/340 | 150/340 | 182/340 | +32 | 84 | 52 |
| subset: `same text` | 10 | 60/200 | 85/200 | 85/200 | +0 | 0 | 0 |
| **all** | **27** | **187/540** | **235/540** | **267/540** | **+32** | **84** | **52** |

### Successes by task and plan group: `Gemma-4-E4B-it`

| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | `d_t` (3-1) | only Gen-3 | only Gen-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| no position stage | `reach-wall+` | same text | 17/20 | 17/20 | 17/20 | +0 | 0 | 0 |
| no position stage | `bin-picking*` | same text | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| no position stage | `shelf-place` | same text | 4/20 | 2/20 | 2/20 | +0 | 0 | 0 |
| no position stage | `pick-out-of-hole*` | same text | 10/20 | 10/20 | 10/20 | +0 | 0 | 0 |
| no position stage | `peg-insert-side+` | same text | 3/20 | 3/20 | 3/20 | +0 | 0 | 0 |
| push plan | `push-back+` | same text | 10/20 | 11/20 | 11/20 | +0 | 0 | 0 |
| push plan | `sweep` | same text | 7/20 | 9/20 | 9/20 | +0 | 0 | 0 |
| push plan | `sweep-into` | same text | 8/20 | 9/20 | 9/20 | +0 | 0 | 0 |
| push plan | `plate-slide*` | position | 3/20 | 9/20 | 7/20 | -2 | 0 | 2 |
| push plan | `plate-slide-back*` | same text | 16/20 | 8/20 | 8/20 | +0 | 0 | 0 |
| push plan | `plate-slide-side*` | position | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| push plan | `plate-slide-back-side*` | same text | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| push plan | `coffee-push*` | position | 2/20 | 1/20 | 0/20 | -1 | 0 | 1 |
| press plan | `button-press+` | position | 10/20 | 11/20 | 17/20 | +6 | 6 | 0 |
| press plan | `button-press-topdown-wall+` | position | 1/20 | 12/20 | 16/20 | +4 | 5 | 1 |
| press plan | `button-press-wall+` | position | 3/20 | 6/20 | 3/20 | -3 | 1 | 4 |
| press plan | `coffee-button+` | position | 8/20 | 3/20 | 6/20 | +3 | 5 | 2 |
| press plan | `handle-press*+` | position | 15/20 | 5/20 | 7/20 | +2 | 2 | 0 |
| press plan | `handle-press-side*+` | position | 0/20 | 0/20 | 5/20 | +5 | 5 | 0 |
| linear plan | `window-open+` | position | 2/20 | 3/20 | 0/20 | -3 | 0 | 3 |
| linear plan | `window-close+` | position | 0/20 | 20/20 | 11/20 | -9 | 0 | 9 |
| linear plan | `handle-pull` | position | 14/20 | 13/20 | 13/20 | +0 | 5 | 5 |
| linear plan | `handle-pull-side*+` | position | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| rotate plan | `door-close+` | position | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |
| rotate plan | `door-lock` | position | 5/20 | 4/20 | 4/20 | +0 | 2 | 2 |
| rotate plan | `faucet-open` | position | 3/20 | 9/20 | 5/20 | -4 | 1 | 5 |
| rotate plan | `faucet-close` | position | 0/20 | 0/20 | 0/20 | +0 | 0 | 0 |

| Plan / Subset | Tasks | Gen-0 | Gen-1 | Gen-3 | `sum d_t` (3-1) | only Gen-3 | only Gen-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 34/100 | 32/100 | 32/100 | +0 | 0 | 0 |
| push plan | 8 | 46/160 | 47/160 | 44/160 | -3 | 0 | 3 |
| press plan | 6 | 37/120 | 37/120 | 54/120 | +17 | 24 | 7 |
| linear plan | 4 | 16/80 | 36/80 | 24/80 | -12 | 5 | 17 |
| rotate plan | 4 | 8/80 | 13/80 | 9/80 | -4 | 3 | 7 |
| subset: `position` | 17 | 66/340 | 96/340 | 94/340 | -2 | 32 | 34 |
| subset: `same text` | 10 | 75/200 | 69/200 | 69/200 | +0 | 0 | 0 |
| **all** | **27** | **141/540** | **165/540** | **163/540** | **-2** | **32** | **34** |

### Reply counts & arithmetic-free description

Source: [`gen3_newtasks_replies.csv`](gen3_newtasks_replies.csv).

| Model | Program | Replies | No Action label | Clipped | Invalid | Steps | Arith replies (first / any ep) | `code_commit` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `Qwen3.5-9B` | Gen-0 | 12,059 | 12,059 | 15 | 0 | 12,059 | 0 (0 / 0) | `45adb6f` |
| `Qwen3.5-9B` | Gen-1 | 10,863 | 10,863 | 39 | 0 | 10,863 | 0 (0 / 0) | `45adb6f` |
| `Qwen3.5-9B` | Gen-3 | 9,772 | 9,772 | 26 | 0 | 9,772 | 0 (0 / 0) | `0deb6a7` |
| `Gemma-4-E4B-it` | Gen-0 | 13,230 | 13,230 | 26 | 0 | 13,230 | 30 (30 / 30) | `45adb6f` |
| `Gemma-4-E4B-it` | Gen-1 | 12,716 | 12,716 | 0 | 0 | 12,716 | 7 (1 / 7) | `45adb6f` |
| `Gemma-4-E4B-it` | Gen-3 | 12,704 | 12,704 | 3 | 0 | 12,704 | 13 (8 / 13) | `0deb6a7` |

- `Qwen3.5-9B` had `0` arithmetic replies across all three arms.
- For `Gemma-4-E4B-it`, omitting the `8` pairs whose first reply in Gen-1 or Gen-3 had arithmetic gives `Gen-1 161` vs. `Gen-3 160` of `532`; omitting all `19` pairs with arithmetic at any step gives `Gen-1 160` vs. `Gen-3 157` of `521` (descriptive only).

## Independent recomputations & artifacts

- **Order of reading Step 4:** Before Step 3 (`summarize_gen3_newtasks.py`) ran, a standalone verification script (`independent_recompute_g3n.py`, importing none of `summarize_gen3_newtasks.py`, `summarize_newtasks.py`, or `summarize_gen2.py`) was put on the cluster (file time `09:20:10`, before the outputs of Step 3 at `09:20:43`) by the working session that also wrote the registered script, and executed in Slurm job `8532` (`gpu-2-vm`, `2026-12-13T09:20:11Z`) immediately after `summarize_gen3_newtasks.py`. It found **`0` mismatches** across all `54` rows of `gen3_newtasks_per_task.csv`, `54` rows of `gen3_newtasks_episodes.csv`, `6` rows of `gen3_newtasks_replies.csv`, `2` rows of `gen3_newtasks_tests.csv`, and `gen3_newtasks_summary.json`.
- **Files added alongside this report:**
  - [`gen3_newtasks_summary.json`](gen3_newtasks_summary.json)
  - [`gen3_newtasks_per_task.csv`](gen3_newtasks_per_task.csv)
  - [`gen3_newtasks_tests.csv`](gen3_newtasks_tests.csv)
  - [`gen3_newtasks_episodes.csv`](gen3_newtasks_episodes.csv)
  - [`gen3_newtasks_replies.csv`](gen3_newtasks_replies.csv)
- **Qualifiers:** All caveats under "What will not be claimed" in [`GEN3-NEWTASKS.md`](GEN3-NEWTASKS.md) apply unchanged: this comparison was registered after Gen-0 and Gen-1 results on the 27 tasks were known, tasks within plan groups are variants of one another (`window-close+` and `door-close+` carry opposing weights under `T1` on `Qwen3.5-9B`), and neither model establishes an overall difference between Gen-3 and Gen-1 across the 27 STAY tasks (`not established` for `Qwen3.5-9B`, `no difference shown` for `Gemma-4-E4B-it`).

---

## Record added after commit `59b5824`

Times are UTC on `2026-12-13`.

**A second recomputation, without sight of the result.** Two agents were each given the raw episode records of the six run roots and the definitions of the tests, and no access to the registered script, to its output, to this file or to the repository; each wrote its own code. Each returned 746 values that the registered script also reports: for every model and task the successes under Gen-0, Gen-1 and Gen-3, `d_t`, the discordant pairs and the group; the 54 rows of the episode comparison; per model the totals, `T1`, `T2` and `T3` with the Holm values, the three raw tests against Gen-0, the invalid replies and steps of both arms, the totals on the position and same-text tasks and the reading. No value differs from the files of Step 3, and the two agree with each other. One of them computed `T1` and `T2` a second time by enumerating every sign assignment and `T3` with exact integers, with no difference. Both found 540 finished episodes in each of the six run roots, the registered program hash and commit in all 1,080 Gen-3 episodes, no reply that contains `<think>` or `</think>`, 200 of 200 identical pairs per model on the same-text tasks and 340 of 340 pairs that differ first in the prompt on the position tasks. The five tables in this folder are byte-identical to the output of Step 3 on the cluster.

**A check of the registered script on stored runs.** At `08:45`, while the two jobs were running and before any success count of Gen-3 on these tasks had been read, a copy of the registered script (`b254d5f90ebd`) was run on stored runs with the roles shifted by one program: the stored Gen-1 runs in the place of "Gen-3" and the stored Gen-0 runs in the place of "Gen-1" (Slurm job `8530`; the hash constants, the reference counts, the commit check and the same-text rule were replaced for this run). It reproduced the published numbers of `EXTENSION-NEWTASKS-RESULTS.md`: Qwen3.5-9B 235 against 187, `T1` 0.2513 (Holm 0.5025), `T2` 0.0005 (0.0010), `T3` 0.0006; Gemma-4-E4B-it 165 against 141, `T1` 0.4568 (0.5025), `T2` 0.0082 (0.0082), `T3` 0.0353; "not established" twice.

**An overwrite and its repair.** Two working sessions prepared this comparison in parallel. Between `08:37` and `08:40` the second session copied its own draft over three files in `gen3_check/` on the cluster: `summarize_gen3_newtasks.py`, `tests/test_summarize_gen3_newtasks.py` and `g3n_standin_test.sh`. At `08:43` the first two were restored from commit `0deb6a7`; their sha256 values (`b254d5f90ebd`, `d5b90088a4a7`) were checked then and again after the runs, so Step 3 ran the registered script. The cluster copy of the stand-in script of job `8522` was not restored. The jobs `8523` and `8524` do not use any of these files. Slurm jobs `8527` to `8529` belong to that draft; they read stored Gen-0 and Gen-1 runs only.
