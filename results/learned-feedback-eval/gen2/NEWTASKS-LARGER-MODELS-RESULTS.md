# Larger-model evaluation on the 27 external Meta-World tasks: results

Registration: [`NEWTASKS-LARGER-MODELS.md`](NEWTASKS-LARGER-MODELS.md) (`CODE_COMMIT`: `38015030d08ef0f5e74e76c69eea65cbc621d193`, adding `summarize_newtasks_larger.py` sha256 `fe969c31c6e0` for `feedback_mw.py` `88c72993b4fc`, `feedback_mw_gen1.py` `5356fb6a3d51`, and `feedback_mw_gen3.py` `3450d61bfd17`). This file has two parts. The first part (Holm family, jobs, submission hashes, and Step 2 pre-score audit checks) is committed before any success count of these six arms is read; the results are added after that commit.

## Holm family

`--models qwen3.8-27b,qwen4-35b`

Determined from Slurm accounting, run roots, `meta.json`, `steps.jsonl` `<think>` scan, and server logs only (`2026-12-13T15:07:00Z`, before any success count or summary output was opened): both `Qwen3.8-27B-FP8` (`gpu-8-vm`, vLLM `0.34.0`) and `Qwen4-35B-A3B-FP8` (`gpu-1-vm`, vLLM `0.35.0rc1.dev290+gf8d351340`) completed all three arms (`Gen-0`, `Gen-1`, `Gen-3`) cleanly with `540/540` expected `(task, seed)` episodes finished normally per arm, matching program hashes, `code_commit = 38015030d08ef0f5e74e76c69eea65cbc621d193`, `enable_thinking = False`, and `0` `<think>` replies. Neither model was dropped or unfinished. Co-primary Holm adjustment applies over `--models qwen3.8-27b,qwen4-35b` separately for Q1 (`Gen-1 vs. Gen-0`: `T1`, `T2`) and Q2 (`Gen-3 vs. Gen-1`: `T1`, `T2`), with `T3` raw; a 4-comparison Holm adjustment across `{Q1, Q2} × {qwen3.8-27b, qwen4-35b}` (`T1`, `T2`) is additionally computed descriptively.

## Jobs & submission hashes

Times are UTC on `2026-12-13`. All six jobs ran once on their registered nodes via `gen3_check/submit_newtasks_larger.sh` (sha256 `59d903f141205ed98baa24a3ed92a6dc6a12901899e0edc5617f0795eb4dfdae`); there was no resubmission (`RESUME=1`) and no void run.

- Cluster hashes printed immediately prior to submission (`2026-12-13T09:30:33Z`):
  - `098bf0e319d6  run_vllm_meta.py` (registered evaluator, commit `6909491`)
  - `ba2e4daae4c8  run_vllm_eval.sbatch`
  - `0d4ce0543efb  run_vllm_eval_ext.sbatch`
  - `88c72993b4fc  feedback_mw.py`
  - `5356fb6a3d51  feedback_mw_gen1.py`
  - `3450d61bfd17  feedback_mw_gen3.py`
  - `f7477fd3bf02  mw_env.py`
  - `248deefa5ea5` tree of `mw_feedback/*.py` (9 files) and `knowledge_mw/*.json` (50 files)

| Arm | Slurm id | Name | State | Started (UTC) | Ended (UTC) | Elapsed | Node |
|---|---|---|---|---|---|---|---|
| `B0` (`27B` Gen-0) | `8536` | `tlf-new-q38-27b-gen0` | `COMPLETED 0:0` | `09:30:33` | `11:41:19` | `02:10:46` | `gpu-8-vm` |
| `B1` (`27B` Gen-1) | `8537` | `tlf-new-q38-27b-gen1` | `COMPLETED 0:0` | `11:41:19` | `13:22:33` | `01:41:14` | `gpu-8-vm` |
| `B3` (`27B` Gen-3) | `8538` | `tlf-new-q38-27b-gen3` | `COMPLETED 0:0` | `13:22:33` | `15:06:34` | `01:44:01` | `gpu-8-vm` |
| `C0` (`35B` Gen-0) | `8539` | `tlf-new-q4-35b-gen0` | `COMPLETED 0:0` | `09:30:36` | `11:12:41` | `01:42:05` | `gpu-1-vm` |
| `C1` (`35B` Gen-1) | `8540` | `tlf-new-q4-35b-gen1` | `COMPLETED 0:0` | `11:12:41` | `13:03:22` | `01:50:41` | `gpu-1-vm` |
| `C3` (`35B` Gen-3) | `8541` | `tlf-new-q4-35b-gen3` | `COMPLETED 0:0` | `13:03:22` | `14:53:27` | `01:50:05` | `gpu-1-vm` |

Total GPU time: `5:36:01` (`5.60` GPU-hours) on `gpu-8-vm` + `5:22:51` (`5.38` GPU-hours) on `gpu-1-vm` = `10:58:52` (`10.98` GPU-hours).

## Pre-score checks of the six arms (Step 2)

Read at `2026-12-13T15:07:00Z` on `gpu-2-vm` (`gen3_check/nlm_finalcheck.sh 8536 8537 8538 8539 8540 8541` + `ext_infra_check.py`) from Slurm accounting, server/job logs, `meta.json`, `steps.jsonl` `<think>` scan, and non-score `summary.json` fields only. Zero success counts were read for this table.

| Model (Arm) | Job | Node | Episodes finished normally | Steps | Invalid replies (share) | `<think>` replies | Prompt tokens | Completion tokens | Eval wall (s) | vLLM, `enable_thinking` | Program sha256 | `code_commit` |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `Qwen3.8-27B-FP8` (`Gen-0`) | `8536` | `gpu-8-vm` | `540 of 540` | `11,191` | `0 (0.00%)` | `0` | `46,390,322` | `276,498` | `7,706.6` (`14.27`/ep) | `0.34.0`, `False` | `88c72993b4fc` | `38015030` |
| `Qwen3.8-27B-FP8` (`Gen-1`) | `8537` | `gpu-8-vm` | `540 of 540` | `8,454` | `3 (0.04%)` | `0` | `33,163,487` | `210,613` | `5,936.2` (`10.99`/ep) | `0.34.0`, `False` | `5356fb6a3d51` | `38015030` |
| `Qwen3.8-27B-FP8` (`Gen-3`) | `8538` | `gpu-8-vm` | `540 of 540` | `8,720` | `1 (0.01%)` | `0` | `34,538,914` | `216,347` | `6,102.5` (`11.30`/ep) | `0.34.0`, `False` | `3450d61bfd17` | `38015030` |
| `Qwen4-35B-A3B-FP8` (`Gen-0`) | `8539` | `gpu-1-vm` | `540 of 540` | `8,572` | `52 (0.61%)` | `0` | `33,060,170` | `650,385` | `5,911.3` (`10.95`/ep) | `0.35.0rc1.dev290`, `False` | `88c72993b4fc` | `38015030` |
| `Qwen4-35B-A3B-FP8` (`Gen-1`) | `8540` | `gpu-1-vm` | `540 of 540` | `9,031` | `69 (0.76%)` | `0` | `36,844,686` | `716,091` | `6,473.1` (`11.99`/ep) | `0.35.0rc1.dev290`, `False` | `5356fb6a3d51` | `38015030` |
| `Qwen4-35B-A3B-FP8` (`Gen-3`) | `8541` | `gpu-1-vm` | `540 of 540` | `8,909` | `86 (0.97%)` | `0` | `35,666,385` | `724,039` | `6,438.5` (`11.92`/ep) | `0.35.0rc1.dev290`, `False` | `3450d61bfd17` | `38015030` |

- Every arm holds all `27` STAY tasks × `20` registered BED seeds (`401, 403-421`), `max_steps = 30`, `temperature = 0.0`, `max_tokens = 256`, `history_len = all`, `invalid_fallback = hold_position`, `feedback_level = facts`, `0` stderr traceback/error lines (`4` stderr lines per job).
- Non-default `vllm serve` arguments match the registered settings for each model (`enable_thinking: False`, `max_model_len: 32768`, `gpu_memory_utilization: 0.88`, `max_num_seqs: 16`; and for `Qwen4-35B-A3B-FP8` additionally `trust_remote_code: True`, `enable_prefix_caching: True`, `kv_cache_dtype: 'fp8'`, `enable_flashinfer_autotune: False`, `language_model_only: True`, `indexer_kv_dtype='fp8'`), differing across arms only in `port` and `served_model_name`.
- All six run roots contain identical `27` knowledge-file copies (`knowledge_llf-metaworld-*-v2_*.json`) and the matching program snapshot (`feedback_program_88c72993b4fc.py`, `feedback_program_5356fb6a3d51.py`, `feedback_program_3450d61bfd17.py`).

---

## Results (`summarize_newtasks_larger.py`, `fe969c31c6e0`)

Run once after commit `33b3cd6` (`Slurm` job `8544` on `gpu-2-vm`, `2026-12-13T15:09:34Z`, exit status `0`, `--runs runs_newtasks --models qwen3.8-27b,qwen4-35b --expect-commit 38015030d08ef0f5e74e76c69eea65cbc621d193`). Same-text pairs with prompt differing first: **`0`** (`outcome: complete`). Blind standalone recomputation (`independent_recompute_nlm.py`, sha256 `e590911ecc3b`, written before this run) passed in the same Slurm job with `1,075` checks and **`0` mismatches**.

### Co-primary Q1: `Gen-1` against `Gen-0` (`27` STAY tasks × `20` layouts = `540` pairs per model)

| Model | Gen-0 | Gen-1 | `sum d_t` (1-0) | Only Gen-1 / Only Gen-0 | Tasks `d_t` up / down / eq | T1 `p` (Holm 2) | T2 `p` (Holm 2) | T3 `p` (raw) | Invalid replies (Gen-0, Gen-1) | Reading |
|---|---:|---:|---:|---:|---|---|---|---|---|---|
| `Qwen3.8-27B-FP8` | 236/540 | 350/540 | +114 | 154 / 40 | 16 / 3 / 8 | 0.0011 (0.0022) | 0.0000 (0.0000) | 0.0000 | 0 (0.00%), 3 (0.04%) | **established** |
| `Qwen4-35B-A3B-FP8` | 362/540 | 346/540 | -16 | 81 / 97 | 10 / 14 / 3 | 0.5372 (0.5372) | 0.2252 (0.2252) | 0.2608 | 52 (0.61%), 69 (0.76%) | **no difference shown** |

- **Fixed sentences (primary test T1 = exact task-level sign-flip; T2 = layout-level sign-flip; T3 = exact two-sided McNemar; Holm over `--models qwen3.8-27b,qwen4-35b`):**
  - **`Qwen3.8-27B-FP8`:** `26` of `27` tasks have any success under either program, `19` tasks have $d_t \neq 0$ (`16` up, `3` down), invalid-reply share is `0.00%` (`0/11,191`) in `Gen-0` and `0.04%` (`3/8,454`) in `Gen-1`. `T1`: `sum d_t = +114`, `p = 0.001076` (`Holm 2 = 0.002151`); `T2`: `20` layouts, `sum diff = +114`, `p = 0.000002` (`Holm 2 = 0.000004`); `T3`: `154` only Gen-1 and `40` only Gen-0, `p = 0.000000`. All three tests and both 2-model Holm adjustments are below `0.05` and concordant. Reading: **`established`**: on these 27 tasks (dial-turn removed in the earlier readiness check) Gen-1 solved 350 of 540 episodes against 236 for Gen-0 (T1, T2 below 0.05 raw and after Holm, T3 below 0.05); the Gen-1 text solved more. Gen-1 solved more episodes on 16 tasks and fewer on 3 tasks (8 tasks equal). This says nothing about other tasks.
  - **`Qwen4-35B-A3B-FP8`:** `27` of `27` tasks have any success under either program, `24` tasks have $d_t \neq 0$ (`10` up, `14` down), invalid-reply share is `0.61%` (`52/8,572`) in `Gen-0` and `0.76%` (`69/9,031`) in `Gen-1`. `T1`: `sum d_t = -16`, `p = 0.537172` (`Holm 2 = 0.537172`); `T2`: `p = 0.225235` (`Holm 2 = 0.225235`); `T3`: `81` only Gen-1 and `97` only Gen-0, `p = 0.260829`. None of the tests is below `0.05`. Reading: **`no difference shown`**.

### Co-primary Q2: `Gen-3` against `Gen-1` (`27` STAY tasks × `20` layouts = `540` pairs per model)

| Model | Gen-1 | Gen-3 | `sum d_t` (3-1) | Only Gen-3 / Only Gen-1 | Tasks `d_t` up / down / eq | T1 `p` (Holm 2) | T2 `p` (Holm 2) | T3 `p` (raw) | Invalid replies (Gen-1, Gen-3) | Reading |
|---|---:|---:|---:|---:|---|---|---|---|---|---|
| `Qwen3.8-27B-FP8` | 350/540 | 340/540 | -10 | 20 / 30 | 3 / 7 / 17 | 0.4258 (0.7126) | 0.1803 (0.3606) | 0.2026 | 3 (0.04%), 1 (0.01%) | **no difference shown** |
| `Qwen4-35B-A3B-FP8` | 346/540 | 358/540 | +12 | 62 / 50 | 11 / 9 / 7 | 0.3563 (0.7126) | 0.3047 (0.3606) | 0.2986 | 69 (0.76%), 86 (0.97%) | **no difference shown** |

- **Fixed sentences:**
  - **`Qwen3.8-27B-FP8`:** `25` of `27` tasks have any success under either program, `10` tasks have $d_t \neq 0$ (`3` up, `7` down), invalid-reply share is `0.04%` (`3/8,454`) in `Gen-1` and `0.01%` (`1/8,720`) in `Gen-3`. `T1`: `sum d_t = -10`, `p = 0.425781` (`Holm 2 = 0.712559`); `T2`: `p = 0.180298` (`Holm 2 = 0.360596`); `T3`: `20` only Gen-3 and `30` only Gen-1, `p = 0.202639`. None of the tests is below `0.05`. Reading: **`no difference shown`**.
  - **`Qwen4-35B-A3B-FP8`:** `27` of `27` tasks have any success under either program, `20` tasks have $d_t \neq 0$ (`11` up, `9` down), invalid-reply share is `0.76%` (`69/9,031`) in `Gen-1` and `0.97%` (`86/8,909`) in `Gen-3`. `T1`: `sum d_t = +12`, `p = 0.356279` (`Holm 2 = 0.712559`); `T2`: `p = 0.304688` (`Holm 2 = 0.360596`); `T3`: `62` only Gen-3 and `50` only Gen-1, `p = 0.298593`. None of the tests is below `0.05`. Reading: **`no difference shown`**.

### Descriptive 4-comparison Holm adjustment (`{Q1, Q2} × {models}`)

| Model | Comparison | Raw T1 `p` | Joint Holm 4 T1 `p` | Raw T2 `p` | Joint Holm 4 T2 `p` | Raw T3 `p` | Reading |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3.8-27B-FP8` | Q1 (`Gen-1 vs. Gen-0`) | 0.001076 | 0.004303 | 0.000002 | 0.000008 | 0.000000 | **established** |
| `Qwen3.8-27B-FP8` | Q2 (`Gen-3 vs. Gen-1`) | 0.425781 | 1.000000 | 0.180298 | 0.540894 | 0.202639 | **no difference shown** |
| `Qwen4-35B-A3B-FP8` | Q1 (`Gen-1 vs. Gen-0`) | 0.537172 | 1.000000 | 0.225235 | 0.540894 | 0.260829 | **no difference shown** |
| `Qwen4-35B-A3B-FP8` | Q2 (`Gen-3 vs. Gen-1`) | 0.356279 | 1.000000 | 0.304688 | 0.540894 | 0.298593 | **no difference shown** |

Six-decimal exact values for all primary and joint tests are stored in [`newtasks_larger_tests.csv`](newtasks_larger_tests.csv).

### Secondary & descriptive comparisons (outside the primary Holm families)

- **`Gen-3` against `Gen-0` (`27` STAY tasks, raw unadjusted p-values only):**
  - `Qwen3.8-27B-FP8`: `340/540` vs. `236/540` (`145` only Gen-3, `41` only Gen-0, `sum d_t = +104`; raw `T1 p = 0.002872`, `T2 p = 0.000002`, `T3 p = 0.000000`).
  - `Qwen4-35B-A3B-FP8`: `358/540` vs. `362/540` (`78` only Gen-3, `82` only Gen-0, `sum d_t = -4`; raw `T1 p = 0.902312`, `T2 p = 0.809814`, `T3 p = 0.812616`).

- **Episode trace & determinism comparison (`Gen-3` against `Gen-1`, [`newtasks_larger_episodes.csv`](newtasks_larger_episodes.csv)):**
  - `Qwen3.8-27B-FP8`: on the `10` `same text` tasks (`200` pairs), **`200/200` identical throughout** (`0` prompt-first, **`0` `reply_first`**, `0` length-only; `0` Gen-3 only, `0` Gen-1 only). On the `17` `position` tasks (`340` pairs), `340/340` differed first in the prompt (`0` reply-first; `20` Gen-3 only, `30` Gen-1 only).
  - `Qwen4-35B-A3B-FP8`: on the `10` `same text` tasks (`200` pairs), only `67/200` were identical throughout, **`133/200` (`66.5%`) diverged first in the model reply under identical prompts** (`0` prompt-first, `0` length-only; `11` solved Gen-3 only vs. `11` solved Gen-1 only). On the `17` `position` tasks (`340` pairs), `340/340` differed first in the prompt (`0` reply-first; `51` solved Gen-3 only vs. `39` solved Gen-1 only).

### Successes by task and plan group: `Qwen3.8-27B-FP8`

Source: [`newtasks_larger_per_task.csv`](newtasks_larger_per_task.csv). `*` = fails the older `bench_all_seeds1-100.txt` gate; `+` = snapshot in `mw_results/frozen` at `f3e39d1`. In `bench_all_startpose_sticky.txt`, `pick-out-of-hole`, `plate-slide-back`, and `plate-slide-back-side` fail the gate.

| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | `d_t` (1-0) | only 1 / only 0 | `d_t` (3-1) | only 3 / only 1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| no position stage | `reach-wall+` | same text | 20/20 | 20/20 | 20/20 | +0 | 0 / 0 | +0 | 0 / 0 |
| no position stage | `bin-picking*` | same text | 13/20 | 14/20 | 14/20 | +1 | 4 / 3 | +0 | 0 / 0 |
| no position stage | `shelf-place` | same text | 8/20 | 7/20 | 7/20 | -1 | 4 / 5 | +0 | 0 / 0 |
| no position stage | `pick-out-of-hole*` | same text | 0/20 | 0/20 | 0/20 | +0 | 0 / 0 | +0 | 0 / 0 |
| no position stage | `peg-insert-side+` | same text | 0/20 | 1/20 | 1/20 | +1 | 1 / 0 | +0 | 0 / 0 |
| push plan | `push-back+` | same text | 19/20 | 19/20 | 19/20 | +0 | 1 / 1 | +0 | 0 / 0 |
| push plan | `sweep` | same text | 4/20 | 9/20 | 9/20 | +5 | 7 / 2 | +0 | 0 / 0 |
| push plan | `sweep-into` | same text | 19/20 | 19/20 | 19/20 | +0 | 1 / 1 | +0 | 0 / 0 |
| push plan | `plate-slide*` | position | 11/20 | 11/20 | 11/20 | +0 | 1 / 1 | +0 | 0 / 0 |
| push plan | `plate-slide-back*` | same text | 0/20 | 15/20 | 15/20 | +15 | 15 / 0 | +0 | 0 / 0 |
| push plan | `plate-slide-side*` | position | 20/20 | 20/20 | 19/20 | +0 | 0 / 0 | -1 | 0 / 1 |
| push plan | `plate-slide-back-side*` | same text | 8/20 | 0/20 | 0/20 | -8 | 0 / 8 | +0 | 0 / 0 |
| push plan | `coffee-push*` | position | 1/20 | 10/20 | 10/20 | +9 | 9 / 0 | +0 | 2 / 2 |
| press plan | `button-press+` | position | 17/20 | 20/20 | 20/20 | +3 | 3 / 0 | +0 | 0 / 0 |
| press plan | `button-press-topdown-wall+` | position | 12/20 | 20/20 | 20/20 | +8 | 8 / 0 | +0 | 0 / 0 |
| press plan | `button-press-wall+` | position | 12/20 | 20/20 | 20/20 | +8 | 8 / 0 | +0 | 0 / 0 |
| press plan | `coffee-button+` | position | 13/20 | 14/20 | 17/20 | +1 | 6 / 5 | +3 | 3 / 0 |
| press plan | `handle-press*+` | position | 3/20 | 20/20 | 20/20 | +17 | 17 / 0 | +0 | 0 / 0 |
| press plan | `handle-press-side*+` | position | 20/20 | 20/20 | 19/20 | +0 | 0 / 0 | -1 | 0 / 1 |
| linear plan | `window-open+` | position | 9/20 | 19/20 | 18/20 | +10 | 10 / 0 | -1 | 1 / 2 |
| linear plan | `window-close+` | position | 1/20 | 7/20 | 9/20 | +6 | 7 / 1 | +2 | 3 / 1 |
| linear plan | `handle-pull` | position | 2/20 | 12/20 | 4/20 | +10 | 11 / 1 | -8 | 1 / 9 |
| linear plan | `handle-pull-side*+` | position | 5/20 | 3/20 | 1/20 | -2 | 2 / 4 | -2 | 1 / 3 |
| rotate plan | `door-close+` | position | 6/20 | 20/20 | 20/20 | +14 | 14 / 0 | +0 | 0 / 0 |
| rotate plan | `door-lock` | position | 5/20 | 12/20 | 11/20 | +7 | 11 / 4 | -1 | 2 / 3 |
| rotate plan | `faucet-open` | position | 8/20 | 8/20 | 6/20 | +0 | 4 / 4 | -2 | 2 / 4 |
| rotate plan | `faucet-close` | position | 0/20 | 10/20 | 11/20 | +10 | 10 / 0 | +1 | 5 / 4 |

| Plan / Subset | Tasks | Gen-0 | Gen-1 | Gen-3 | `sum d_t` (1-0) | `sum d_t` (3-1) |
|---|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 41/100 | 42/100 | 42/100 | +1 | +0 |
| push plan | 8 | 82/160 | 103/160 | 102/160 | +21 | -1 |
| press plan | 6 | 77/120 | 114/120 | 116/120 | +37 | +2 |
| linear plan | 4 | 17/80 | 41/80 | 32/80 | +24 | -9 |
| rotate plan | 4 | 19/80 | 50/80 | 48/80 | +31 | -2 |
| subset: `position` | 17 | 145/340 | 246/340 | 236/340 | +101 | -10 |
| subset: `same text` | 10 | 91/200 | 104/200 | 104/200 | +13 | +0 |
| **all** | **27** | **236/540** | **350/540** | **340/540** | **+114** | **-10** |

### Successes by task and plan group: `Qwen4-35B-A3B-FP8`

| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | `d_t` (1-0) | only 1 / only 0 | `d_t` (3-1) | only 3 / only 1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| no position stage | `reach-wall+` | same text | 20/20 | 20/20 | 20/20 | +0 | 0 / 0 | +0 | 0 / 0 |
| no position stage | `bin-picking*` | same text | 1/20 | 1/20 | 0/20 | +0 | 1 / 1 | -1 | 0 / 1 |
| no position stage | `shelf-place` | same text | 10/20 | 12/20 | 15/20 | +2 | 4 / 2 | +3 | 3 / 0 |
| no position stage | `pick-out-of-hole*` | same text | 15/20 | 9/20 | 8/20 | -6 | 0 / 6 | -1 | 0 / 1 |
| no position stage | `peg-insert-side+` | same text | 9/20 | 4/20 | 5/20 | -5 | 2 / 7 | +1 | 4 / 3 |
| push plan | `push-back+` | same text | 16/20 | 15/20 | 16/20 | -1 | 1 / 2 | +1 | 1 / 0 |
| push plan | `sweep` | same text | 7/20 | 9/20 | 6/20 | +2 | 5 / 3 | -3 | 0 / 3 |
| push plan | `sweep-into` | same text | 19/20 | 15/20 | 14/20 | -4 | 0 / 4 | -1 | 0 / 1 |
| push plan | `plate-slide*` | position | 10/20 | 16/20 | 15/20 | +6 | 8 / 2 | -1 | 2 / 3 |
| push plan | `plate-slide-back*` | same text | 14/20 | 13/20 | 14/20 | -1 | 0 / 1 | +1 | 1 / 0 |
| push plan | `plate-slide-side*` | position | 20/20 | 19/20 | 18/20 | -1 | 0 / 1 | -1 | 1 / 2 |
| push plan | `plate-slide-back-side*` | same text | 16/20 | 2/20 | 2/20 | -14 | 0 / 14 | +0 | 2 / 2 |
| push plan | `coffee-push*` | position | 7/20 | 9/20 | 7/20 | +2 | 7 / 5 | -2 | 5 / 7 |
| press plan | `button-press+` | position | 18/20 | 19/20 | 18/20 | +1 | 2 / 1 | -1 | 0 / 1 |
| press plan | `button-press-topdown-wall+` | position | 11/20 | 19/20 | 19/20 | +8 | 8 / 0 | +0 | 1 / 1 |
| press plan | `button-press-wall+` | position | 12/20 | 19/20 | 19/20 | +7 | 8 / 1 | +0 | 1 / 1 |
| press plan | `coffee-button+` | position | 18/20 | 20/20 | 20/20 | +2 | 2 / 0 | +0 | 0 / 0 |
| press plan | `handle-press*+` | position | 17/20 | 16/20 | 18/20 | -1 | 3 / 4 | +2 | 3 / 1 |
| press plan | `handle-press-side*+` | position | 16/20 | 19/20 | 19/20 | +3 | 4 / 1 | +0 | 1 / 1 |
| linear plan | `window-open+` | position | 16/20 | 16/20 | 18/20 | +0 | 4 / 4 | +2 | 3 / 1 |
| linear plan | `window-close+` | position | 14/20 | 16/20 | 16/20 | +2 | 3 / 1 | +0 | 2 / 2 |
| linear plan | `handle-pull` | position | 11/20 | 10/20 | 5/20 | -1 | 4 / 5 | -5 | 3 / 8 |
| linear plan | `handle-pull-side*+` | position | 9/20 | 7/20 | 10/20 | -2 | 5 / 7 | +3 | 6 / 3 |
| rotate plan | `door-close+` | position | 15/20 | 13/20 | 18/20 | -2 | 3 / 5 | +5 | 6 / 1 |
| rotate plan | `door-lock` | position | 19/20 | 12/20 | 17/20 | -7 | 1 / 8 | +5 | 6 / 1 |
| rotate plan | `faucet-open` | position | 11/20 | 9/20 | 11/20 | -2 | 4 / 6 | +2 | 6 / 4 |
| rotate plan | `faucet-close` | position | 11/20 | 7/20 | 10/20 | -4 | 2 / 6 | +3 | 5 / 2 |

| Plan / Subset | Tasks | Gen-0 | Gen-1 | Gen-3 | `sum d_t` (1-0) | `sum d_t` (3-1) |
|---|---:|---:|---:|---:|---:|---:|
| no position stage | 5 | 55/100 | 46/100 | 48/100 | -9 | +2 |
| push plan | 8 | 109/160 | 98/160 | 92/160 | -11 | -6 |
| press plan | 6 | 92/120 | 112/120 | 113/120 | +20 | +1 |
| linear plan | 4 | 50/80 | 49/80 | 49/80 | -1 | +0 |
| rotate plan | 4 | 56/80 | 41/80 | 56/80 | -15 | +15 |
| subset: `position` | 17 | 235/340 | 246/340 | 258/340 | +11 | +12 |
| subset: `same text` | 10 | 127/200 | 100/200 | 100/200 | -27 | +0 |
| **all** | **27** | **362/540** | **346/540** | **358/540** | **-16** | **+12** |

### Reply counts & arithmetic-free description

Source: [`newtasks_larger_replies.csv`](newtasks_larger_replies.csv).

| Model | Program | Replies | No Action label | Clipped | Invalid | Steps | Arith replies (first / any ep) | `code_commit` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `Qwen3.8-27B-FP8` | Gen-0 | 11,191 | 11,191 | 472 | 0 | 11,191 | 0 (0 / 0) | `38015030` |
| `Qwen3.8-27B-FP8` | Gen-1 | 8,454 | 8,454 | 128 | 3 | 8,454 | 0 (0 / 0) | `38015030` |
| `Qwen3.8-27B-FP8` | Gen-3 | 8,720 | 8,719 | 127 | 1 | 8,720 | 0 (0 / 0) | `38015030` |
| `Qwen4-35B-A3B-FP8` | Gen-0 | 8,572 | 7,517 | 682 | 52 | 8,572 | 0 (0 / 0) | `38015030` |
| `Qwen4-35B-A3B-FP8` | Gen-1 | 9,031 | 7,715 | 834 | 69 | 9,031 | 0 (0 / 0) | `38015030` |
| `Qwen4-35B-A3B-FP8` | Gen-3 | 8,909 | 7,643 | 973 | 86 | 8,909 | 0 (0 / 0) | `38015030` |

- Both `Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8` had **`0` arithmetic replies** across all six arms under `scan()` (`arith_free_first = 540/540` and `arith_free_any = 540/540`, so arithmetic-free totals match the full totals above for both Q1 and Q2).
- Invalid-reply rates stayed below the `5%` threshold across every arm (`0.00%`–`0.04%` for `Qwen3.8-27B-FP8`; `0.61%`–`0.97%` for `Qwen4-35B-A3B-FP8`).

## Blind independent recomputation & artifacts

- **Order of reading Step 4:** Before Step 3 (`summarize_newtasks_larger.py`) ran, a standalone verification script (`independent_recompute_nlm.py`, importing only Python's standard library and none of `summarize_newtasks_larger.py`, `summarize_newtasks.py`, `summarize_gen2.py`, `summarize_models.py`, or `newtasks_bed.py`) was written blindly on the cluster and executed in Slurm job `8544` (`gpu-2-vm`, `2026-12-13T15:09:34Z`) immediately after `summarize_newtasks_larger.py`. It found **`0` mismatches across `1,075` checks** covering `newtasks_larger_summary.json`, all `54` rows of `newtasks_larger_per_task.csv`, `4` rows of `newtasks_larger_tests.csv`, `54` rows of `newtasks_larger_episodes.csv`, and `6` rows of `newtasks_larger_replies.csv`.
- **Files added alongside this report:**
  - [`newtasks_larger_summary.json`](newtasks_larger_summary.json)
  - [`newtasks_larger_per_task.csv`](newtasks_larger_per_task.csv)
  - [`newtasks_larger_tests.csv`](newtasks_larger_tests.csv)
  - [`newtasks_larger_episodes.csv`](newtasks_larger_episodes.csv)
  - [`newtasks_larger_replies.csv`](newtasks_larger_replies.csv)
- **What will not be claimed:** All caveats under "What will not be claimed" in [`NEWTASKS-LARGER-MODELS.md`](NEWTASKS-LARGER-MODELS.md) apply unchanged:
  - No extrapolation beyond `Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8`, these `27` STAY tasks, these `20` layouts, or `facts` level.
  - No cross-node or cross-environment causal inference between `Qwen3.8-27B-FP8` (`gpu-8-vm`, `vLLM 0.34.0`) and `Qwen4-35B-A3B-FP8` (`gpu-1-vm`, `vLLM 0.35.0rc1.dev290`).
  - `Qwen4-35B-A3B-FP8` single-run comparisons (`n = 1` rollout per episode) must be read alongside its measured run-to-run variation (`133/200` `same_text_reply_first_pairs` under identical `Gen-3` vs. `Gen-1` prompts) and registered parser behavior (`run_vllm_meta.py` `098bf0e319d6`).

