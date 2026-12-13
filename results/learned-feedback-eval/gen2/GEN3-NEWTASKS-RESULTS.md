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
