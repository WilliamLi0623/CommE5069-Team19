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
