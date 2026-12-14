# Three-Replicate Evaluation Results: `Qwen4-35B-A3B-FP8` on the 27 External Meta-World Tasks

Results for the pre-registered run [`QWEN4-REPLICATES.md`](QWEN4-REPLICATES.md), extending the single-run (`r1`) `Qwen4-35B-A3B-FP8` evaluation to **`n = 3` independent replicates** (`r1` stored + `r2`, `r3` new = `1,620` episodes per arm, `4,860` episodes total across `Gen-0`, `Gen-1`, `Gen-3`) across all `27` external `STAY` tasks (`20` `BED` layouts per task) on **`gpu-1-vm`**.

## Part 1: Pre-Score Audit & Fixed Analysis Plan (Committed Before Reading Any Scores)

- **Registration commits:**
  - `r1` stored (`8539–8541`): `38015030d08ef0f5e74e76c69eea65cbc621d193` (`NEWTASKS-LARGER-MODELS.md`)
  - `r2` & `r3` new (`8548–8553`, `NEW_CODE_COMMIT`): `8d547c17384a69016b17d42fe777ff1a353d2510` (`QWEN4-REPLICATES.md`)
- **Fixed analysis script:** `scripts/learned-feedback-eval/summarize_qwen4_replicates.py` (`sha256`: `b826ef3cd055...`, unit tests `tests/test_summarize_qwen4_replicates.py` `ec8f6052cc83` `3/3` pass pre-submission)
- **Fixed summary command:**
  ```bash
  PYTHONPATH=.:gen3_check PYTHONDONTWRITEBYTECODE=1 python3 gen3_check/summarize_qwen4_replicates.py \
    --runs runs_newtasks \
    --expect-commit 8d547c17384a69016b17d42fe777ff1a353d2510 \
    --out q4rep_out
  ```
- **Fixed Holm family & inference specification (`alpha = 0.05`):**
  - Co-primary `Q1` (`Gen-1` vs. `Gen-0`) and co-primary `Q2` (`Gen-3` vs. `Gen-1`), Holm-adjusted over `{Q1, Q2}` separately for `T1` (exact two-sided task sign-flip on $D_t = \sum_{s,r}(y_{\text{new},t,s,r} - y_{\text{old},t,s,r})$ across `27` tasks) and `T2` (exact two-sided layout sign-flip on $L_s$ across `20` layouts), plus `T3` (exact two-sided McNemar on per-`(task, seed)` majority vote `>= 2/3` across `540` pairs).
  - Same-text defect guard checks all `9` cross-arm `(Gen-3, Gen-1)` replicate pairs and `9` within-arm replicate pairs across the `10` same-text tasks (`200` pairs each).

### Submission Hashes & Snapshot Integrity

- `submit_qwen4_replicates.sh` (`sha256`: `40a471a78f6feb77bf01d4027c906e4e39a7cee485d22f52c218a60ef12da2ca`)
- Feedback & environment snapshots (`sha256` prefix): `feedback_mw.py` `88c72993b4fc`, `feedback_mw_gen1.py` `5356fb6a3d51`, `feedback_mw_gen3.py` `3450d61bfd17`, `run_vllm_meta.py` `098bf0e319d6`, `run_vllm_eval_ext.sbatch` `0d4ce0543efb`, `mw_env.py` `f7477fd3bf02`, `mw_feedback/*.py + knowledge_mw/*.json` tree `248deefa5ea5`.

### Slurm Job Accounting (`sacct`, Node `gpu-1-vm`)

| Job ID | Name | Arm | State | Exit | Start (UTC) | End (UTC) | Elapsed | Node |
|---:|---|---|---|---:|---:|---:|---:|---|
| `8539` | `tlf-new-q4-35b-gen0` | `Gen-0 r1` | `COMPLETED` | `0:0` | `2026-12-13T09:30:36` | `2026-12-13T11:12:41` | `01:42:05` | `gpu-1-vm` |
| `8540` | `tlf-new-q4-35b-gen1` | `Gen-1 r1` | `COMPLETED` | `0:0` | `2026-12-13T11:12:41` | `2026-12-13T13:03:22` | `01:50:41` | `gpu-1-vm` |
| `8541` | `tlf-new-q4-35b-gen3` | `Gen-3 r1` | `COMPLETED` | `0:0` | `2026-12-13T13:03:22` | `2026-12-13T14:53:27` | `01:50:05` | `gpu-1-vm` |
| `8548` | `tlf-q4-rep2-gen0` | `Gen-0 r2` | `COMPLETED` | `0:0` | `2026-12-13T16:17:24` | `2026-12-13T17:57:00` | `01:39:36` | `gpu-1-vm` |
| `8549` | `tlf-q4-rep2-gen1` | `Gen-1 r2` | `COMPLETED` | `0:0` | `2026-12-13T17:57:01` | `2026-12-13T19:48:55` | `01:51:54` | `gpu-1-vm` |
| `8550` | `tlf-q4-rep2-gen3` | `Gen-3 r2` | `COMPLETED` | `0:0` | `2026-12-13T19:48:55` | `2026-12-13T21:40:21` | `01:51:26` | `gpu-1-vm` |
| `8551` | `tlf-q4-rep3-gen0` | `Gen-0 r3` | `COMPLETED` | `0:0` | `2026-12-13T21:40:21` | `2026-12-13T23:20:32` | `01:40:11` | `gpu-1-vm` |
| `8552` | `tlf-q4-rep3-gen1` | `Gen-1 r3` | `COMPLETED` | `0:0` | `2026-12-13T23:20:32` | `2026-12-14T01:10:20` | `01:49:48` | `gpu-1-vm` |
| `8553` | `tlf-q4-rep3-gen3` | `Gen-3 r3` | `COMPLETED` | `0:0` | `2026-12-14T01:10:20` | `2026-12-14T03:01:37` | `01:51:17` | `gpu-1-vm` |

Total Slurm wall time: **`10:44:12` (`10.74` new GPU-hours)** for `r2 + r3` (`8548–8553`), and **`16:07:03` (`16.12` GPU-hours)** across all `9` runs (`r1 + r2 + r3`). All `9` stderr logs have `0` tracebacks/errors.

### Step 2 Pre-Score Audit (`q4rep_finalcheck.sh`, Slurm `8575` on `gpu-1-vm`, Zero Scores)

All `9` runs served on **`vLLM 0.35.0rc1.dev290+gf8d351340`** on `gpu-1-vm` with `default_chat_template_kwargs: {'enable_thinking': False}`, `max_steps = 30`, `temperature = 0.0`, `max_tokens = 256`, `feedback_mode = program`, `feedback_level = facts`, `eval_style = team`, `invalid_fallback = hold_position`, `instruction_source = program`, and **`ALL_9_KNOWLEDGE_IDENTICAL = True`** (`27` per-task `knowledge_*` files):

| Run Root | Commit | Program SHA | Eps | Finished | Steps | Invalid (Share) | `<think>` | Prompt Tokens | Compl. Tokens | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4-35b-gen0` (`r1`) | `38015030` | `88c72993b4fc` | `540/540` | `540` | `8,572` | `52` (`0.61%`) | `0` | `33,060,170` | `650,385` | `5,911.3` |
| `qwen4-35b-gen1` (`r1`) | `38015030` | `5356fb6a3d51` | `540/540` | `540` | `9,031` | `69` (`0.76%`) | `0` | `36,844,686` | `716,091` | `6,473.1` |
| `qwen4-35b-gen3` (`r1`) | `38015030` | `3450d61bfd17` | `540/540` | `540` | `8,909` | `86` (`0.97%`) | `0` | `35,666,385` | `724,039` | `6,438.5` |
| `qwen4-35b-gen0-r2` | `8d547c17` | `88c72993b4fc` | `540/540` | `540` | `8,289` | `43` (`0.52%`) | `0` | `31,060,550` | `630,728` | `5,805.8` |
| `qwen4-35b-gen1-r2` | `8d547c17` | `5356fb6a3d51` | `540/540` | `540` | `8,921` | `62` (`0.69%`) | `0` | `36,124,652` | `726,982` | `6,539.4` |
| `qwen4-35b-gen3-r2` | `8d547c17` | `3450d61bfd17` | `540/540` | `540` | `9,036` | `83` (`0.92%`) | `0` | `36,702,143` | `712,759` | `6,512.2` |
| `qwen4-35b-gen0-r3` | `8d547c17` | `88c72993b4fc` | `540/540` | `540` | `8,363` | `42` (`0.50%`) | `0` | `32,231,127` | `634,894` | `5,831.8` |
| `qwen4-35b-gen1-r3` | `8d547c17` | `5356fb6a3d51` | `540/540` | `540` | `8,666` | `52` (`0.60%`) | `0` | `34,792,436` | `717,211` | `6,415.0` |
| `qwen4-35b-gen3-r3` | `8d547c17` | `3450d61bfd17` | `540/540` | `540` | `9,039` | `80` (`0.89%`) | `0` | `36,579,392` | `717,639` | `6,510.1` |

Pre-score gate: **PASS** (`<think> = 0`, `invalid <= 0.97%` well under `5%`, `finished = 100%`, `ALL_9_KNOWLEDGE_IDENTICAL = True`).

---
