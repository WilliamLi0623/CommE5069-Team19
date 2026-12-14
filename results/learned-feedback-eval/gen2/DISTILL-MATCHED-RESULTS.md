# Matched-Coverage 32-Task Distillation Evaluation Results (`Gemma-4-E4B-it` and `Qwen3.5-9B`)

Results for the pre-registered run [`DISTILL-MATCHED.md`](DISTILL-MATCHED.md), evaluated across all `27` external `STAY` tasks (`20` `BED` layouts per task = `540` paired episodes per arm) and `Original 8` (`30` `DEV` layouts per task = `240` episodes per arm for matched-32 SFT checkpoints) on **`gpu-8-vm`**.

## Part 1: Pre-Score Audit & Fixed Holm Family (Committed Before Reading Any Scores)

- **Registration commit (`NEW_CODE_COMMIT`):** `8d547c17384a69016b17d42fe777ff1a353d2510`
- **Fixed analysis script:** `scripts/learned-feedback-eval/summarize_distill_matched.py` (`sha256`: `11fa9b3526f9...`, unit tests `tests/test_summarize_distill_matched.py` `4313f53e96f9` `2/2` pass pre-submission)
- **Fixed summary command:**
  ```bash
  PYTHONPATH=.:gen3_check PYTHONDONTWRITEBYTECODE=1 python gen3_check/summarize_distill_matched.py \
    --runs runs_distill_matched --facts-runs runs_newtasks \
    --models gemma-4-e4b,qwen3.5-9b \
    --expect-commit 8d547c17384a69016b17d42fe777ff1a353d2510 \
    --out dm_out
  ```
- **Fixed Holm multiplicity families (`alpha = 0.05`):**
  - **D-Q1 family (`Matched-32 SFT` vs. `Unmatched-8 SFT` on `27 STAY`, `multiturn_sft` under `none`):** `--models gemma-4-e4b,qwen3.5-9b` (`m = 2`, adjusted separately across `T1` task sign-flip, `T2` layout sign-flip, `T3` exact McNemar).
  - **D-Q2 family (`Matched-32 SFT none` vs. stored `Gen-1 facts` on `27 STAY`):** `--models gemma-4-e4b,qwen3.5-9b` (`m = 2`, adjusted separately across `T1`, `T2`, `T3`).
  - `COVERED_24` (`480` eps excluding the `3` constant-start tasks `plate-slide-back`, `plate-slide-side`, `plate-slide-back-side`), `CONCORDANT_3`, `Matched-32 SFT vs. Base none`, `Gen-0/Gen-3 facts`, and `Original 8` (`Seen-2` vs. `Unseen-6`) are reported descriptively as pre-registered.

### Submission Hashes & Dataset Provenance

- `submit_distill_matched.sh` (`sha256`: `e448746bf067810b1f053f94ce7eced412794062df5e2fbf95a5152d3be70636`)
- `sft_matched/sft_matched_32tasks.jsonl` (`sha256` prefix: `bb458a8de268`): `640` episodes across `32` tasks (`8/8` `Original 8` + `24/27` `STAY` × `20` eps), `4,479` assistant turns, `oracle_fail = 0`, `eval_overlap = 0` (`3` constant-start tasks excluded per Option A).
- Tracked runtime scripts (`sha256` prefix): `run_vllm_meta.py` `098bf0e319d6`, `run_vllm_eval.sbatch` `ba2e4daae4c8`, `run_lora_train.sbatch` `2deed15c9861`, `distill_lora.py` `6df90c22f550`, `mw_env.py` `f7477fd3bf02`.

### Slurm Job Accounting (`sacct`, Node `gpu-8-vm`)

| Job ID | Name | State | Exit | Start (UTC) | End (UTC) | Elapsed | Node |
|---:|---|---|---|---:|---:|---:|---|
| `8554` | `tlf-sft-e4b-m32` | `COMPLETED` | `0:0` | `2026-12-13T16:13:09` | `2026-12-13T17:15:08` | `01:01:59` | `gpu-8-vm` |
| `8555` | `tlf-dm-e4b-m32-27` | `COMPLETED` | `0:0` | `2026-12-13T17:15:08` | `2026-12-13T17:59:29` | `00:44:21` | `gpu-8-vm` |
| `8556` | `tlf-dm-e4b-m32-o8` | `COMPLETED` | `0:0` | `2026-12-13T17:59:29` | `2026-12-13T18:14:35` | `00:15:06` | `gpu-8-vm` |
| `8557` | `tlf-sft-q9b-m32` | `COMPLETED` | `0:0` | `2026-12-13T18:14:35` | `2026-12-13T20:11:59` | `01:57:24` | `gpu-8-vm` |
| `8558` | `tlf-dm-q9b-m32-27` | `COMPLETED` | `0:0` | `2026-12-13T20:11:59` | `2026-12-13T21:02:48` | `00:50:49` | `gpu-8-vm` |
| `8559` | `tlf-dm-q9b-m32-o8` | `COMPLETED` | `0:0` | `2026-12-13T21:02:49` | `2026-12-13T21:21:59` | `00:19:10` | `gpu-8-vm` |
| `8560` | `tlf-dm-e4b-u8-27` | `COMPLETED` | `0:0` | `2026-12-13T21:21:59` | `2026-12-13T22:33:11` | `01:11:12` | `gpu-8-vm` |
| `8561` | `tlf-dm-q9b-u8-27` | `COMPLETED` | `0:0` | `2026-12-13T22:33:11` | `2026-12-14T00:05:11` | `01:32:00` | `gpu-8-vm` |
| `8562` | `tlf-dm-e4b-none-27` | `COMPLETED` | `0:0` | `2026-12-14T00:05:11` | `2026-12-14T01:11:56` | `01:06:45` | `gpu-8-vm` |
| `8563` | `tlf-dm-q9b-none-27` | `COMPLETED` | `0:0` | `2026-12-14T01:11:56` | `2026-12-14T02:39:40` | `01:27:44` | `gpu-8-vm` |

Total Slurm wall time for Track 2 (`8554–8563`): `10:26:30` (`10.44` GPU-hours: `2.99` GPUh training + `7.45` GPUh evaluation).

### Step 2 SFT Training Check (`sft_info.json`)

| Checkpoint | Slurm Job | Train / Val Ex | Dropped | LoRA Modules (r/alpha) | Trainable / Total Params | `val_loss` Before -> After | Train Seconds |
|---|---|---:|---:|---|---:|---:|---:|
| `ckpt/gemma-4-e4b-matched32-lora` | `8554` | `3,987` / `492` | `0` | `258` (`16`/`32`) | `34,881,536` / `7,975,982,368` | `0.5861` -> `0.0400` | `3,517.89` |
| `ckpt/qwen3.5-9b-matched32-lora` | `8557` | `3,987` / `492` | `0` | `176` (`16`/`32`) | `36,962,304` / `9,446,776,048` | `0.3742` -> `0.0328` | `6,876.65` |

Both training runs had `enable_thinking = False`, `epochs = 2.0`, `optimizer_steps = 500`, `lr = 1e-4`, and `0` stderr tracebacks (logs recorded one non-fatal PyTorch `CUDACachingAllocator` soft retry warning during training before completing `500/500` steps with `rc=0`).

### Step 2 Pre-Score Evaluation Audit (`dm_finalcheck.sh`, Slurm `8572` on `gpu-8-vm`, Zero Scores)

All `8` evaluation runs served on **`vLLM 0.34.0`** with `default_chat_template_kwargs: {'enable_thinking': False}`, `temperature = 0.0`, `max_tokens = 256`, `max_steps = 30`, `history_len = all`, `feedback_mode = none`, and `code_commit = 8d547c17384a69016b17d42fe777ff1a353d2510`:

| Run Dir | Eval Style | Eps | Finished | Steps | Invalid | `<think>` | Prompt Tokens | Compl. Tokens | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma-4-e4b-m32-stay27` | `multiturn_sft` | `540/540` | `540` | `6,921` | `0` | `0` | `9,592,101` | `214,497` | `2,478.9` |
| `gemma-4-e4b-m32-orig8` | `multiturn_sft` | `240/240` | `240` | `2,235` | `0` | `0` | `2,340,858` | `69,285` | `795.2` |
| `qwen3.5-9b-m32-stay27` | `multiturn_sft` | `540/540` | `540` | `6,079` | `0` | `0` | `7,632,073` | `188,449` | `2,917.4` |
| `qwen3.5-9b-m32-orig8` | `multiturn_sft` | `240/240` | `240` | `2,152` | `0` | `0` | `2,229,240` | `66,712` | `1,029.8` |
| `gemma-4-e4b-u8-stay27` | `multiturn_sft` | `540/540` | `540` | `11,404` | `0` | `0` | `21,055,812` | `353,524` | `4,078.7` |
| `qwen3.5-9b-u8-stay27` | `multiturn_sft` | `540/540` | `540` | `10,996` | `0` | `0` | `20,692,588` | `340,888` | `5,310.7` |
| `gemma-4-e4b-none-stay27` | `team` | `540/540` | `540` | `12,691` | `0` | `0` | `27,340,969` | `316,715` | `3,816.6` |
| `qwen3.5-9b-none-stay27` | `team` | `540/540` | `540` | `12,895` | `0` | `0` | `27,919,676` | `311,785` | `5,131.1` |

Pre-score gate: **PASS** (`invalid = 0`, `<think> = 0`, `finished = 100%`, `code_commit` and `vLLM 0.34.0` clean).

---
