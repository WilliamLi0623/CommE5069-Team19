# Three Follow-Up Experiments Results (`Gemma-4-E4B-it` and `Qwen3.5-9B`)

Results for the pre-registered follow-up experiments [`FOLLOWUPS.md`](FOLLOWUPS.md) (`F-A`, `F-B1`, `F-B2`, `F-C`) across the `27` external `STAY` tasks for `Gemma-4-E4B-it` and `Qwen3.5-9B` on nodes `gpu-1-vm` and `gpu-8-vm`.

## Part 1: Pre-Read Audit, Training Checks, and Locked Reading List (Committed Before Reading Evaluated Outcomes)

- **Registration commit (`CODE_COMMIT`):** `eebee1e6b9e9466c6698c6b0b6c9cf22c5d15f8a` (submitted `2026-12-14T13:46:58Z`)
- **Fixed analysis script:** `scripts/learned-feedback-eval/summarize_followups.py` (`commit 61beccc5f1f5d0137808ed7a21d423ebb5e4b728`, `sha256` `518aaf565c795b06daa7dd41ade1c5ba09a9f39c3776afd0b56651ebc03baa0e`; unit tests `tests/test_summarize_followups.py` `3/3` pass pre-completion)
- **Step 3 precheck & Step 4 analysis command:**
  ```bash
  PYTHONPATH="claude_eval:gen3_check:gen3_check/followups:." \
    python gen3_check/followups/summarize_followups.py \
    --runs runs_followups --distill-runs runs_distill_matched --facts-runs runs_newtasks \
    --sft-info-dir ckpt --expect-commit eebee1e6b9e9466c6698c6b0b6c9cf22c5d15f8a \
    --models gemma-4-e4b,qwen3.5-9b --comparisons fa,fb1,fb2,fc --out gen3_check/followups/out
  ```

### Slurm Job Accounting (`sacct`, Approved Cap `<= 20.00` GPU-hours)

| Job | Slurm ID | Name | Node | State | Exit | Elapsed | Allocation |
|---|---|---|---:|---|---|---:|---|
| `T1` | `8598` | `tlf-fu-t27-stay` | `gpu-1-vm` | `COMPLETED` | `0:0` | `02:06:27` | `1 GPU` (`8` CPU, `64G`) |
| `T2` | `8599` | `tlf-fu-t27-orig` | `gpu-1-vm` | `COMPLETED` | `0:0` | `00:37:06` | `1 GPU` (`8` CPU, `64G`) |
| `B` | `8600` | `tlf-fu-build` | `gpu-8-vm` | `COMPLETED` | `0:0` | `00:00:38` | `CPU` (`4` CPU, `16G`) |
| `D1` | `8601` | `tlf-fu-sft-e4b` | `gpu-1-vm` | `COMPLETED` | `0:0` | `00:42:19` | `1 GPU` (`8` CPU, `64G`) |
| `D2` | `8602` | `tlf-fu-sft-q9b` | `gpu-1-vm` | `COMPLETED` | `0:0` | `01:17:58` | `1 GPU` (`8` CPU, `64G`) |
| `G1` | `8603` | `tlf-fu-c-e4b-g1` | `gpu-1-vm` | `COMPLETED` | `0:0` | `01:18:06` | `1 GPU` (`8` CPU, `64G`) |
| `G4` | `8604` | `tlf-fu-c-e4b-g4` | `gpu-1-vm` | `COMPLETED` | `0:0` | `01:15:28` | `1 GPU` (`8` CPU, `64G`) |
| `A1` | `8605` | `tlf-fu-a-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:09:21` | `1 GPU` (`8` CPU, `64G`) |
| `A2` | `8606` | `tlf-fu-a-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:11:12` | `1 GPU` (`8` CPU, `64G`) |
| `Q1` | `8607` | `tlf-fu-c-q9b-g1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:19:59` | `1 GPU` (`8` CPU, `64G`) |
| `Q4` | `8608` | `tlf-fu-c-q9b-g4` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:14:58` | `1 GPU` (`8` CPU, `64G`) |
| `E1` | `8609` | `tlf-fu-b-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:06:27` | `1 GPU` (`8` CPU, `64G`) |
| `E2` | `8610` | `tlf-fu-b-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:25:45` | `1 GPU` (`8` CPU, `64G`) |

Total GPU wall time across the 12 GPU jobs (`8598`, `8599`, `8601–8610`): **`53,106` s (`14:45:06` = `14.75` GPU-hours)**, within the `20.00` GPU-hour cap; all jobs ran on `gpu-1-vm` and `gpu-8-vm` only.

### Post-Completion File Hash Verification

Re-hashing all entries in `gen3_check/followups/submit_hashes.txt` after the last job completed (`2026-12-15T00:54Z`) matched `19/19` tracked files plus the `248deefa5ea5` `mw_feedback/*.py` + `knowledge_mw/*.json` tree hash with `0` mismatches:

- `gen3_check/followups/submit_followups.sh` `f17fbcf0571e...` (`f17fbcf0571e8291566cc02a79e81549099846c1b8585f3ac1c81ee4c08969e8`)
- `run_vllm_meta.py` `098bf0e319d6`, `run_vllm_eval.sbatch` `ba2e4daae4c8`, `run_lora_train.sbatch` `2deed15c9861`, `distill_lora.py` `6df90c22f550`, `mw_env.py` `f7477fd3bf02`, `feedback_mw.py` `88c72993b4fc`, `feedback_mw_gen1.py` `5356fb6a3d51`, `feedback_mw_gen3.py` `3450d61bfd17`, `feedback_mw_gen4_q9b.py` `eed2e580d5c6`, `feedback_mw_gen4_e4b.py` `8d003cfdb967`, `build_teacher_sft.py` `7d0a0aad715d`, `followups_build.sbatch` `839a34ead9df`, `fresh_layout_seeds.py` `79f4e4216518`, `sft_matched/sft_matched_32tasks.jsonl` `bb458a8de268`
- Base SFT checkpoints reused unchanged for F-A: `ckpt/gemma-4-e4b-matched32-lora` (`sft_info.json` `cd013c1d77ac`, `model.safetensors` `16c66b4e0d6a`), `ckpt/qwen3.5-9b-matched32-lora` (`sft_info.json` `2277c928c9b2`, `model.safetensors` `b8685990b00c`)

### Teacher Dataset Build (`8600`) and LoRA Training Checks (`8601`, `8602`)

- **Teacher runs (`T1`, `T2`, `Qwen3.8-27B-FP8`, `eval_style = team`, `feedback_level = facts`, `feedback_mw_gen1.py` `5356fb6a3d51`, node `gpu-1-vm`):**
  - `640` listed `(task, seed)` pairs from `sft_matched_32tasks.jsonl` finished (`112` extra episodes from the union seed lists outside the `640` pairs excluded).
  - Teacher solved **`395 / 640`** pairs across **`28 / 32`** tasks, with **`0`** solved episodes dropped for an invalid reply (`294 / 480` on `22 / 24` covered `STAY` tasks, `2,169` assistant turns; `101 / 160` on `6 / 8` `Original 8` tasks, `628` assistant turns).
  - **`4` tasks with `0 / 20` teacher demonstrations:** `drawer-open`, `door-open`, `pick-out-of-hole`, `peg-insert-side`.
  - Dataset written to `sft_teacher27b/sft_teacher27b_32tasks.jsonl` (`sha256` `46113834bca7fca337c3cf1261ff29b12bf8b73afd528bb3791373fb85638bc4`, `stats.json` `e1226f2d88ee68ca3cd51355d4561808259c88731715b96a42c0c9cd3fc8bfc5`): **`395`** conversations, **`2,797`** assistant turns (`2,517` train / `280` val examples, **`0` dropped** for length on both tokenizers, `RENDER_OK` x 2), `4,935,215` training characters (`0.6596x` the `7,482,640` characters of `sft_matched_32tasks.jsonl`).
- **Student LoRA trainings (`run_lora_train.sbatch` `2deed15c9861`, `distill_lora.py` `6df90c22f550`, `enable_thinking = False`, `r = 16`, `alpha = 32`, `epochs = 2.0`, `lr = 1e-4`, `optimizer_steps = 316`):**

| Checkpoint | Job | Train / Val Ex | Dropped | LoRA Modules | Trainable / Total Params | `val_loss` Before -> After | Train Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| `ckpt/gemma-4-e4b-teacher27b-lora` | `8601` | `2,517` / `280` | `0` | `258` | `34,881,536` / `7,975,982,368` | `0.5197` -> `0.0762` | `2,361.77` |
| `ckpt/qwen3.5-9b-teacher27b-lora` | `8602` | `2,517` / `280` | `0` | `176` | `36,962,304` / `9,446,776,048` | `0.3401` -> `0.0667` | `4,436.62` |

- **Pre-read training-anomaly rule (locked before reading any evaluated episode outcome):** If a student checkpoint failed to reduce validation loss (`val_loss_after >= val_loss_before`) or failed training, its evaluation arm would be reported descriptively as a training anomaly and excluded from confirmatory reading. Both checkpoints passed cleanly (`val_loss` dropped `0.5197 -> 0.0762` for Gemma and `0.3401 -> 0.0667` for Qwen; `dropped_too_long = 0`), so no training anomaly occurred.

### Step 3 Pre-Read Evaluation Audit (`summarize_followups.py --precheck`, Zero Evaluated Scores Read)

All `8` new evaluation arms served on **`vLLM 0.34.0`** with `default_chat_template_kwargs: {'enable_thinking': False}`, `temperature = 0.0`, `max_tokens = 256`, `max_steps = 30`, `history_len = all`, and `code_commit = eebee1e6b9e9466c6698c6b0b6c9cf22c5d15f8a`:

| Model | Arm | Style | Level / Program SHA | Eps | Steps | Invalid | `<think>` | Total Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `fa_new` (`runs_followups/gemma-4-e4b-m32-gen1facts`) | `multiturn_sft` | `facts` / `5356fb6a3d51` | `540/540` | `10,586` | `0` | `0` | `41,744,218` |
| `Gemma-4-E4B-it` | `fb_new` (`runs_followups/gemma-4-e4b-t27b-stay27`) | `multiturn_sft` | `none` / `null` | `540/540` | `10,558` | `0` | `0` | `19,436,146` |
| `Gemma-4-E4B-it` | `fc_g1` (`runs_followups/gemma-4-e4b-gen1-fresh`) | `team` | `facts` / `5356fb6a3d51` | `540/540` | `13,060` | `0` | `0` | `61,015,838` |
| `Gemma-4-E4B-it` | `fc_g4` (`runs_followups/gemma-4-e4b-gen4-fresh`) | `team` | `facts` / `8d003cfdb967` | `540/540` | `12,857` | `0` | `0` | `59,885,633` |
| `Qwen3.5-9B` | `fa_new` (`runs_followups/qwen3.5-9b-m32-gen1facts`) | `multiturn_sft` | `facts` / `5356fb6a3d51` | `540/540` | `8,206` | `0` | `0` | `29,018,505` |
| `Qwen3.5-9B` | `fb_new` (`runs_followups/qwen3.5-9b-t27b-stay27`) | `multiturn_sft` | `none` / `null` | `540/540` | `10,383` | `0` | `0` | `19,698,284` |
| `Qwen3.5-9B` | `fc_g1` (`runs_followups/qwen3.5-9b-gen1-fresh`) | `team` | `facts` / `5356fb6a3d51` | `540/540` | `11,246` | `0` | `0` | `52,078,958` |
| `Qwen3.5-9B` | `fc_g4` (`runs_followups/qwen3.5-9b-gen4-fresh`) | `team` | `facts` / `eed2e580d5c6` | `540/540` | `10,295` | `0` | `0` | `46,466,851` |

*(Stored comparator arms re-verified cleanly under `--precheck`: `m32_sft` `540/540`, `0` invalid, `0` `<think>`, `9,806,598` tok E4B / `7,820,522` tok 9B; `base none` `540/540`, `0` invalid, `0` `<think>`, `27,657,684` tok E4B / `28,231,461` tok 9B.)*

### Protocol Deviation Note

On `2026-12-14` `21:53` Taipei time, while job `8605` (`tlf-fu-a-e4b`) was running, a parallel local session inspected `head -5 logs/tlf-fu-a-e4b-8605.out` and inadvertently observed success flags for `3` of the `540` evaluated episodes (`reach-wall` runs `1–3`) before switching to filtered grep on headers only. No code, registration, or Slurm job was modified as a result.

### Locked Comparison & Holm Family List for Step 4

- **Models:** `gemma-4-e4b`, `qwen3.5-9b`
- **Eligible comparisons (all `8` cells readable):** `fa`, `fb1`, `fb2`, `fc`
- **Multiplicity:** Within each comparison separately, `T1` and `T2` are Holm-adjusted across the `m = 2` models (`Gemma-4-E4B-it`, `Qwen3.5-9B`), and `T3` stays raw, matching `FOLLOWUPS.md`. No cross-comparison multiplicity correction is applied across the `8` cells (explicitly noted when interpreting individual results).
- **Explicit F-C same-text repeatability thresholds (`> 2%` or `prompt_first > 0`):** more than `8` differing binary outcomes out of `420` same-text pairs (`21` tasks) for `Gemma-4-E4B-it`, or more than `5` differing binary outcomes out of `280` same-text pairs (`14` tasks) for `Qwen3.5-9B`.

---
