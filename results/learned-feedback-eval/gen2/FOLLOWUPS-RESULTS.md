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

## Part 2: Verified Results, Descriptive Breakdowns, and Blind Recomputation

### Step 4 & Step 5 Verification Record

- **Summary script execution:** Ran [`summarize_followups.py`](../../../scripts/learned-feedback-eval/summarize_followups.py) once on `watgpu` CPU allocation (`--models gemma-4-e4b,qwen3.5-9b --comparisons fa,fb1,fb2,fc`) after Part 1 commit `39f1cec496550fae0c6809bbf506c014d3c2f9cc`.
- **Generated machine-readable outputs:** [`followups_summary.json`](followups_summary.json), [`followups_tests.csv`](followups_tests.csv), [`followups_per_task.csv`](followups_per_task.csv), [`followups_resources.csv`](followups_resources.csv), [`followups_fc_plan_groups.csv`](followups_fc_plan_groups.csv).
- **Raw record archive (`followups_records.tgz`):** packed all `runs_followups/`, `sft_teacher27b/`, and `ckpt/*-teacher27b-lora/sft_info.json` (`sha256`: `25db12c93a309c5a3bdd772f299171c734b8e8d4997a7433529a8a543580747e`).
- **Independent blind recomputation:** Two standalone stdlib-only scripts written prior to Step 4 (`recompute_followups_A.py`, `recompute_followups_B.py`) were executed against the raw records on `watgpu` (`--base .`) after a 1-line runtime fix in each script (`recompute_followups_A.py`: variadic `join(base, *ps)`, original `sha256` `e07979bab911` -> patched `47778a5c39cf`; `recompute_followups_B.py`: `c.get("reading") != "not_read"`, original `sha256` `2cec1069f3d3` -> patched `8d4acece7a59`). A three-way referee cross-check across `summarize_followups.py`, `out_A.json`, and `out_B.json` checked **`1,087` assertions with `0` mismatches**.

### Executive Summary of Confirmatory Readings (`alpha = 0.05`, Holm `m = 2` per comparison)

| Experiment | Comparison (`New` vs `Old`) | Model | Pairs | New / Old | Diff | `T1` raw (`Holm`) | `T2` raw (`Holm`) | `T3` only-new/old (`p`) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **F-A** | `m32_sft + Gen-1` vs `m32_sft (none)` | `Gemma-4-E4B-it` | `540` | `243` / `399` | `-156` | `0.0011` (`0.0021`) | `0.0000` (`0.0000`) | `50 / 206` (`0.0000`) | **established: fewer** |
| **F-A** | `m32_sft + Gen-1` vs `m32_sft (none)` | `Qwen3.5-9B` | `540` | `336` / `433` | `-97` | `0.0098` (`0.0098`) | `0.0000` (`0.0000`) | `36 / 133` (`0.0000`) | **established: fewer** |
| **F-B1** | `27B-taught SFT` vs `Program-taught SFT` | `Gemma-4-E4B-it` | `540` | `238` / `399` | `-161` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `22 / 183` (`0.0000`) | **established: fewer** |
| **F-B1** | `27B-taught SFT` vs `Program-taught SFT` | `Qwen3.5-9B` | `540` | `259` / `433` | `-174` | `0.0005` (`0.0005`) | `0.0000` (`0.0000`) | `26 / 200` (`0.0000`) | **established: fewer** |
| **F-B2** | `27B-taught SFT` vs `Untrained (none)` | `Gemma-4-E4B-it` | `540` | `238` / `145` | `+93` | `0.0199` (`0.0199`) | `0.0000` (`0.0000`) | `147 / 54` (`0.0000`) | **established: more** |
| **F-B2** | `27B-taught SFT` vs `Untrained (none)` | `Qwen3.5-9B` | `540` | `259` / `146` | `+113` | `0.0082` (`0.0164`) | `0.0000` (`0.0000`) | `168 / 55` (`0.0000`) | **established: more** |
| **F-C** | `Gen-4` vs `Gen-1` (20 fresh layouts) | `Gemma-4-E4B-it` | `540` | `154` / `146` | `+8` | *(desc `0.1875`)* | `0.3181` (`0.3181`) | `18 / 10` (`0.1849`) | **no difference shown** |
| **F-C** | `Gen-4` vs `Gen-1` (20 fresh layouts) | `Qwen3.5-9B` | `540` | `252` / `218` | `+34` | *(desc `0.1650`)* | `0.0002` (`0.0005`) | `69 / 35` (`0.0011`) | **established: more** |

*(Exact unrounded p-values in [`followups_tests.csv`](followups_tests.csv) and [`followups_summary.json`](followups_summary.json). Holm adjustment uses `m = 2` models within each comparison separately; no cross-comparison adjustment is applied across the 8 readings.)*

---

### F-A: Adding `Gen-1` Facts Text at Test Time to the Program-Taught Student

Adding `Gen-1` `Feedback:` text at test time to the student checkpoints trained without feedback text **reduces** overall success on both models (`Gemma-4-E4B-it`: `399 -> 243/540`, `4 up / 22 down / 1 eq`, `T1 Holm = 0.0021`, `T2 Holm = 0.0000`, `T3 = 1.14e-23`; `Qwen3.5-9B`: `433 -> 336/540`, `4 up / 17 down / 6 eq`, `T1 Holm = 0.0098`, `T2 Holm = 0.0000`, `T3 = 2.81e-14`).

- **Covered `24` tasks (`480` eps, descriptive) vs. `3` excluded constant-start tasks (`60` eps, descriptive):**
  - On the `24` tasks included in student training, unseen test-time `Feedback:` lines hurt strongly (`Gemma`: `399 -> 212/480`, `-187`; `Qwen`: `433 -> 321/480`, `-112`).
  - On the `3` constant-start tasks excluded from student training (`plate-slide-back`, `plate-slide-side`, `plate-slide-back-side`), test-time `Gen-1` text rescued episodes where the no-text student had `0/60`: `Gemma` `0 -> 31/60` (`+15` `plate-slide-side`, `+16` `plate-slide-back-side`), `Qwen` `0 -> 15/60` (`+15` `plate-slide-side`).

---

### F-B: Distilling `Qwen3.8-27B-FP8` (`Gen-1 facts`) vs. Program-Taught SFT (`B1`) and Untrained Base (`B2`)

- **Confirmatory comparisons (`27 STAY` × `20 BED`, `540` pairs):**
  - **`F-B1` (`27B-taught` vs `Program-taught`):** Established **fewer** for both models (`Gemma`: `238` vs `399`, `3 up / 19 down / 5 eq`, `T1 Holm = 0.000045`, `T2 Holm = 0.000004`, `T3 = 8.81e-33`; `Qwen`: `259` vs `433`, `1 up / 19 down / 7 eq`, `T1 Holm = 0.000546`, `T2 Holm = 0.000004`, `T3 = 1.90e-34`).
  - **`F-B2` (`27B-taught` vs `Untrained none, team`):** Established **more** for both models (`Gemma`: `238` vs `145`, `13 up / 8 down / 6 eq`, `T1 Holm = 0.019949`, `T2 Holm = 0.000004`, `T3 = 3.86e-11`; `Qwen`: `259` vs `146`, `17 up / 5 down / 5 eq`, `T1 Holm = 0.016397`, `T2 Holm = 0.000004`, `T3 = 1.70e-14`).

- **Teacher training coverage & `Covered-24` / `Const-Start-3` breakdown (descriptive):**

| Model | Subset | Eps | `27B-taught SFT` | `Program-taught SFT` | `Untrained (none)` |
|---|---|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `Covered-24` (`22/24` teacher demos) | `480` | `236` (`49.2%`) | `399` (`83.1%`) | `145` (`30.2%`) |
| `Gemma-4-E4B-it` | `Const-Start Excluded-3` (`0` demos) | `60` | `2` (`3.3%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `Qwen3.5-9B` | `Covered-24` (`22/24` teacher demos) | `480` | `239` (`49.8%`) | `433` (`90.2%`) | `146` (`30.4%`) |
| `Qwen3.5-9B` | `Const-Start Excluded-3` (`0` demos) | `60` | `20` (`33.3%`) | `0` (`0.0%`) | `0` (`0.0%`) |

*(Note: The `27B` teacher solved `395/640` training pairs across `28/32` tasks—`294/480` on `22/24` covered `STAY` tasks with `0/20` on `pick-out-of-hole` and `peg-insert-side`, plus `101/160` on `6/8` `Original 8` tasks with `0/20` on `drawer-open` and `door-open`—yielding `2,797` assistant turns vs `4,479` from `640/640` for the program teacher. Notably, `qwen3.5-9b` `t27b` solved `20/20` on unseen `plate-slide-back-side`, whereas `m32_sft` solved `0/20`. In the `27B` dataset, `2` of `2,797` kept assistant steps had actions extracted from prose rather than a clean vector (`kept_steps_not_clean_vector = 2`); `dropped_too_long = 0`.)*

- **Descriptive comparison vs. the `27B` `Gen-1` teacher (`350/540`) and vs. untrained small model with `Gen-1` text (`165` / `235`):**
  - Both distilled students remain below the `27B` `Gen-1` teacher (`350/540` on `gpu-8-vm`): `Gemma` `238` vs `350` (`-112`, `T1 = 0.0117`, `T2 = 1.91e-6`, `T3 = 1.92e-14`), `Qwen` `259` vs `350` (`-91`, `T1 = 0.0276`, `T2 = 1.91e-6`, `T3 = 1.85e-11`).
  - Against the untrained small model with `Gen-1` text: `Gemma` `238` vs `165` (`+73`, `15 up / 7 down`, `T1 = 0.0886`, `T2 = 3.05e-5`, `T3 = 1.79e-6`); `Qwen` `259` vs `235` (`+24`, `13 up / 12 down`, `T1 = 0.5630`, `T2 = 0.2146`, `T3 = 0.1309`).

---

### F-C: Per-Model Program Selection (`Gen-4` vs `Gen-1` on `20` Fresh Layout Seeds)

- **Same-text repeatability gate:**
  - `Gemma-4-E4B-it` (`21` same-text tasks = `420` pairs, threshold `> 8` differing or `prompt_first > 0`): **`0/420` differing**, `prompt_first = 0`, `reply_first = 0`, `identical = 420` (**PASS**).
  - `Qwen3.5-9B` (`14` same-text tasks = `280` pairs, threshold `> 5` differing or `prompt_first > 0`): **`0/280` differing**, `prompt_first = 0`, `reply_first = 0`, `identical = 280` (**PASS**).
- **Confirmatory reading (`27` tasks × `20` fresh layouts = `540` pairs):**
  - `Gemma-4-E4B-it` (`Gen-4` switches `{press}` to `Gen-3`): `154` vs `146` (`+8`, `4 up / 2 down / 21 eq`, `T2 raw/Holm = 0.3181`, `T3 = 18/10 p = 0.1849`) -> **`no difference shown`**.
  - `Qwen3.5-9B` (`Gen-4` switches `{push, press, linear}` to `Gen-3`): `252` vs `218` (`+34`, `7 up / 4 down / 16 eq`, `15` of `20` layouts nonzero, `T2 raw = 0.000244`, `T2 Holm = 0.000488`, `T3 = 69/35 p = 0.001109`) -> **`established: more`** on these `27` tasks and `20` fresh layouts.
- **Start-observation collision sensitivity (side-by-side descriptive per `FOLLOWUPS.md`):**

| Model | Scope | Tasks | Pairs | `Gen-4` | `Gen-1` | Diff | `T2` raw | `T3` raw (`only_g4 / only_g1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Gemma-4-E4B-it` | Full `27` tasks | `27` | `540` | `154` | `146` | `+8` | `0.3181` | `0.1849` (`18 / 10`) |
| `Gemma-4-E4B-it` | Excl. `plate-slide-side` | `26` | `520` | `153` | `145` | `+8` | `0.3181` | `0.1849` (`18 / 10`) |
| `Gemma-4-E4B-it` | Excl. all `3` const-start | `24` | `480` | `147` | `139` | `+8` | `0.3181` | `0.1849` (`18 / 10`) |
| `Qwen3.5-9B` | Full `27` tasks | `27` | `540` | `252` | `218` | `+34` | `0.0002` | `0.0011` (`69 / 35`) |
| `Qwen3.5-9B` | Excl. `plate-slide-side` | `26` | `520` | `232` | `202` | `+30` | `0.0007` | `0.0035` (`65 / 35`) |
| `Qwen3.5-9B` | Excl. all `3` const-start | `24` | `480` | `209` | `179` | `+30` | `0.0007` | `0.0035` (`65 / 35`) |

- **Per-plan-group breakdown (`followups_fc_plan_groups.csv`, `Gen-4` vs `Gen-1`):**
  - `Gemma-4-E4B-it`: `press` (changed, `6` tasks / `120` pairs) **`47` vs `39` (`+8`, `18/10`)**; all unchanged groups `0` diff (`no position stage` `29/29`, `push plan` `40/40`, `linear plan` `31/31`, `rotate plan` `7/7`).
  - `Qwen3.5-9B`: `push plan` (`160` pairs, `3` pos-stage tasks changed: `34` vs `27`) **`82` vs `75` (`+7`, `14/7`)**; `press plan` (`120` pairs, changed) **`71` vs `67` (`+4`, `25/21`)**; `linear plan` (`80` pairs, changed) **`35` vs `12` (`+23`, `30/7`, driven by `window-close` `+20`)**; unchanged groups `0` diff (`no position stage` `32/32`, `rotate plan` `32/32`).

---

### Resource Usage of New Arms (`followups_resources.csv`)

| Model | Arm | Solved / `540` | Steps | Invalid | Prompt Tokens | Completion Tokens | Total Tokens | Eval Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `fa_new` (`m32+gen1`) | `243` | `10,586` | `0` | `41,416,065` | `328,153` | `41,744,218` | `3,902.3` |
| `Gemma-4-E4B-it` | `fb_new` (`t27b_sft`) | `238` | `10,558` | `0` | `19,108,848` | `327,298` | `19,436,146` | `3,747.9` |
| `Gemma-4-E4B-it` | `fc_g1` (`Gen-1 fresh`) | `146` | `13,060` | `0` | `60,690,252` | `325,586` | `61,015,838` | `4,430.7` |
| `Gemma-4-E4B-it` | `fc_g4` (`Gen-4 fresh`) | `154` | `12,857` | `0` | `59,565,688` | `319,945` | `59,885,633` | `4,352.8` |
| `Qwen3.5-9B` | `fa_new` (`m32+gen1`) | `336` | `8,206` | `0` | `28,764,119` | `254,386` | `29,018,505` | `4,058.9` |
| `Qwen3.5-9B` | `fb_new` (`t27b_sft`) | `259` | `10,383` | `0` | `19,376,411` | `321,873` | `19,698,284` | `4,940.8` |
| `Qwen3.5-9B` | `fc_g1` (`Gen-1 fresh`) | `218` | `11,246` | `0` | `51,801,128` | `277,830` | `52,078,958` | `4,665.1` |
| `Qwen3.5-9B` | `fc_g4` (`Gen-4 fresh`) | `252` | `10,295` | `0` | `46,210,198` | `256,653` | `46,466,851` | `4,361.3` |

---

### Caveats & Corrections Recorded From Pre-Completion Audit (`REVIEW-FINDINGS.md`)

1. **Teacher selection phrasing in [`FOLLOWUPS.md`](FOLLOWUPS.md):** The registration text called `Qwen3.8-27B-FP8` with `Gen-1` facts (`350/540`) *"the strongest in-context configuration we have"*. That wording was inaccurate: on the `27` tasks and `20` bed layouts, `Qwen4-35B` scored `362/540` under `Gen-0` and `358/540` under `Gen-3` (exceeding `350/540`); `27B` was higher only under `Gen-1` text (`350` vs `346`) and was selected because it runs reproducibly at `temperature = 0` on `vLLM 0.34.0` (whereas `Qwen4-35B` ran on an earlier server build and was non-repeatable across repeated identical runs).
2. **Prose-parsed teacher actions:** Across the `2,797` assistant turns in `sft_teacher27b_32tasks.jsonl`, **`2`** steps had their `[x, y, z, g]` action parsed from prose rather than a clean 4-element vector (`kept_steps_not_clean_vector = 2`).
3. **Node difference for teacher runs:** Teacher demonstration runs (`8598`, `8599`) executed on `gpu-1-vm`, whereas the stored `350/540` `27B` `Gen-1` run used only for descriptive context executed on `gpu-8-vm`; teacher demonstrations enter only as SFT training data.
4. **Cross-comparison multiplicity:** Holm correction (`m = 2`) is applied per comparison (`F-A`, `F-B1`, `F-B2`, `F-C`) across the two small models, not jointly across all `8` confirmatory readings.
5. **Scope limits:** All `F-A` conclusions apply only to adding `Gen-1` `facts` text at test time to checkpoints trained without feedback text; `F-B` compares the two teachers as they exist (`395/640` vs `640/640` demos, where the `27B` teacher read `Gen-1` program text); `F-C` tests per-model selection only on fresh layouts of the same `27` tasks (`T1` is descriptive only, not consistent across tasks even for `Qwen3.5-9B`).

