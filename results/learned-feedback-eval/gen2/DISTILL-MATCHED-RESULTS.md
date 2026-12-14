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

## Part 2: Verified Results & Blind Recomputation

### Step 3 & Step 4 Verification Record

- **Cluster execution:** Slurm job `8574` (`gpu-8-vm`, no GPU, `PYTHON=/usr/bin/python3`)
- **Analyzed outputs:** [`distill_matched_summary.json`](distill_matched_summary.json), [`distill_matched_tests.csv`](distill_matched_tests.csv), [`distill_matched_per_task_stay27.csv`](distill_matched_per_task_stay27.csv), [`distill_matched_per_task_orig8.csv`](distill_matched_per_task_orig8.csv), [`distill_matched_resources.csv`](distill_matched_resources.csv)
- **Blind standalone recomputation (`independent_recompute_dm.py`, `sha256` `e2aaba6699ce`):** **`CHECKS: 94`, `MISMATCHES: 0`**

### Overview on the `27` External `STAY` Tasks (`540` paired episodes per arm)

| Model | Base `none` | `Gen-0 facts` | `Gen-1 facts` | `Gen-3 facts` | Unmatched-8 SFT (`none`) | Matched-32 SFT (`none`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Gemma-4-E4B-it`** | `145/540` (`26.9%`) | `141/540` (`26.1%`) | `165/540` (`30.6%`) | `163/540` (`30.2%`) | `205/540` (`38.0%`) | **`399/540` (`73.9%`)** |
| **`Qwen3.5-9B`** | `146/540` (`27.0%`) | `187/540` (`34.6%`) | `235/540` (`43.5%`) | `267/540` (`49.4%`) | `227/540` (`42.0%`) | **`433/540` (`80.2%`)** |

### Pre-Registered Primary & Co-Primary Confirmatory Tests (`alpha = 0.05`, Holm `m = 2`)

| Model | Comparison | Pairs | New / Old | `sum d` | `T1` raw (`Holm`) | `T2` raw (`Holm`) | `T3` only-new / only-old (`p`) | Up / Down / Eq | Reading |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `Gemma-4-E4B-it` | **D-Q1 (`m32` vs `u8`, `27 STAY`)** | `540` | `399` / `205` | `+194` | `0.0001` (`0.0002`) | `0.0000` (`0.0000`) | `218 / 24` (`0.0000`) | `20 / 3 / 4` | **established** |
| `Qwen3.5-9B` | **D-Q1 (`m32` vs `u8`, `27 STAY`)** | `540` | `433` / `227` | `+206` | `0.0001` (`0.0002`) | `0.0000` (`0.0000`) | `225 / 19` (`0.0000`) | `18 / 2 / 7` | **established** |
| `Gemma-4-E4B-it` | **D-Q2 (`m32` vs `Gen-1`, `27 STAY`)** | `540` | `399` / `165` | `+234` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `259 / 25` (`0.0000`) | `22 / 3 / 2` | **established** |
| `Qwen3.5-9B` | **D-Q2 (`m32` vs `Gen-1`, `27 STAY`)** | `540` | `433` / `235` | `+198` | `0.0008` (`0.0008`) | `0.0000` (`0.0000`) | `253 / 55` (`0.0000`) | `22 / 5 / 0` | **established** |

*(Exact unrounded `p_t1_holm = 0.000164` for both `D-Q1` rows and `p_t1_holm = 0.000012` / `0.000810` for `D-Q2`; all `T2 p_holm = 0.000004`; see [`distill_matched_tests.csv`](distill_matched_tests.csv).)*

### Subgroup Decompositions (Descriptive)

#### 1. Covered `24` Tasks (`480` eps) vs. `3` Excluded Constant-Start Tasks (`60` eps)

| Model | Subset | Eps | `none` | `u8_sft` | `m32_sft` | `Gen-0` | `Gen-1` | `Gen-3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `Covered-24` | `480` | `145` | `205` | **`399` (`83.1%`)** | `125` | `157` | `155` |
| `Gemma-4-E4B-it` | `Const-Start Excluded-3` | `60` | `0` | `0` | `0` | `16` | `8` | `8` |
| `Qwen3.5-9B` | `Covered-24` | `480` | `146` | `227` | **`433` (`90.2%`)** | `176` | `194` | `223` |
| `Qwen3.5-9B` | `Const-Start Excluded-3` | `60` | `0` | `0` | `0` | `11` | `41` | `44` |

*(Even with `0/60` on the `3` constant-start tasks excluded from `m32_sft` training under `eval_overlap == 0`, `m32_sft` on full `27 STAY` beats `Gen-1 facts` by `+234` eps for E4B and `+198` eps for 9B, and descriptively beats `Gen-3 facts` by `+236` / `+166` eps.)*

#### 2. By `u8` Coverage, Feedback Branch, and `Original 8` (`240` eps, Seeds `101–130`)

- **On `27 STAY` by `u8` family overlap:**
  - `u8_seen_5` (`100` eps): E4B `u8=94`, `m32=79`, `none=24`, `Gen-1=26`; 9B `u8=97`, `m32=86`, `none=26`, `Gen-1=34`.
  - `u8_unseen_cov19` (`380` eps): E4B `u8=111`, **`m32=320` (`84.2%`)**, `none=121`, `Gen-1=131`; 9B `u8=130`, **`m32=347` (`91.3%`)**, `none=120`, `Gen-1=160`.
- **On `27 STAY` by `Gen-3` feedback branch:**
  - `Position-17` (`340` eps): E4B `m32=263` vs `Gen-1=96`, `Gen-3=94`; 9B `m32=289` vs `Gen-1=150`, `Gen-3=182`.
  - `Same-text-10` (`200` eps): E4B `m32=136` vs `Gen-1=69`, `Gen-3=69`; 9B `m32=144` vs `Gen-1=85`, `Gen-3=85`.
- **On `Original 8` (`240` eps; full per-task breakdown in [`distill_matched_per_task_orig8.csv`](distill_matched_per_task_orig8.csv)):**
  - `Gemma-4-E4B-it` (`m32_sft`): **`224/240` (`93.3%`)** (`Seen-2: 60/60`, `Newly-Covered Unseen-6: 164/180`), vs. stored `u8` baseline (`101/240`: `Seen-2 60/60`, `Unseen-6 41/180`).
  - `Qwen3.5-9B` (`m32_sft`): **`224/240` (`93.3%`)** (`Seen-2: 60/60`, `Newly-Covered Unseen-6: 164/180`), vs. stored `u8` baseline (`81/240`: `Seen-2 57/60`, `Unseen-6 24/180`).

### Token, Step & Compute Cost Comparison (`27 STAY`, `540` episodes)

| Model | Arm | Solved | Steps | Prompt Tokens | Compl. Tokens | Total Tokens | Eval Wall (s) | SFT Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `m32_sft` (`none`) | `399` | `6,921` | `9,592,101` | `214,497` | **`9,806,598`** (`0.17x` Gen-1) | `2,478.9` (`0.69h`) | `3,517.9s` (`1.03h` job) |
| `Gemma-4-E4B-it` | `u8_sft` (`none`) | `205` | `11,404` | `21,055,812` | `353,524` | `21,409,336` | `4,078.7` (`1.13h`) | *(stored `8`-task)* |
| `Gemma-4-E4B-it` | `none` (`team`) | `145` | `12,691` | `27,340,969` | `316,715` | `27,657,684` | `3,816.6` (`1.06h`) | `0` |
| `Gemma-4-E4B-it` | `Gen-1 facts` | `165` | `12,716` | `58,599,578` | `317,800` | `58,917,378` (`1.00x`) | `4,266.7` (`1.19h`) | `0` |
| `Qwen3.5-9B` | `m32_sft` (`none`) | `433` | `6,079` | `7,632,073` | `188,449` | **`7,820,522`** (`0.16x` Gen-1) | `2,917.4` (`0.81h`) | `6,876.7s` (`1.96h` job) |
| `Qwen3.5-9B` | `u8_sft` (`none`) | `227` | `10,996` | `20,692,588` | `340,888` | `21,033,476` | `5,310.7` (`1.48h`) | *(stored `8`-task)* |
| `Qwen3.5-9B` | `none` (`team`) | `146` | `12,895` | `27,919,676` | `311,785` | `28,231,461` | `5,131.1` (`1.43h`) | `0` |
| `Qwen3.5-9B` | `Gen-1 facts` | `235` | `10,863` | `49,226,369` | `267,813` | `49,494,182` (`1.00x`) | `4,520.4` (`1.26h`) | `0` |

### Caveats & Scope Boundaries

1. **Confounding of task coverage (`8 -> 32`) and total demo count (`315 -> 640`, i.e., `40` vs. `20` per covered task) in `D-Q1`:** Both task count and total episode count differ between `u8` and `m32`.
2. **Oracle source:** `m32_sft` trained on `feedback_mw.py` `action`-level Oracle self-play trajectories (`0` Meta-World built-in scripted-expert calls), so both `Gen-1 facts` and `m32_sft` ultimately derive from `feedback_mw.py` task knowledge; what changes is in-context prompt hints (`Gen-1`) vs. amortized weights (`m32_sft`).
3. **Simulator constant-start exclusion (`3` tasks):** `plate-slide-back`, `plate-slide-side`, and `plate-slide-back-side` yield `1` unique start state across all 50 seeds in `mw_env`; excluding them preserved zero start-state overlap (`eval_overlap = 0`) and yielded `0/60` on those `3` tasks for `m32_sft`.
4. **Hardware note on stored reference `facts` arms:** `runs_newtasks/gemma-4-e4b-gen{0,1,3}` originally ran on `gpu-1-vm` while `runs_distill_matched/*` ran on `gpu-8-vm` (all under `vLLM 0.34.0`, `enable_thinking = False`, `temperature = 0.0`).
5. **No extrapolation** beyond `Gemma-4-E4B-it` and `Qwen3.5-9B`, these `32` covered training tasks / `27` `STAY` + `8` `Original 8` evaluation tasks, or the `2`-epoch `r=16, alpha=32` LoRA setup.
