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

## Part 2: Verified Results & Blind Recomputation

### Step 3 & Step 4 Verification Record

- **Cluster execution:** Slurm job `8576` (`gpu-1-vm`, no GPU, `PYTHON=/usr/bin/python3`)
- **Analyzed outputs:** [`qwen4_replicates_summary.json`](qwen4_replicates_summary.json), [`qwen4_replicates_per_task.csv`](qwen4_replicates_per_task.csv), [`qwen4_replicates_tests.csv`](qwen4_replicates_tests.csv), [`qwen4_replicates_determinism.csv`](qwen4_replicates_determinism.csv), [`qwen4_replicates_replies.csv`](qwen4_replicates_replies.csv)
- **Blind standalone recomputation (`independent_recompute_q4rep.py`, `sha256` `c0a14254a055`):** **`CHECKS: 256`, `MISMATCHES: 0`**, `same_text_pairs_with_prompt_first = 0`

### Replicate Summary on the `27` External `STAY` Tasks (`540` Pairs per Replicate, `1,620` per Arm)

| Arm | `r1` (`8539–8541`) | `r2` (`8548–8550`) | `r3` (`8551–8553`) | Mean (`/540`) | SD | Pooled (`/1,620`) | Majority (`>= 2/3`) | All `3` Solved | Any of `3` Solved | Invalid Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gen-0`** | `362` | `371` | `362` | **`365.00`** (`67.6%`) | `5.20` | `1,095` (`67.6%`) | `363` (`67.2%`) | `303` | `429` | `0.54%` |
| **`Gen-1`** | `346` | `347` | `361` | **`351.33`** (`65.1%`) | `8.39` | `1,054` (`65.1%`) | `346` (`64.1%`) | `291` | `417` | `0.69%` |
| **`Gen-3`** | `358` | `347` | `345` | **`350.00`** (`64.8%`) | `7.00` | `1,050` (`64.8%`) | `353` (`65.4%`) | `283` | `414` | `0.92%` |

*(Notice why single-run `r1` appeared to give `+12` for `Gen-3` over `Gen-1` [`358` vs `346`]: `r2` tied [`347` vs `347`] and `r3` reversed [`345` vs `361`, `-16`], yielding a `3`-replicate mean difference of only `-1.33` episodes.)*

### Replicate-Averaged & Majority-Vote Hypothesis Tests (`alpha = 0.05`, Holm `m = 2`)

| Comparison | Replicates | Pooled (New / Old) | Majority (New / Old) | `mean sum d` | `T1` raw (`Holm2`) | `T2` raw (`Holm2`) | `T3` Maj McNemar (`p`) | Pooled Discordant (New / Old) | Reading |
|---|---:|---|---|---:|---:|---:|---|---:|---|
| **Q1 (`Gen-1` vs `Gen-0`)** | `3` | `1,054` / `1,095` | `346` / `363` | `-13.67` | `0.5563` (`1.0000`) | `0.2013` (`0.4026`) | `76 / 93` (`0.2183`) | `237 / 278` | **no difference shown** |
| **Q2 (`Gen-3` vs `Gen-1`)** | `3` | `1,050` / `1,054` | `353` / `346` | `-1.33` | `0.8960` (`1.0000`) | `0.9046` (`0.9046`) | `58 / 51` (`0.5657`) | `178 / 182` | **no difference shown** |
| **Desc (`Gen-3` vs `Gen-0`)** | `3` | `1,050` / `1,095` | `353` / `363` | `-15.00` | `0.5182` (—) | `0.1825` (—) | `70 / 80` (`0.4626`) | `226 / 271` | descriptive only |

### Subgroup Breakdown (`Position-17` vs `Same-Text-10`, Replicate Means)

| Arm | `Position-17` (`r1, r2, r3` -> Mean / `340`) | `Same-Text-10` (`r1, r2, r3` -> Mean / `200`) |
|---|---|---|
| **`Gen-0`** | `[235, 240, 236]` -> **`237.00`** | `[127, 131, 126]` -> **`128.00`** |
| **`Gen-1`** | `[246, 242, 262]` -> **`250.00`** | `[100, 105, 99]` -> **`101.33`** |
| **`Gen-3`** | `[258, 248, 247]` -> **`251.00`** | `[100, 99, 98]` -> **`99.00`** |

Per-task replicate breakdowns are stored in [`qwen4_replicates_per_task.csv`](qwen4_replicates_per_task.csv).

### Server-Side Non-Determinism (`Within-Arm` vs `Cross-Arm`, `qwen4_replicates_determinism.csv`)

Under identical greedy decoding (`temperature = 0.0`, `enable_thinking = False`, `vLLM 0.35.0rc1.dev290` on `gpu-1-vm`), paired episode transcripts diverge substantially **within the same feedback program across independent server runs** at the exact same rate seen **across `Gen-3` vs `Gen-1` on `same-text` tasks**:

- **`Same-text` tasks (`200` pairs per comparison, `prompt_first = 0` across all `18` pairs):**
  - Within-arm `Gen-0`: `99–102 / 200` (`49.5%–51.0%`) `reply_first` (`98–101 / 200` identical)
  - Within-arm `Gen-1`: `134–135 / 200` (`67.0%–67.5%`) `reply_first` (`65–66 / 200` identical)
  - Within-arm `Gen-3`: `133–134 / 200` (`66.5%–67.0%`) `reply_first` (`66–67 / 200` identical)
  - Cross-arm `Gen-3 vs Gen-1` (`9` pairs): `132–135 / 200` (`66.0%–67.5%`) `reply_first` (`65–68 / 200` identical)
- **`Position` tasks (`340` pairs per comparison):**
  - Within-arm (`9` pairs): `241–252 / 340` (`70.9%–74.1%`) `reply_first`, `prompt_first = 0`
  - Cross-arm `Gen-3 vs Gen-1` (`9` pairs): `340 / 340` `prompt_first` (`100%` first-divergence at the reversed `position`-stage state line, as expected)

### Reply Quality Summary (`qwen4_replicates_replies.csv`)

- Across all `9` runs (`78,826` total replies/steps), `arith_replies = 0` (`arith_first_reply_episodes = 0`, `arith_any_reply_episodes = 0`), `invalid` stayed between `42` and `86` (`0.50%–0.97%` of steps), and `no_action_label` was `7,222–7,803` per run.

### Scope Boundaries

- Results apply only to `Qwen4-35B-A3B-FP8`, these `27` `STAY` tasks, these `20` BED layouts, `facts` level, and `vLLM 0.35.0rc1.dev290` on `gpu-1-vm`. With `n = 3` replicates per arm, neither `Q1` (`Gen-1` vs `Gen-0`) nor `Q2` (`Gen-3` vs `Gen-1`) shows an established difference, and `same-text` divergence across `Gen-3` and `Gen-1` (`66.0%–67.5%`) matches within-arm server run-to-run divergence (`66.5%–67.5%`).
