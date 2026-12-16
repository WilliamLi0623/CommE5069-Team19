# Opus 5.5 Program-Free Teacher Distillation Results (Small-Model Family)

Pre-registered in [`FOLLOWUP-OPUS-TEACHER.md`](FOLLOWUP-OPUS-TEACHER.md) (`CODE_COMMIT = 08965bba54063b6d93d03878176a0650e78b7278`).

---

## Part 1: Pre-Read Checks (Committed Before Reading Outcomes)

All pre-read checks completed on 2026-12-16 UTC **without** inspecting any evaluated `success` flag or per-task outcome in `runs_opus_teacher/*-opus55-stay27`.

### 1.1 Slurm Job Accounting (`sacct`)

| Job | Slurm ID | Name | Node | State | ExitCode | Elapsed | Note |
|---|---|---|---|---|---|---:|---|
| `OD1` | `8794` | `tlf-ot-sft-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:06:34` | Scheduled on `gpu-8-vm` (plan targeted `gpu-1-vm`, same GPU/env/hash) |
| `OE1` | `8795` | `tlf-ot-eval-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `00:48:39` | Scheduled on `gpu-8-vm` (plan targeted `gpu-1-vm`, same GPU/env/hash) |
| `OD2` | `8796` | `tlf-ot-sft-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `02:11:32` | As registered |
| `OE2` | `8797` | `tlf-ot-eval-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:02:37` | As registered |

Total observed GPU wall time: `05:09:22` (`5.16` GPU-hours, within the `6.92` GPU-hour reserved sum and `7.00` GPU-hour approved cap).

### 1.2 Post-Run Frozen Artifact Verification (`sha256` first 12)

| File | Expected | Observed post-run | Status |
|---|---|---|---|
| `run_vllm_meta.py` | `098bf0e319d6` | `098bf0e319d6` | Match |
| `distill_lora.py` | `6df90c22f550` | `6df90c22f550` | Match |
| `run_lora_train.sbatch` | `2deed15c9861` | `2deed15c9861` | Match |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` | `ba2e4daae4c8` | Match |
| `sft_matched/sft_matched_32tasks.jsonl` | `bb458a8de268` | `bb458a8de268` | Match |
| `sft_opus55/sft_opus55_32tasks.jsonl` | `470bb58f20b6` | `470bb58f20b6` | Match |

### 1.3 LoRA Training Pre-Read Verification (`sft_info.json`)

Both checkpoints trained on `sft_opus55/sft_opus55_32tasks.jsonl` (`544` train / `60` val conversations; `4,071` train / `477` val examples; `dropped_too_long = 0`; `enable_thinking = false`; `r = 16`, `alpha = 32`, `epochs = 2.0`, `lr = 1e-4`, `batch_size = 1`, `grad_accum = 16`, `optimizer_steps = 510`):

| Model | Checkpoint | LoRA modules | Trainable / Total params | `val_loss_before` | `val_loss_after` | `final_train_loss` | Train wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `ckpt/gemma-4-e4b-opus55-lora` | `258` | `34,881,536 / 7,975,982,368` | `0.581199` | `0.106664` | `0.021018` | `3,793.06` |
| `Qwen3.5-9B` | `ckpt/qwen3.5-9b-opus55-lora` | `176` | `36,962,304 / 9,446,776,048` | `0.352360` | `0.097799` | `0.016254` | `7,649.09` |

Both checkpoints strictly satisfy `val_loss_after < val_loss_before` with `0` training anomalies.

### 1.4 Blind Evaluation Precheck (`summarize_opus_teacher.py --family small --precheck`)

Passed with exit code `0` (`expect_commit = 08965bba54063b6d93d03878176a0650e78b7278`, `eval_style = multiturn_sft`, `feedback_level = none`, `feedback_program_sha = null`, `vLLM 0.34.0`, `enable_thinking = False`, `0` `<think>` replies):

```text
## Opus-teacher pre-read check passed (small; gemma-4-e4b, qwen3.5-9b; ob1, ob2, ob3)

- gemma-4-e4b ob1_old: 540 eps, 6921 steps, 0 invalid, 0 <think>, 9806598 tok
- gemma-4-e4b ob2_old: 540 eps, 10558 steps, 0 invalid, 0 <think>, 19436146 tok
- gemma-4-e4b ob3_old: 540 eps, 12691 steps, 0 invalid, 0 <think>, 27657684 tok
- gemma-4-e4b ob_new: 540 eps, 7504 steps, 0 invalid, 0 <think>, 10985470 tok
- qwen3.5-9b ob1_old: 540 eps, 6079 steps, 0 invalid, 0 <think>, 7820522 tok
- qwen3.5-9b ob2_old: 540 eps, 10383 steps, 0 invalid, 0 <think>, 19698284 tok
- qwen3.5-9b ob3_old: 540 eps, 12895 steps, 0 invalid, 0 <think>, 28231461 tok
- qwen3.5-9b ob_new: 540 eps, 7446 steps, 0 invalid, 0 <think>, 11003365 tok
```

All pre-read gates passed; proceeding to Part 2 unblinding and confirmatory analysis.

---

## Part 2: Evaluated Outcomes (Small-Model Family)

Summarized on 2026-12-16 UTC (`summarize_opus_teacher.py --family small --expect-commit 08965bba54063b6d93d03878176a0650e78b7278 --out ...`).

- **Archive (`watgpu`):** `gen3_check/opus_teacher/followups_opus_teacher_small_records.tgz`
  - `sha256`: `f50960616492f917263716714f276834fdca5f9d115fc79cff0652f5b6d41702`
- **Dual independent blind recomputations:**
  - Recomputation A (`recompute_opus_teacher_A.py`): `CHECKS=246 MISMATCHES=0`
  - Recomputation B (standalone stdlib script): `RECOMPUTE_B_CHECKS=374 RECOMPUTE_B_MISMATCHES=0`

### 2.1 Confirmatory Results (`27` `STAY` Tasks × `20` `BED` Layouts = `540` Paired Episodes)

| Model | Comparison | New (`opus55`) | Old | Diff (`sum_d`) | Nonzero tasks | `T1` raw (`Holm`) | `T2` raw (`Holm`) | `T3` `only_new/only_old` (`p`) | Pre-registered reading |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Gemma-4-E4B-it` | `O-B1` vs Program-taught (`m32`) | `363 / 540` (`67.2%`) | `399 / 540` (`73.9%`) | `-36` | `20` (`10+ / 10-`) | `0.199743` (`0.199743`) | `0.007675` (`0.007675`) | `40 / 76` (`0.001065`) | **`not established`** |
| `Gemma-4-E4B-it` | `O-B2` vs `27B`-taught (`t27b`) | `363 / 540` (`67.2%`) | `238 / 540` (`44.1%`) | `+125` | `23` (`15+ / 8-`) | `0.005203` (`0.010405`) | `0.000002` (`0.000004`) | `175 / 50` (`< 1e-16`) | **`established: more`** |
| `Gemma-4-E4B-it` | `O-B3` vs Untrained (`none`, `team`) | `363 / 540` (`67.2%`) | `145 / 540` (`26.9%`) | `+218` | `22` (`18+ / 4-`) | `0.000178` (`0.000357`) | `0.000002` (`0.000004`) | `247 / 29` (`< 1e-43`) | **`established: more`** |
| `Qwen3.5-9B` | `O-B1` vs Program-taught (`m32`) | `366 / 540` (`67.8%`) | `433 / 540` (`80.2%`) | `-67` | `16` (`6+ / 10-`) | `0.051331` (`0.102661`) | `0.000004` (`0.000008`) | `27 / 94` (`< 1e-9`) | **`not established`** |
| `Qwen3.5-9B` | `O-B2` vs `27B`-taught (`t27b`) | `366 / 540` (`67.8%`) | `259 / 540` (`48.0%`) | `+107` | `24` (`15+ / 9-`) | `0.052459` (`0.052459`) | `0.000002` (`0.000004`) | `175 / 68` (`< 1e-11`) | **`not established`** |
| `Qwen3.5-9B` | `O-B3` vs Untrained (`none`, `team`) | `366 / 540` (`67.8%`) | `146 / 540` (`27.0%`) | `+220` | `24` (`19+ / 5-`) | `0.000198` (`0.000357`) | `0.000002` (`0.000004`) | `248 / 28` (`< 1e-44`) | **`established: more`** |

### 2.2 Descriptive Breakdown (`Covered-24` vs `Const-Start-3`) & Reference Comparisons

**Subset split (`Covered-24 = 480` eps vs `Const-Start-3 = 60` eps):**

| Model | Subset | `opus55` | `m32` (`O-B1`) | `t27b` (`O-B2`) | `none` (`O-B3`) |
|---|---|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `Covered-24` (`480`) | `363` (`75.6%`) | `399` (`83.1%`) | `236` (`49.2%`) | `145` (`30.2%`) |
| `Gemma-4-E4B-it` | `Const-Start-3` (`60`) | `0` (`0.0%`) | `0` (`0.0%`) | `2` (`3.3%`) | `0` (`0.0%`) |
| `Qwen3.5-9B` | `Covered-24` (`480`) | `362` (`75.4%`) | `433` (`90.2%`) | `239` (`49.8%`) | `146` (`30.4%`) |
| `Qwen3.5-9B` | `Const-Start-3` (`60`) | `4` (`6.7%`) | `0` (`0.0%`) | `20` (`33.3%`) | `0` (`0.0%`) |

Notice why `Qwen3.5-9B` `O-B2` (`366` vs `259`) missed `T1 < 0.05` (`p1 = 0.0525`): on `Covered-24`, `362` vs `239` (`+123`, `T1 p = 0.0177`), whereas on the `3` constant-start tasks omitted from the `604`-pair training set (`plate-slide-back-side` alone was `-16`), `Qwen3.5-9B-t27b` scored `20/60` (`plate-slide-back-side` `20/20`) vs `4/60` for `Qwen3.5-9B-opus55`.

**Descriptive vs stored `Gen-1`/`Gen-0` arms (`540` eps, no confirmatory claim):**

| Model | `opus55` (`none`) | Own `Gen-1 facts` | `27B Gen-1 facts` | `Opus 5.5 Gen-0` | `Opus 5.5 Gen-1` |
|---|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `363` | `165` (`+198`, `19+ / 4-`) | `350` (`+13`, `11+ / 11-`) | `502` (`-139`, `1+ / 19-`) | `515` (`-152`, `1+ / 19-`) |
| `Qwen3.5-9B` | `366` | `235` (`+131`, `17+ / 8-`) | `350` (`+16`, `14+ / 11-`) | `502` (`-136`, `2+ / 17-`) | `515` (`-149`, `1+ / 17-`) |

**Largest per-task differences vs `m32` (`O-B1 dt`) and `t27b` (`O-B2 dt`):**
- `Gemma-4-E4B-it` vs `m32` (`O-B1`): gains on `coffee-push` (`+7`), `shelf-place` (`+6`), `coffee-button` (`+3`); drops on `handle-pull-side` (`-14`), `handle-press` (`-12`), `faucet-open` (`-12`), `handle-pull` (`-8`), `faucet-close` (`-5`).
- `Qwen3.5-9B` vs `m32` (`O-B1`): gains on `coffee-push` (`+5`), `plate-slide-back-side` (`+4`), `reach-wall` (`+3`), `coffee-button` (`+3`); drops on `handle-press` (`-19`), `handle-pull` (`-15`), `handle-pull-side` (`-14`), `plate-slide` (`-13`), `faucet-close` (`-11`).

### 2.3 Evaluation Resource Summary (`opus_teacher_resources.csv`)

| Model | Arm | Solved / Eps | Steps | Invalid | Clipped | Total tokens | Eval wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `opus55` (`ob_new`) | `363 / 540` | `7,504` | `0` | `0` | `10,985,470` | `2,714.575` |
| `Gemma-4-E4B-it` | `m32` (`ob1_old`) | `399 / 540` | `6,921` | `0` | `37` | `9,806,598` | `2,478.943` |
| `Gemma-4-E4B-it` | `t27b` (`ob2_old`) | `238 / 540` | `10,558` | `0` | `21` | `19,436,146` | `3,747.925` |
| `Gemma-4-E4B-it` | `none` (`ob3_old`) | `145 / 540` | `12,691` | `0` | `0` | `27,657,684` | `3,816.577` |
| `Qwen3.5-9B` | `opus55` (`ob_new`) | `366 / 540` | `7,446` | `0` | `0` | `11,003,365` | `3,594.167` |
| `Qwen3.5-9B` | `m32` (`ob1_old`) | `433 / 540` | `6,079` | `0` | `0` | `7,820,522` | `2,917.426` |
| `Qwen3.5-9B` | `t27b` (`ob2_old`) | `259 / 540` | `10,383` | `0` | `407` | `19,698,284` | `4,940.774` |
| `Qwen3.5-9B` | `none` (`ob3_old`) | `146 / 540` | `12,895` | `0` | `5` | `28,231,461` | `5,131.133` |

Artifacts saved in this directory: [`opus_teacher_summary.json`](opus_teacher_summary.json), [`opus_teacher_tests.csv`](opus_teacher_tests.csv), [`opus_teacher_per_task.csv`](opus_teacher_per_task.csv), [`opus_teacher_resources.csv`](opus_teacher_resources.csv).

