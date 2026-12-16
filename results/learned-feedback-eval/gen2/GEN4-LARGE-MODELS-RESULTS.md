# Gen-4 Large-Model Evaluation Results (`Qwen3.8-27B-FP8` & `Qwen4-35B-A3B-FP8`)

Pre-registered in [`GEN4-LARGE-MODELS.md`](GEN4-LARGE-MODELS.md) (`CODE_COMMIT = 05b889f59e5ef2b7b16429d2a7b60b90e29c2f92`).

---

## Part 1: Pre-Read Checks (Committed Before Reading Outcomes)

All pre-read checks completed on 2026-12-16 UTC **without** inspecting any evaluated `success` flag or per-task score in `runs_gen4_large/*`.

### 1.1 Slurm Job Accounting (`sacct`)

| Job | Slurm ID | Name | Node | State | ExitCode | Elapsed |
|---|---|---|---|---|---|---:|
| `L1` | `8798` | `tlf-g4l-27b-g1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:46:53` |
| `L2` | `8799` | `tlf-g4l-27b-g4` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:46:23` |
| `Q1a` | `8800` | `tlf-g4l-q4-g1-r1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:39:55` |
| `Q4a` | `8801` | `tlf-g4l-q4-g4-r1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:38:13` |
| `Q1b` | `8802` | `tlf-g4l-q4-g1-r2` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:37:38` |
| `Q4b` | `8803` | `tlf-g4l-q4-g4-r2` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:38:43` |
| `Q1c` | `8804` | `tlf-g4l-q4-g1-r3` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:39:39` |
| `Q4c` | `8805` | `tlf-g4l-q4-g4-r3` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:37:35` |

All `8` jobs ran as registered on `gpu-8-vm` (`COMPLETED 0:0`), totaling **`13:27:19` (`13.46` GPU-hours `<= 16.00` approved cap)**.

### 1.2 Post-Run Frozen File Hashes (`sha256` first 12)

| File | Expected | Observed post-run | Status |
|---|---|---|---|
| `run_vllm_meta.py` | `098bf0e319d6` | `098bf0e319d6` | Match |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` | `ba2e4daae4c8` | Match |
| `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` | `0d4ce0543efb` | Match |
| `feedback_mw_gen1.py` | `5356fb6a3d51` | `5356fb6a3d51` | Match |
| `feedback_mw_gen4_e4b.py` | `8d003cfdb967` | `8d003cfdb967` | Match |
| `feedback_mw_gen4_q4.py` | `7bac159ab3a6` | `7bac159ab3a6` | Match |
| `mw_env.py` | `f7477fd3bf02` | `f7477fd3bf02` | Match |
| `fresh_layout_seeds.py` | `79f4e4216518` | `79f4e4216518` | Match |
| `mw_feedback/*.py` + `knowledge_mw/*.json` tree | `248deefa5ea5` | `248deefa5ea5` | Match |

### 1.3 Blind Evaluation Precheck (`summarize_gen4_large.py --precheck`)

Passed with exit code `0` (`expect_commit = 05b889f59e5ef2b7b16429d2a7b60b90e29c2f92`, `eval_style = team`, `feedback_level = facts`, `enable_thinking = False`, `0` `<think>` replies, `0.34.0` on `Qwen3.8-27B-FP8`, `0.35.0rc1.dev290` on all `6` `Qwen4-35B-A3B-FP8` arms, max invalid rate `88 / 9,184 = 0.96% <= 5%`):

```text
## Gen-4 large-model pre-read check passed (qwen3.8-27b, qwen4-35b)

- qwen3.8-27b gen1: 540 eps, 8899 steps, 4 invalid, 0 <think>, 35655979 tok
- qwen3.8-27b gen4: 540 eps, 8912 steps, 4 invalid, 0 <think>, 35570019 tok
- qwen4-35b gen1_r1: 540 eps, 9260 steps, 80 invalid, 0 <think>, 38201551 tok
- qwen4-35b gen1_r2: 540 eps, 9184 steps, 88 invalid, 0 <think>, 38139157 tok
- qwen4-35b gen1_r3: 540 eps, 9379 steps, 75 invalid, 0 <think>, 39299543 tok
- qwen4-35b gen4_r1: 540 eps, 9203 steps, 68 invalid, 0 <think>, 38471865 tok
- qwen4-35b gen4_r2: 540 eps, 9337 steps, 84 invalid, 0 <think>, 38939898 tok
- qwen4-35b gen4_r3: 540 eps, 9246 steps, 61 invalid, 0 <think>, 38383708 tok
```

All pre-read gates passed; proceeding to Part 2 unblinding and confirmatory analysis.

---

## Part 2: Evaluated Outcomes (`27` `STAY` Tasks × `20` Fresh Layouts = `540` Pairs)

Summarized on 2026-12-16 UTC (`summarize_gen4_large.py --runs runs_gen4_large --expect-commit 05b889f59e5ef2b7b16429d2a7b60b90e29c2f92 --out ...`).

- **Archive (`watgpu`):** `gen3_check/gen4_large/gen4_large_records.tgz`
  - `sha256`: `a3ae44bc40e7f58ff6f8c039049cbd97f5bbc6ffc5989ec2026f98758272106c`
- **Dual independent blind recomputations:**
  - Recomputation A (`recompute_gen4_large_A.py`): `CHECKS=80 MISMATCHES=0`
  - Recomputation B (standalone stdlib script): `GEN4_RECOMP_B_CHECKS=90 GEN4_RECOMP_B_MISMATCHES=0`

### 2.1 Confirmatory Results (`gen4_large_tests.csv`)

| Model | `Gen-4` families (`changed` tasks) | `Gen-4` solved | `Gen-1` solved | Diff (`sum_d` / `sum_l`) | Nonzero layouts | `T2` raw (`Holm`) | `T3` McNemar (`only_g4/only_g1`, `p`) | `T1` desc (`nonzero`) | Pre-registered reading |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.8-27B-FP8` (`n=1`) | `{press}` (`6` tasks) | `327 / 540` (`60.6%`) | `325 / 540` (`60.2%`) | `+2` | `7` | `0.765625` (`1.000000`) | `6 / 4` (`0.753906`) | `0.750000` (`5`) | **`no difference shown`** |
| `Qwen4-35B-A3B-FP8` (`n=3` mean) | `{press, rotate}` (`10` tasks) | `336.67 / 540` (`62.3%`) | `335.33 / 540` (`62.1%`) | `+1.33` | `16` | `0.845459` (`1.000000`) | `38 / 40` (`0.909946`) | `0.889140` (`24`) | **`no difference shown`** |

**`Qwen4-35B-A3B-FP8` replicate details (`r1`, `r2`, `r3`):**
- `Gen-1` fresh replicates: **`338, 336, 332`** (mean **`335.33`**, SD **`3.06`**, pooled `1,006 / 1,620`, majority `>= 2/3` = **`337 / 540`**).
- `Gen-4` fresh replicates: **`336, 335, 339`** (mean **`336.67`**, SD **`2.08`**, pooled `1,010 / 1,620`, majority `>= 2/3` = **`335 / 540`**; pooled discordant `150 / 146`, majority McNemar `38 / 40`).

### 2.2 Plan-Family Breakdown & Descriptive Sensitivity (`gen4_large_plan_groups.csv`, `gen4_large_summary.json`)

| Model | `no position stage` (100) | `push plan` (160) | `press plan` (120) | `linear plan` (80) | `rotate plan` (80) | Excl. `plate-slide-side` (520) | Excl. `Const-Start-3` (480) | Changed tasks only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-FP8` (`Gen-4` vs `Gen-1`) | `39` vs `39` (`0`) | `95` vs `95` (`0`) | **`113` vs `111` (`+2`)** | `36` vs `36` (`0`) | `44` vs `44` (`0`) | `307` vs `305` (`+2`) | `295` vs `293` (`+2`) | `113` vs `111` (`+2 / 120`) |
| `Qwen4-35B-A3B-FP8` (`Gen-4` vs `Gen-1` mean) | `42.33` vs `42.00` (`+0.33`) | `88.00` vs `88.67` (`-0.67`) | **`116.33` vs `112.00` (`+4.33`)** | `41.67` vs `44.00` (`-2.33`) | **`48.33` vs `48.67` (`-0.33`)** | `317.00` vs `316.67` (`+0.33`) | `300.67` vs `300.00` (`+0.67`) | `164.67` vs `160.67` (`+4.00 / 200`) |

Per-task breakdown (`gen4_large_per_task.csv`):
- `Qwen3.8-27B-FP8` (`press` tasks): `handle-press` `+2`, `button-press` `+1`, `coffee-button` `+1`, `button-press-wall` `0`, `button-press-topdown-wall` `-1`, `handle-press-side` `-1`; all `21` unchanged tasks `0`.
- `Qwen4-35B-A3B-FP8`: `press` gained `+4.33` (`handle-press-side` `+2.67`, `coffee-button` `+0.67`, `button-press` `+0.33`, `button-press-wall` `+0.33`, `handle-press` `+0.33`), whereas `rotate` canceled out at `-0.33` (`door-close` `+3.67` and `door-lock` `+1.33` offset by `faucet-open` `-3.00` and `faucet-close` `-2.33`).

### 2.3 Determinism & Replay Integrity (`gen4_large_determinism.csv`)

- **`Qwen3.8-27B-FP8`:** Across all `21` unchanged tasks (`420` episode pairs), **`420 / 420` (`100.0%`)** are step-for-step identical (`prompt_first = 0`, `reply_first = 0`, `succ_diff = 0`).
- **`Qwen4-35B-A3B-FP8`:** Across all `17` unchanged tasks (`340` pairs):
  - `prompt_first = 0` in every within-arm (`gen1` `257`–`259/340` `reply_first`; `gen4` `260`–`263/340` `reply_first`) and cross-arm (`gen4` vs `gen1` `258`–`262/340` `reply_first`) comparison.
  - Across the `10` changed tasks (`200` pairs), `gen4` vs `gen1` shows `199/200` `prompt_first` (`1` single-step/unchanged prompt pair) with `0` defects.
  - `enable_thinking = False`, `0` `<think>`, `0.34.0` (`27B`) / `0.35.0rc1.dev290` (`Qwen4`).

### 2.4 Evaluation Resources (`gen4_large_resources.csv`)

| Model | Arm | Solved / Eps | Steps | Invalid (`%`) | Clipped | Total tokens | Eval wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-FP8` | `gen1` | `325 / 540` | `8,899` | `4` (`0.04%`) | `135` | `35,655,979` | `6,243.208` |
| `Qwen3.8-27B-FP8` | `gen4` | `327 / 540` | `8,912` | `4` (`0.04%`) | `135` | `35,570,019` | `6,245.229` |
| `Qwen4-35B-A3B-FP8` | `gen1_r1` | `338 / 540` | `9,260` | `80` (`0.86%`) | `951` | `38,201,551` | `5,819.360` |
| `Qwen4-35B-A3B-FP8` | `gen1_r2` | `336 / 540` | `9,184` | `88` (`0.96%`) | `853` | `38,139,157` | `5,728.903` |
| `Qwen4-35B-A3B-FP8` | `gen1_r3` | `332 / 540` | `9,379` | `75` (`0.80%`) | `961` | `39,299,543` | `5,850.165` |
| `Qwen4-35B-A3B-FP8` | `gen4_r1` | `336 / 540` | `9,203` | `68` (`0.74%`) | `1,001` | `38,471,865` | `5,769.348` |
| `Qwen4-35B-A3B-FP8` | `gen4_r2` | `335 / 540` | `9,337` | `84` (`0.90%`) | `1,010` | `38,939,898` | `5,792.475` |
| `Qwen4-35B-A3B-FP8` | `gen4_r3` | `339 / 540` | `9,246` | `61` (`0.66%`) | `913` | `38,383,708` | `5,726.594` |

Artifacts saved in this directory: [`gen4_large_summary.json`](gen4_large_summary.json), [`gen4_large_tests.csv`](gen4_large_tests.csv), [`gen4_large_per_task.csv`](gen4_large_per_task.csv), [`gen4_large_plan_groups.csv`](gen4_large_plan_groups.csv), [`gen4_large_resources.csv`](gen4_large_resources.csv), [`gen4_large_determinism.csv`](gen4_large_determinism.csv).

