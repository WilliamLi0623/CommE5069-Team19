# Frontier-Model Teacher Distillation Without Feedback Text (`Claude Opus 5.5` via Kiro CLI)

Written on 2026-12-15 UTC, before any full 640-episode teacher rollout or GPU job below starts. The commit that adds this file is the `CODE_COMMIT` recorded in every new teacher episode, SFT training job, and student evaluation episode. Results will go into `FOLLOWUP-OPUS-TEACHER-RESULTS.md` in this folder. No existing program, checkpoint, or stored result is modified.

## Context and Stage 0 Decision Probe

In [`FOLLOWUPS.md`](FOLLOWUPS.md) (`F-B`), distilling `Qwen3.8-27B-FP8` (`Gen-1 facts`) improved over untrained baselines (`238` vs `145` for `Gemma-4-E4B-it`, `259` vs `146` for `Qwen3.5-9B`) but trailed the program-taught students (`399` and `433`). Two confounds remained open: (1) the `27B` teacher itself solved only `395 / 640` training pairs (`28 / 32` tasks; `0 / 20` on four tasks), leaving it unclear whether the gap reflected teacher coverage or teacher type; and (2) the `27B` teacher read `Gen-1` program feedback text at collection time, so it was not an independent program-free frontier teacher.

Before registering the full rollout, a `32`-episode program-free probe (`probe_none32`: the first training seed of each of the `32` tasks in `sft_matched_32tasks.jsonl`, **zero** evaluated `BED` layouts touched, `eval_style = team`, `feedback_level = none`, `feedback_program_sha = null`, `claude-opus-5.5`, `effort = medium` via Kiro CLI) ran with a pre-committed decision rule (`>= 25 / 32` solved AND mean steps `<= 13.0` -> use `level = none`; otherwise use `Gen-1 facts`):

- **Observed `probe32` outcome (`level = none`):** **`29 / 32` solved (`90.6%`)**, `270` total steps (mean **`8.44`** steps/episode; `6.21` steps/solved episode; only `door-open`, `hand-insert`, and `handle-pull-side` failed), `0` invalid replies, **`29.2061` Kiro credits**, elapsed `950.6` s across `6` workers.
- **Locked teacher configuration:** Because both thresholds passed (`29 >= 25`, `8.44 <= 13.0`), the frontier teacher is **`Claude Opus 5.5` (`claude-opus-5.5`, `effort = medium`) running with `feedback_level = none` (`feedback_program = None`, `feedback_program_sha = null`, environment's native instruction only)**. This yields a pure, program-free large-model teacher whose demonstrations contain zero feedback-program signal.

## Question

On the exact same `640` `(task, seed)` training pairs (`sft_matched/sft_matched_32tasks.jsonl`, `bb458a8de268`) and identical LoRA hyperparameters (`r = 16`, `alpha = 32`, `2` epochs, `lr = 1e-4`), how do `Gemma-4-E4B-it` and `Qwen3.5-9B` students trained on the successful `level = none` episodes of `Claude Opus 5.5` compare on the `27` external `STAY` tasks × `20` registered `BED` layouts (`540` paired episodes, evaluated in `multiturn_sft`, `level = none`) against:
- **O-B1:** the stored program-taught students (`runs_distill_matched/*-m32-stay27`: `399` and `433` of `540`);
- **O-B2:** the stored `27B`-taught students (`runs_followups/*-t27b-stay27`: `238` and `259` of `540`);
- **O-B3:** the stored untrained base models (`runs_distill_matched/*-none-stay27`: `145` and `146` of `540`)?

## Fixed Setup and Execution Pipeline

- **Teacher collection (`runs_opus_teacher/teacher_opus55`, `level = none`):**
  - Wrapper `run_kiro_meta.py` (loading registered `run_vllm_meta.py` `098bf0e319d6` unchanged, setting `--eval_style team --levels none --history_len all --max_steps 30 --max_tokens 8192 --code_commit <CODE_COMMIT>`) driven over SSH CPU `srun` by `run_opus_teacher_bridge.py` (`agent = llf-eval-opus55`, `kiro_model = claude-opus-5.5`, `effort = medium`, zero tools, `delete_session` after every turn).
  - Runs on the exact `640` `(task, seed)` pairs of `sft_matched_32tasks.jsonl` (`32` tasks × `20` seeds, `eval_overlap = 0` start states with any evaluated `BED` episode). Wait for `640 / 640` finished episodes (`exit` immediately on Kiro quota exhaustion if triggered).
- **Dataset conversion (`sft_opus55/sft_opus55_32tasks.jsonl`):**
  - `build_teacher_sft.py` (`7d0a0aad715d`) with `--level none --pairs-from sft_matched/sft_matched_32tasks.jsonl --expect-commit <CODE_COMMIT> --min-conversations 100 --max-cost-ratio 1.5 --work-dir .`.
  - Records only `system` (`env_instruction + FORMAT_HINT_MW`), `user` (`Observation: <obs>`), and `assistant` (`Action: [x, y, z, g]` at three decimals); nothing from the teacher's reasoning enters the SFT file. Verified with `distill_lora.py --render-only` on both tokenizers before GPU submission.
- **Student LoRA training and evaluation (`gpu-1-vm` and `gpu-8-vm` only, hard cap `<= 7.00` GPU-hours):**
  - Identical `run_lora_train.sbatch` (`2deed15c9861`) and `distill_lora.py` (`6df90c22f550`, `enable_thinking = False`, `max_len = 4096`).
  - Identical `run_vllm_eval.sbatch` (`ba2e4daae4c8`) and `run_vllm_meta.py` (`098bf0e319d6`, vLLM `0.34.0`, `enable_thinking = False`, `temperature = 0`, `max_tokens = 256`, `max_steps = 30`, `eval_style = multiturn_sft`, `levels = none`).

| Job | Slurm name | Node | What | Output | Limit | Est. GPUh |
|---|---|---|---|---|---:|---:|
| `OD1` | `tlf-ot-sft-e4b` | `gpu-1-vm` | LoRA train Gemma-4-E4B-it | `ckpt/gemma-4-e4b-opus55-lora` | `1:20` | `~1.0` |
| `OD2` | `tlf-ot-sft-q9b` | `gpu-8-vm` | LoRA train Qwen3.5-9B | `ckpt/qwen3.5-9b-opus55-lora` | `2:25` | `~1.9` |
| `OE1` | `tlf-ot-eval-e4b` | `gpu-1-vm` | Eval Gemma student (27 × 20) | `runs_opus_teacher/gemma-4-e4b-opus55-stay27` | `1:25` | `~1.0` |
| `OE2` | `tlf-ot-eval-q9b` | `gpu-8-vm` | Eval Qwen student (27 × 20) | `runs_opus_teacher/qwen3.5-9b-opus55-stay27` | `1:45` | `~1.2` |

Sum of GPU time limits: **`415` minutes (`6.92` GPU-hours `<= 7.00` approved cap)**; expected use `~5.0` GPU-hours; `OE1` depends on `afterok:OD1`, `OE2` depends on `afterok:OD2` (`KillOnInvalidDependent=yes`).

## Tests, Multiplicity, and Reading Rules

Identical to [`FOLLOWUPS.md`](FOLLOWUPS.md) (`F-B1`/`F-B2`), read separately per model (`Gemma-4-E4B-it`, `Qwen3.5-9B`, never pooled):
- Tests per comparison: `T1` exact two-sided sign-flip over the `27` per-task differences; `T2` exact two-sided sign-flip over the `20` per-layout differences; `T3` exact two-sided McNemar over the `540` paired episodes. Holm's adjustment (`m = 2` across the two models) is computed separately for each comparison (`O-B1`, `O-B2`, `O-B3`) and for `T1` and `T2` (`T3` stays raw).
- Reading precedence: (1) fewer than `6` tasks with a nonzero difference (`floor rule`) or `> 5%` invalid steps in an arm -> no reading; (2) all three raw `p >= 0.05` -> `"no difference shown"`; (3) `T1` and `T2` `< 0.05` raw and after Holm, `T3 < 0.05`, and all three effect signs agree -> `"established"` (with direction); (4) otherwise -> `"not established"`.
- **Pre-read training anomaly rule (locked before any job):** If a checkpoint fails training or fails to reduce validation loss (`val_loss_after >= val_loss_before`), its evaluation arm is reported descriptively as a training anomaly and excluded from confirmatory reading (if one model is missing/excluded, the other is read in a retained `m = 2` family or raw as pre-specified in `summarize_opus_teacher.py`).
- **Descriptive only (no confirmatory tests):** `Covered-24` (`480` eps) vs `Const-Start-3` (`60` eps); new students vs stored `Claude Opus 5.5` `Gen-1` (`515/540`) and `Gen-0` (`502/540`), vs `27B Gen-1` (`350/540`), and vs untrained `Gen-1` (`165`/`235`); teacher solved pairs per task, dataset turns, `dropped_too_long`, `kept_steps_not_clean_vector`, validation loss before/after, tokens, and wall time.

## Order of Reading and Stop Rules

1. While jobs run, inspect only Slurm states, build/training logs, `summary.json` counts, `meta.json` identity fields, and validation losses; read **no** evaluated episode `success` flag from `runs_opus_teacher/*-opus55-stay27`.
2. Pre-read check (`summarize_opus_teacher.py --precheck` without reading `success`): confirm `COMPLETED 0:0` on `gpu-1-vm`/`gpu-8-vm`, post-run hashes unchanged, `vLLM 0.34.0`, `enable_thinking: False`, `0` `<think>`, `540/540` finished per arm, valid `code_commit`/`eval_style`/`feedback_level`/`feedback_program_sha == null`, and `val_loss_after < val_loss_before`. Commit **Part 1** of `FOLLOWUP-OPUS-TEACHER-RESULTS.md` locally before reading any evaluated outcome.
3. Run `summarize_opus_teacher.py` once, pack raw records (`followups_opus_teacher_records.tgz`), run two independent blind recomputations verifying `0` mismatches, and commit **Part 2** of `FOLLOWUP-OPUS-TEACHER-RESULTS.md` + CSVs/JSON locally.

## What Will Not Be Claimed

- Teacher trajectories use non-deterministic `kiro-cli` (`claude-opus-5.5`, adaptive thinking) under `level = none`; they are compared as-delivered against the deterministic `27B Gen-1` teacher (`395/640`) and programmatic `feedback_mw.py` teacher (`640/640`), which differ in dataset size, task coverage, and step counts as reported alongside the results.
- Does not isolate what `Claude Opus 5.5` + `Gen-1 facts` as a teacher would add beyond `level = none`.
- Evaluates only these `27` external `STAY` tasks (`24` in training tasks, unseen start states; `3` excluded constant-start tasks) and two LoRA students (`1` training run each).
