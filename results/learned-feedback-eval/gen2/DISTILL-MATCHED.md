# Matched-Coverage 32-Task Distillation Evaluation (`Gemma-4-E4B-it` and `Qwen3.5-9B`)

Written on 2026-12-13 UTC, before any GPU training or evaluation job below is submitted. The commit adding this file is the `NEW_CODE_COMMIT` recorded in every training checkpoint and newly evaluated episode. Results will go into `DISTILL-MATCHED-RESULTS.md` in this folder.

## Motivation

- In [`../README.md`](../README.md) (`PR #8/#9`), scripted-expert SFT checkpoints (`qwen3.5-9b-mt-lora`, `gemma-4-e4b-mt-lora`) were trained on only `8` Meta-World tasks (`sft_expert_mt.jsonl`, `315` episodes) and therefore had **task-coverage mismatch** against in-context `feedback_mw.py` (`facts` / `Gen-1`), which carries play-learned knowledge across the full `50`-task bed.
- To isolate whether feedback outperforms distillation **under matched task coverage** without modifying evaluation tasks or leaking evaluation initial states:
  1. We collect a **32-task matched-coverage SFT dataset** (`sft_matched_32tasks.jsonl`) generated strictly from **`feedback_mw.py` self-play Oracle trajectories (`level="action"`, NO Meta-World built-in scripted expert)** on layouts **strictly disjoint** from the evaluation layouts (`fresh_seeds(DEV_SEEDS, 1)` for `Original 8`, `fresh_seeds(BED_SEEDS, 1)` for `27 STAY`).
  2. **Simulator constant-start exclusion (Option A, strict zero start-observation overlap):** On three `STAY` tasks (`plate-slide-back`, `plate-slide-side`, `plate-slide-back-side`), Meta-World resets to **1 identical initial observation (`hand_pos`, `puck_pos`) across all 50 seeds** (`unique_eval=1, unique_train=1, shared=1`), verified directly in `mw_env`. Under `eval_overlap == 0` enforcement, `collect_matched_sft.py` excludes those `3` tasks (`skipped_eval_overlap = 30`), yielding clean zero-overlap demos for **`32` of `35` tasks (`8/8` `Original 8` + `24/27` `STAY` tasks × `20` episodes = `640` episodes, `4,479` assistant turns, `0` Oracle failures, `0` shared layouts or initial-observation hashes)**.

## Dataset & Tokenizer Validation (CPU-verified pre-registration)

- Script: `scripts/learned-feedback-eval/collect_matched_sft.py` (`90114b7bc633`), run on `gpu-2-vm` (`2026-12-13`, `rc=0`).
- Dataset: `sft_matched/sft_matched_32tasks.jsonl` (`sha256`: `bb458a8de2686eecfa31c07d4815f51e365029b4c59225a63c3a2c3181803cbe`; corrected on 2026-12-14: the 66-character string first printed here had two extra characters, its first 12 characters `bb458a8de268` and the file are unchanged), `640` conversations (`20` per covered task across `32` tasks), `4,479` assistant turns, `eval_overlap_total = 0`, `failed_oracle = 0`.
- Tokenizer `--render-only` checks (`distill_lora.py`, `max_len = 4096`, `enable_thinking = False`, `2026-12-13`):
  - `google/gemma-4-E4B-it`: `train_examples = 3987`, `val_examples = 492`, `dropped = 0`, `RENDER_OK`
  - `Qwen/Qwen3.5-9B`: `train_examples = 3987`, `val_examples = 492`, `dropped = 0`, `RENDER_OK`

## Questions

Across all `27` external `STAY` tasks (`20` `BED` layouts per task = `540` paired episodes per arm), evaluated separately per model (never pooled), and additionally decomposing `24` covered tasks (`480` eps) vs. `3` constant-start excluded tasks (`60` eps):

1. **Co-primary D-Q1 (`Matched-32 SFT` vs. `Unmatched-8 SFT`):** Does expanding LoRA SFT task coverage from `8` tasks (`315` eps) to `32` disjoint tasks (`640` eps) improve performance under `none` (`multiturn_sft`)?
2. **Co-primary D-Q2 (`Matched-32 SFT` vs. `Gen-1 facts`):** At matched `1.0x` inference format (`none` vs. `Gen-1 facts`), how does `Matched-32 SFT` compare against `Gen-1` in-context feedback (`feedback_mw_gen1.py`)?
3. **Secondary descriptive checks:**
   - `Matched-32 SFT` vs. `Base none`, vs. `Gen-0 facts`, and vs. `Gen-3 facts` on `27 STAY`.
   - `Matched-32 SFT` on `Original 8` (`240` eps, seeds `101–130`), decomposed into `Seen-2` (`reach`, `button-press-topdown`) vs. `Newly-Covered Unseen-6` (`hand-insert`, `assembly`, `push`, `drawer-open`, `door-open`, `stick-push`), contrasted against the stored `8-task SFT` baselines (`101/240` E4B, `81/240` 9B).
   - Full token + wall-clock + training compute comparison across distillation and in-context inference.

## What is held fixed

- **Models:** `google/gemma-4-E4B-it` (`/u701/x366li/hf_cache/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) and `Qwen/Qwen3.5-9B` (`/u701/x366li/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a`).
- **Training (`run_lora_train.sbatch` `2deed15c9861`, `distill_lora.py` `6df90c22f550`):** Identical LoRA hyperparameters to `PR #8`: `lora_r = 16`, `lora_alpha = 32`, `epochs = 2.0`, `lr = 1e-4`, `batch_size = 1`, `grad_accum = 16`, `max_len = 4096`, `enable_thinking = False`, merged BF16 output checkpoints (`ckpt/gemma-4-e4b-matched32-lora`, `ckpt/qwen3.5-9b-matched32-lora`).
- **Evaluation (`run_vllm_eval.sbatch` `ba2e4daae4c8`, `run_vllm_meta.py` `098bf0e319d6`, `vLLM 0.34.0`):** `level = none`, `enable_thinking = False`, `max_steps = 30`, `temperature = 0.0`, `max_tokens = 256`; `eval_style = multiturn_sft` for all SFT checkpoints (`m32` and `u8`) matching their training chat format, and `eval_style = team` for base `none`. All `10` new jobs run sequentially on **`gpu-8-vm`**.

## Jobs (`gpu-8-vm`, `10` sequential jobs)

| Job | Slurm job name | Role | Model / Checkpoint | Target Root | Episodes / Steps | Est. GPUh |
|---|---|---|---|---|---:|---:|
| `D1` | `tlf-sft-e4b-m32` | LoRA Train | `google/gemma-4-E4B-it` (`sft_matched_32tasks.jsonl`) | `ckpt/gemma-4-e4b-matched32-lora` | `3,987` ex × `2` ep | ~1.2 |
| `E1` | `tlf-dm-e4b-m32-27` | Eval `none` (`multiturn_sft`) | `ckpt/gemma-4-e4b-matched32-lora` | `runs_distill_matched/gemma-4-e4b-m32-stay27` | 540 | ~1.6 |
| `E2` | `tlf-dm-e4b-m32-o8` | Eval `none` (`multiturn_sft`) | `ckpt/gemma-4-e4b-matched32-lora` | `runs_distill_matched/gemma-4-e4b-m32-orig8` | 240 | ~0.8 |
| `D2` | `tlf-sft-q9b-m32` | LoRA Train | `Qwen/Qwen3.5-9B` (`sft_matched_32tasks.jsonl`) | `ckpt/qwen3.5-9b-matched32-lora` | `3,987` ex × `2` ep | ~2.5 |
| `E3` | `tlf-dm-q9b-m32-27` | Eval `none` (`multiturn_sft`) | `ckpt/qwen3.5-9b-matched32-lora` | `runs_distill_matched/qwen3.5-9b-m32-stay27` | 540 | ~1.8 |
| `E4` | `tlf-dm-q9b-m32-o8` | Eval `none` (`multiturn_sft`) | `ckpt/qwen3.5-9b-matched32-lora` | `runs_distill_matched/qwen3.5-9b-m32-orig8` | 240 | ~0.8 |
| `E5` | `tlf-dm-e4b-u8-27` | Eval `none` (`multiturn_sft`) | `ckpt/gemma-4-e4b-mt-lora` (stored `8`-task) | `runs_distill_matched/gemma-4-e4b-u8-stay27` | 540 | ~1.3 |
| `E6` | `tlf-dm-q9b-u8-27` | Eval `none` (`multiturn_sft`) | `ckpt/qwen3.5-9b-mt-lora` (stored `8`-task) | `runs_distill_matched/qwen3.5-9b-u8-stay27` | 540 | ~1.4 |
| `E7` | `tlf-dm-e4b-none-27` | Eval `none` (`team`) | `google/gemma-4-E4B-it` | `runs_distill_matched/gemma-4-e4b-none-stay27` | 540 | ~1.2 |
| `E8` | `tlf-dm-q9b-none-27` | Eval `none` (`team`) | `Qwen/Qwen3.5-9B` | `runs_distill_matched/qwen3.5-9b-none-stay27` | 540 | ~1.3 |

Estimated total GPU time on `gpu-8-vm`: ~`13.9` GPU-hours.

## Analysis plan, multiplicity, and reading rules

Implemented in `scripts/learned-feedback-eval/summarize_distill_matched.py` (`11fa9b3526f9`, unit tests `test_summarize_distill_matched.py` `4313f53e96f9` passing `2/2` before submission):

- **Per-comparison tests (`D-Q1`, `D-Q2`, plus `COVERED_24` subsets):** `T1` (exact task-level sign-flip, primary), `T2` (exact layout-level sign-flip across 20 BED seeds), `T3` (exact two-sided McNemar across 540 pairs). Holm adjustment applies over `--models gemma-4-e4b,qwen3.5-9b` separately for `D-Q1` and `D-Q2`.
- **Reading rules:** Same `MIN_NONZERO = 6` floor rule, `MAX_INVALID = 0.05`, `all(p >= 0.05)` -> `"no difference shown"`, all `< 0.05` + concordant -> `"established: ..."`, else `"not established"`.

## Stop rules & order of reading

1. **While jobs run:** Monitor ONLY Slurm state, SFT step loss / `val_loss`, `summary.json` count, first `meta.json` identity fields, and `.err`/`.out` headers/errors. Never read episode success flags.
2. **Step 2 (no scores):** Verify all 10 jobs `COMPLETED 0:0` on `gpu-8-vm`, `vLLM 0.34.0`, `enable_thinking: False`, `0` `<think>` replies, `540/540` or `240/240` normal episodes, `NEW_CODE_COMMIT` across all new evaluations, and SFT `val_loss_before > val_loss_after` with `dropped_too_long = 0`; commit Part 1 of `DISTILL-MATCHED-RESULTS.md` fixing `--models gemma-4-e4b,qwen3.5-9b` before reading scores.
3. **Step 3:** Run `summarize_distill_matched.py --runs runs_distill_matched --facts-runs runs_newtasks --models gemma-4-e4b,qwen3.5-9b --expect-commit <NEW_CODE_COMMIT> --out dm_out` once.
4. **Step 4:** Run a blind standalone recomputation script (`independent_recompute_dm.py`, stdlib-only, written before Step 3 outputs exist) confirming `0` mismatches against all five `dm_out/*` files before publishing Part 2.

## What will not be claimed

- No extrapolation beyond `Gemma-4-E4B-it` and `Qwen3.5-9B`, these `32` covered training tasks (`3` constant-start tasks excluded), these `27` `STAY` / `8` `Original 8` evaluation tasks, or the `2`-epoch `r=16, alpha=32` LoRA regime.
- Distillation here uses `feedback_mw.py` `action`-level Oracle demos (`0` Meta-World built-in scripted-expert calls), and `u8` (`315` eps across 8 tasks) vs. `m32` (`640` eps across 32 tasks) differs in both task count (`8 -> 32`) and total demo budget (`315 -> 640`, i.e., `20` vs `40` per task), which must be stated alongside D-Q1.
- Stored `facts` reference arms (`runs_newtasks/{gemma-4-e4b,qwen3.5-9b}-gen{0,1,3}`) used `gpu-1-vm` (`E4B`) and `gpu-8-vm` (`9B`) under identical `vLLM 0.34.0`; avoid causal cross-node attribution on `E4B` vs. `9B`.

## Files

| File | sha256 (first 12) |
|---|---|
| `collect_matched_sft.py` | `90114b7bc633` |
| `sft_matched_32tasks.jsonl` (`640` eps, `4,479` turns) | `bb458a8de268` |
| `distill_lora.py` | `6df90c22f550` |
| `run_lora_train.sbatch` | `2deed15c9861` |
| `run_vllm_meta.py` | `098bf0e319d6` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `feedback_mw.py` | `88c72993b4fc` |
| `summarize_distill_matched.py` | `11fa9b3526f9` |
| `tests/test_summarize_distill_matched.py` | `4313f53e96f9` |
