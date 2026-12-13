# Larger-model evaluation of Gen-0, Gen-1, and Gen-3 on the 27 external Meta-World tasks

Written on 2026-12-13 UTC, before any of the six jobs below was submitted. The commit that adds this file is the `CODE_COMMIT` recorded in every episode across all six arms (`Gen-0`, `Gen-1`, `Gen-3` for both models). No run of either model on these 27 tasks existed when this file was written. Results will go into `NEWTASKS-LARGER-MODELS-RESULTS.md` in this folder.

## Motivation & relation to earlier work

- **Why neither model has prior 27-task baselines:** `EXTENSION-NEWTASKS.md` evaluated only `Qwen3.5-9B` and `Gemma-4-E4B-it` on the 27 STAY tasks (`EXTENSION-NEWTASKS-RESULTS.md`), and `GEN3-NEWTASKS.md` reused those stored `Gen-0` and `Gen-1` runs on the same nodes (`gpu-8-vm` and `gpu-1-vm`). Larger models (`Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8`) were previously tested only on the 9 tasks × 32 fresh layouts (`EXTENSION-MODELS-RESULTS.md`), not on seeds `101-130` or the 27 STAY tasks.
- **Full 3-arm alignment:** Running all three feedback programs (`Gen-0`, `Gen-1`, `Gen-3`) under one registration allows direct comparison of both `Gen-1 vs. Gen-0` and `Gen-3 vs. Gen-1` (plus descriptive `Gen-3 vs. Gen-0`) on the exact 27-task, 20-layout bed of `EXTENSION-NEWTASKS.md`.
- **Known `Qwen4-35B-A3B-FP8` measurement caveats disclosed upfront:**
  - *Run-to-run variation (`EXTENSION-PARSER-RESULTS.md`, jobs `8440–8441`):* In earlier 9-task parser-sensitivity reruns with identical inputs/actions, `50` of `234` `Qwen4-35B-A3B-FP8` episodes diverged between two runs (`k = 50/234`). Each arm here runs once (`n = 1` rollout per episode), so single-arm differences for `Qwen4-35B-A3B-FP8` include any server-side non-determinism; the `10` same-text tasks (`200` paired `Gen-3 vs. Gen-1` episodes) directly measure the rate of `reply_first` divergence under identical prompts.
  - *Action-parser sensitivity & environment:* `Qwen4-35B-A3B-FP8` previously showed high sensitivity to the registered parser (`193/288` Gen-0 and `149/288` Gen-1 episodes contained replies altered by a corrected parser) and requires `vllm-qwen4` (`vLLM 0.35.0rc1.dev290`, Rust front end, and extra FP8 serve flags via `run_vllm_eval_ext.sbatch`). To maintain strict parity across all 27-task benchmarks in this folder, all six jobs use the registered cluster evaluator `run_vllm_meta.py` (`098bf0e319d6`), and arithmetic-containing episode counts are audited and reported alongside full totals (`EXTENSION-PARSER.md` approach).

## Questions

Across all `27` STAY tasks of `EXTENSION-NEWTASKS.md` on the `20` registered start layouts (`540` paired episodes per arm), evaluated separately per model (never pooled):

1. **Co-primary Q1 (`Gen-1` vs. `Gen-0`):** Does the `Gen-1` facts text change the number of solved episodes relative to `Gen-0`?
2. **Co-primary Q2 (`Gen-3` vs. `Gen-1`):** Does reversing only the `position`-stage state line (`Gen-3`) change the number of solved episodes relative to `Gen-1`?

## What is held fixed

- **Tasks (`27` STAY tasks, exact order):**
  `reach-wall+bin-picking+shelf-place+pick-out-of-hole+peg-insert-side+push-back+sweep+sweep-into+plate-slide+plate-slide-back+plate-slide-side+plate-slide-back-side+coffee-push+button-press+button-press-topdown-wall+button-press-wall+coffee-button+handle-press+handle-press-side+window-open+window-close+handle-pull+handle-pull-side+door-close+door-lock+faucet-open+faucet-close`.
  (`17` `position` tasks using `contact` plans; `10` `same-text` tasks using `reach`/`grasp`/`insert`/`hold` plans where `Gen-3` prompt text equals `Gen-1` at every step.)
- **Seeds (`20` seeds, `20` distinct layouts):** `401, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421`.
- **Programs:** `feedback_mw.py` (`88c72993b4fc`), `feedback_mw_gen1.py` (`5356fb6a3d51`), `feedback_mw_gen3.py` (`3450d61bfd17`).
- **Evaluator:** Registered cluster `run_vllm_meta.py` (`098bf0e319d6`, commit `6909491`). The parser-flag evaluator copy in this branch (`72965e530af4`) and `action_parser.py` are **not** run.
- **Settings:** `facts` level, `max_steps = 30`, `temperature = 0`, `max_tokens = 256`, `TEMPLATE_KWARGS='{"enable_thinking":false}'`, one GPU per job, time limit `06:00:00`:
  - **`Qwen3.8-27B-FP8`** on **`gpu-8-vm`** via `run_vllm_eval.sbatch` (`ba2e4daae4c8`, `vLLM 0.34.0`), model path `/u701/x366li/hf_cache/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81` (`EXTENSION-MODELS.md` Amendment 1).
  - **`Qwen4-35B-A3B-FP8`** on **`gpu-1-vm`** via `run_vllm_eval_ext.sbatch` (`0d4ce0543efb`), model path `/u701/x366li/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c`, `VLLM_ENV=vllm-qwen4` (`vLLM 0.35.0rc1.dev290`), `VLLM_USE_RUST_FRONTEND=1`, and `VLLM_SERVE_ARGS="--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --language-model-only"` (`EXTENSION-MODELS.md` Amendment 2).

## Pre-submission no-GPU checks

1. **27-task replay, readiness & knowledge verification (`gen3_check/g3n_cpu_check.sh`, Slurm job `8519` on `gpu-8-vm`, `2026-12-13 07:13:00–07:15:48 UTC`, `rc=0`):** Confirmed `replay_feedback.py --expect position` (`13,840` `position` steps changed, `0` other stages changed), `27/27` STAY readiness passed (`0` invariant breaks), and tree hash `248deefa5ea5`.
2. **Analysis script unit tests (`tests/test_summarize_newtasks_larger.py`, sha256 `13aa0453a9be`, Slurm job `8535` on `gpu-2-vm`, `2026-12-13T09:29:21Z`, `rc=0`):** `5` of `5` test suites passed (`0 failed of 5`) with `summarize_newtasks_larger.py` (`fe969c31c6e0`).

## Jobs

| Arm | Slurm job name | Model | Program | Run root | Node | Episodes | Est. GPU hours |
|---|---|---|---|---|---|---:|---:|
| `B0` | `tlf-new-q38-27b-gen0` | `Qwen3.8-27B-FP8` | `feedback_mw.py` | `runs_newtasks/qwen3.8-27b-gen0` | `gpu-8-vm` | 540 | ~1.7 |
| `B1` | `tlf-new-q38-27b-gen1` | `Qwen3.8-27B-FP8` | `feedback_mw_gen1.py` | `runs_newtasks/qwen3.8-27b-gen1` | `gpu-8-vm` | 540 | ~1.6 |
| `B3` | `tlf-new-q38-27b-gen3` | `Qwen3.8-27B-FP8` | `feedback_mw_gen3.py` | `runs_newtasks/qwen3.8-27b-gen3` | `gpu-8-vm` | 540 | ~1.7 |
| `C0` | `tlf-new-q4-35b-gen0` | `Qwen4-35B-A3B-FP8` | `feedback_mw.py` | `runs_newtasks/qwen4-35b-gen0` | `gpu-1-vm` | 540 | ~1.8 |
| `C1` | `tlf-new-q4-35b-gen1` | `Qwen4-35B-A3B-FP8` | `feedback_mw_gen1.py` | `runs_newtasks/qwen4-35b-gen1` | `gpu-1-vm` | 540 | ~1.7 |
| `C3` | `tlf-new-q4-35b-gen3` | `Qwen4-35B-A3B-FP8` | `feedback_mw_gen3.py` | `runs_newtasks/qwen4-35b-gen3` | `gpu-1-vm` | 540 | ~1.8 |

Estimated GPU time: ~`5.0` GPU-hours on `gpu-8-vm` (`Qwen3.8-27B-FP8`) and ~`5.3` GPU-hours on `gpu-1-vm` (`Qwen4-35B-A3B-FP8`) running in parallel (~`10.3` GPU-hours total; wall time ~`5.3` hours).

## Analysis plan, multiplicity, and reading rules

Implemented in `scripts/learned-feedback-eval/summarize_newtasks_larger.py` (`fe969c31c6e0`):

- **Per-comparison tests (`Q1`: `Gen-1 vs. Gen-0`; `Q2`: `Gen-3 vs. Gen-1`):** `T1` (task-level sign-flip across 27 $d_t$, primary), `T2` (layout-level sign-flip across 20 seeds), `T3` (exact two-sided McNemar across 540 pairs).
- **Holm families:** Models with all three arms complete (`540/540` finished normally, matching program hash and `code_commit`) enter `--models`. Holm adjustment applies over `--models` separately for `Q1` (`T1`, `T2`) and `Q2` (`T1`, `T2`). A 4-comparison Holm adjustment over `{Q1, Q2} × {models}` is additionally computed and reported descriptively.
- **Same-text defect guard (`Gen-3 vs. Gen-1`):** Any pair on the `10` same-text tasks (`200` per model) where `prompt` differs first sets `outcome = "not made"`, leaves p-values blank/`None`, and exits `1`. Same-text pairs where `reply` differs first (`reply_first`) are allowed and explicitly reported per model (`same_text_reply_first_pairs`).
- **Fixed reading rules (per question and model):** (1) Floor rule (`< 6` nonzero $d_t$ tasks) takes precedence over `> 5%` invalid steps; (2) `> 5%` invalid steps in either compared arm lists tests without a reading; (3) `all(p >= 0.05)` -> `"no difference shown"`; (4) `max(p1, p1_holm, p2, p2_holm, p3) < 0.05` and concordant direction -> `"established: ..."` matching `EXTENSION-NEWTASKS.md` Amendment 1 H6; (5) otherwise -> `"not established"`.
- **Secondary descriptive reports:** `Gen-3 vs. Gen-0` counts and raw p-values, `17` `position` vs. `10` `same-text` subsets, `5` plan-group tables, `scan()` reply counts, and arithmetic-free descriptive totals for Q1 and Q2.

## Stop rules and order of reading

- **Cut-off:** `2026-12-16 24:00` Taipei. No change to prompts, parser, tasks, seeds, or settings after the first job is submitted.
- **Node & resubmission (`RESUME=1`):** Every job of a model must run on its registered node (`gpu-8-vm` for `27B`, `gpu-1-vm` for `35B`); wrong-node runs are disqualified. Early stops are resubmitted on the same node with identical parameters and `RESUME=1`.
- **Void `<think>` / server rule:** Any raw reply containing `<think>` or `</think>`, or missing the expected vLLM version / `enable_thinking: False` / `Q4_ARGS`, voids that arm (repeated once; if void/unfinished again by cut-off, that model is dropped as `"not tested (unfinished)"`; if neither finishes, Step 3 is not run and `outcome = "not made"`).
- **Order of reading:**
  1. While jobs run: inspect ONLY Slurm state, `summary.json` file count, first `meta.json` identity fields, and `.err`/`.out` header/error lines; never read success flags or episode outcome lines.
  2. Step 2 (no scores): run `gen3_check/nlm_finalcheck.sh` across every contributing job ID for all six arms (`COMPLETED 0:0`, registered nodes, vLLM versions/flags, `540/540` normal episodes, `0` `<think>`, `code_commit = <CODE_COMMIT>`, matching knowledge copies). Commit Part 1 of `NEWTASKS-LARGER-MODELS-RESULTS.md` fixing `--models` before reading scores.
  3. Step 3: run `summarize_newtasks_larger.py --runs runs_newtasks --models <finished_models> --expect-commit <CODE_COMMIT> --out nlm_out` once.
  4. Step 4: run a blind standalone recomputation script (written before Step 3 outputs are seen, importing none of the repo summary scripts) confirming `0` mismatches against `nlm_out/*` before publishing `NEWTASKS-LARGER-MODELS-RESULTS.md`.

## What will not be claimed

- No extrapolation beyond these two models, these `27` STAY tasks, these `20` layouts, or `facts` level.
- No cross-node or cross-environment causal inference between `Qwen3.8-27B-FP8` (`gpu-8-vm`, `vLLM 0.34.0`) and `Qwen4-35B-A3B-FP8` (`gpu-1-vm`, `vLLM 0.35.0rc1.dev290`).
- Any single-run `Qwen4-35B-A3B-FP8` arm comparison must be read alongside its measured `same_text_reply_first_pairs` non-determinism and arithmetic-reply count under the unmodified registered parser.

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw.py` (`f3e39d1`, cluster) | `88c72993b4fc` |
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `mw_feedback/*.py` and `knowledge_mw/*.json` (cluster tree) | `248deefa5ea5` |
| `run_vllm_meta.py` (cluster evaluator that runs) | `098bf0e319d6` |
| `run_vllm_meta.py` (branch copy, not run) | `72965e530af4` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` |
| `mw_env.py` (cluster) | `f7477fd3bf02` |
| `summarize_newtasks_larger.py` | `fe969c31c6e0` |
| `tests/test_summarize_newtasks_larger.py` | `13aa0453a9be` |
