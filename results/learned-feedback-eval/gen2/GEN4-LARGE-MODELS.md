# Per-model program selection (Gen-4) on the two larger models: `Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8`

Written on 2026-12-15 UTC, before any job below is submitted. The commit that adds this file and
`scripts/learned-feedback/feedback_mw_gen4_q4.py` is the `CODE_COMMIT` recorded in every new episode.
Results will go into `GEN4-LARGE-MODELS-RESULTS.md` in this folder. No existing program, checkpoint, or
stored result is modified.

## Question

[`FOLLOWUPS.md`](FOLLOWUPS.md) (`F-C`) selected Gen-4 per model and plan family from stored `Gen-3 vs. Gen-1`
outcomes on the 27 external `STAY` tasks (`20` BED layouts per task) and evaluated Gen-4 against Gen-1 on
`20` fresh layout indices for the two smaller models (`Gemma-4-E4B-it` and `Qwen3.5-9B`).

Applying the exact same deterministic `F-C` selection rule (`Gen-3` position-stage state line for a plan family
whose `Gen-3 minus Gen-1` sum on position tasks > 0, `Gen-1` otherwise) to the stored `27` `STAY` task
results of the two larger models (`Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8`): does Gen-4 solve more episodes
than Gen-1 on the same `20` fresh layout indices?

## Family selection (derived before submission from stored BED-seed results)

From `results/learned-feedback-eval/gen2/newtasks_larger_per_task.csv` (`Qwen3.8-27B-FP8`, `n = 1` run per text)
and `results/learned-feedback-eval/gen2/qwen4_replicates_per_task.csv` (`Qwen4-35B-A3B-FP8`, pooled mean across
`3` replicates `r1..r3` per text) on the `17` tasks whose plan has a position stage:

| Plan family (position tasks) | `Qwen3.8-27B-FP8` (`Gen-1 -> Gen-3`) | `Qwen4-35B-A3B-FP8` 3-run mean (`Gen-1 -> Gen-3`) |
|---|---:|---:|
| `push` (`plate-slide`, `plate-slide-side`, `coffee-push`, 60) | `41 -> 40 (-1)` | `45.33 -> 39.33 (-6.00)` |
| `press` (`button-press`, `button-press-topdown-wall`, `button-press-wall`, `coffee-button`, `handle-press`, `handle-press-side`, 120) | `114 -> 116 (+2)` | `112.00 -> 112.33 (+0.33)` |
| `linear` (`window-open`, `window-close`, `handle-pull`, `handle-pull-side`, 80) | `41 -> 32 (-9)` | `48.33 -> 46.67 (-1.67)` |
| `rotate` (`door-close`, `door-lock`, `faucet-open`, `faucet-close`, 80) | `50 -> 48 (-2)` | `44.33 -> 52.67 (+8.33)` |

- **`Qwen3.8-27B-FP8`:** Only `{press}` has sum `> 0` (`+2`; already at `114/120 = 95.0%` under Gen-1, leaving small
  headroom). Reuses frozen `feedback_mw_gen4_e4b.py` (`8d003cfdb967`, `FAMILIES = {"press"}`; 6 tasks differ from Gen-1,
  21 tasks keep identical text).
- **`Qwen4-35B-A3B-FP8`:** `{press, rotate}` have sum `> 0` (`+0.33` and `+8.33`). Implemented in
  `feedback_mw_gen4_q4.py` (`7bac159ab3a6`, `FAMILIES = {"press", "rotate"}`; 10 tasks differ from Gen-1,
  17 tasks keep identical text), verified via `followups_replay_check.py` over `1,080` stored Qwen4 episodes (`19,020` steps,
  `0` mismatches, `0` coordinate/command violations).

## What is held fixed

- **Tasks (`27` `STAY` tasks) & Fresh Seeds (`20`):** Identical to `F-C` (`1, 2, 6, 8, 9, 11, 12, 14, 16, 18, 19, 20, 21, 25, 26, 28, 29, 30, 31, 32`).
- **Node & scheduling:** Node `gpu-8-vm` only (on `2026-12-15`, a `cgroups` probe on `gpu-6-vm` showed a co-scheduled MIG instance with `46,629 MiB` used GPU memory, which triggers the frozen `< 4000 MiB` guard). Jobs are queued after the active Opus-5.5 distillation jobs via `--dependency=afterany:...`.
- **`Qwen3.8-27B-FP8` setup (`n = 1` run per arm):** Model snapshot `/u701/x366li/hf_cache/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, `run_vllm_eval.sbatch` (`ba2e4daae4c8`), vLLM `0.34.0`, `run_vllm_meta.py` (`098bf0e319d6`), `eval_style = team`, `level = facts`, `enable_thinking = False`, `temperature = 0`, `max_tokens = 256`, `max_steps = 30`.
- **`Qwen4-35B-A3B-FP8` setup (`n = 3` replicates per arm `r1..r3`):** Model snapshot `/u701/x366li/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c`, `run_vllm_eval_ext.sbatch` (`0d4ce0543efb`), `VLLM_ENV = vllm-qwen4` (`0.35.0rc1.dev290`), `VLLM_USE_RUST_FRONTEND = 1`, `VLLM_SERVE_ARGS = "--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --language-model-only"`, `run_vllm_meta.py` (`098bf0e319d6`), `eval_style = team`, `level = facts`, `enable_thinking = False`, `temperature = 0`, `max_tokens = 256`, `max_steps = 30`. Note: this uses an updated cluster node (`gpu-8-vm`) and distinct fresh seeds relative to the stored `QWEN4-REPLICATES` BED runs on `gpu-1-vm`.

## Jobs

Approved on 2026-12-15: at most `16.00 GPU-hours` (`960 minutes` sum of Slurm limits).

| Job | Slurm name | Node | Replicate | Run root | Episodes | Limit |
|---|---|---|---|---|---:|---:|
| `L1` | `tlf-g4l-27b-g1` | `gpu-8-vm` | `27B` `Gen-1` (`n=1`) | `runs_gen4_large/qwen3.8-27b-gen1-fresh` | 540 | 02:00:00 |
| `L2` | `tlf-g4l-27b-g4` | `gpu-8-vm` | `27B` `Gen-4` (`n=1`) | `runs_gen4_large/qwen3.8-27b-gen4-fresh` | 540 | 02:00:00 |
| `Q1a` | `tlf-g4l-q4-g1-r1` | `gpu-8-vm` | `Qwen4` `Gen-1` `r1` | `runs_gen4_large/qwen4-35b-gen1-fresh-r1` | 540 | 02:00:00 |
| `Q4a` | `tlf-g4l-q4-g4-r1` | `gpu-8-vm` | `Qwen4` `Gen-4` `r1` | `runs_gen4_large/qwen4-35b-gen4-fresh-r1` | 540 | 02:00:00 |
| `Q1b` | `tlf-g4l-q4-g1-r2` | `gpu-8-vm` | `Qwen4` `Gen-1` `r2` | `runs_gen4_large/qwen4-35b-gen1-fresh-r2` | 540 | 02:00:00 |
| `Q4b` | `tlf-g4l-q4-g4-r2` | `gpu-8-vm` | `Qwen4` `Gen-4` `r2` | `runs_gen4_large/qwen4-35b-gen4-fresh-r2` | 540 | 02:00:00 |
| `Q1c` | `tlf-g4l-q4-g1-r3` | `gpu-8-vm` | `Qwen4` `Gen-1` `r3` | `runs_gen4_large/qwen4-35b-gen1-fresh-r3` | 540 | 02:00:00 |
| `Q4c` | `tlf-g4l-q4-g4-r3` | `gpu-8-vm` | `Qwen4` `Gen-4` `r3` | `runs_gen4_large/qwen4-35b-gen4-fresh-r3` | 540 | 02:00:00 |

## Tests, multiplicity, and reading rules

Following `F-C` (`FOLLOWUPS.md`) and `QWEN4-REPLICATES.md`:

- **`Qwen3.8-27B-FP8`:** `T2` = exact two-sided sign-flip test over the `20` per-layout differences; `T3` = exact two-sided McNemar test over the `540` pairs (`T1` task-level sign-flip reported descriptively only). Precedence: (1) `< 6` nonzero layouts -> floor rule; (2) `> 5%` invalid replies in an arm -> no reading; (3) same-text repeatability guard over the `21` unchanged tasks (`420` pairs): if `prompt_first > 0` or `> 2%` (`> 8` pairs) differ in binary success -> no reading; (4) `T2 >= 0.05` and `T3 >= 0.05` -> `"no difference shown"`; (5) `T2 < 0.05` raw & after Holm, `T3 < 0.05` raw, and concordant signs -> `"established: ..."`; else `"not established"`.
- **`Qwen4-35B-A3B-FP8` (`n = 3` replicates per arm):** `T2` = exact two-sided sign-flip test over the `20` replicate-mean per-layout differences $L_s = \sum_{t, r} (y_{\text{gen4},t,s,r} - y_{\text{gen1},t,s,r})$; `T3` = exact two-sided McNemar test over the `540` per-`(task, seed)` majority-vote outcomes (`>= 2/3` solves), with pooled `1,620`-pair counts reported descriptively. Same precedence without the single-run `> 2%` same-text repeatability exclusion (since `n = 3` replicates explicitly average Qwen4 server non-determinism, while `prompt_first == 0` is still enforced and within-arm / cross-arm `reply_first` divergence over `17` same-text tasks is reported descriptively).
- **Holm multiplicity (`m = 2`):** Holm adjustment over `{Qwen3.8-27B-FP8, Qwen4-35B-A3B-FP8}` on `T2` (`T3` stays raw). Descriptive sensitivity (without a test): per plan family, excluding `plate-slide-side`, and excluding all 3 constant-start tasks.

## Stop rules & order of reading

1. While jobs run, inspect only Slurm state, `summary.json` counts, `meta.json` identity fields, and log headers/errors; never read evaluated episode success flags.
2. Precheck all `8` arms without success counts (`COMPLETED 0:0`, `gpu-8-vm`, `enable_thinking: False`, `0` `<think>`, matching `CODE_COMMIT`, registered program hashes, `540/540` normal episodes per arm); commit Part 1 of `GEN4-LARGE-MODELS-RESULTS.md` before reading scores.
3. Run the summary analyzer once and cross-verify against an independent blind recomputation (`0` mismatches) before committing Part 2.

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `feedback_mw_gen4_e4b.py` | `8d003cfdb967` |
| `feedback_mw_gen4_q4.py` | `7bac159ab3a6` |
| `run_vllm_meta.py` | `098bf0e319d6` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` |
| `mw_env.py` | `f7477fd3bf02` |
| `fresh_layout_seeds.py` | `79f4e4216518` |
| `mw_feedback/*.py` + `knowledge_mw/*.json` tree | `248deefa5ea5` |
