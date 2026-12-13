# Three-Replicate Evaluation of `Qwen4-35B-A3B-FP8` on the 27 External Meta-World Tasks

Written on 2026-12-13 UTC, before any replicate-2 or replicate-3 job below is submitted. The commit adding this file is the `NEW_CODE_COMMIT` recorded in every newly launched `r2` and `r3` episode (`r1` episodes were executed under registration `NEWTASKS-LARGER-MODELS.md` commit `38015030d08ef0f5e74e76c69eea65cbc621d193`). Results will go into `QWEN4-REPLICATES-RESULTS.md` in this folder.

## Motivation

- In [`NEWTASKS-LARGER-MODELS-RESULTS.md`](NEWTASKS-LARGER-MODELS-RESULTS.md), single-run (`n = 1`) `Qwen4-35B-A3B-FP8` on `gpu-1-vm` (`vLLM 0.35.0rc1.dev290`, `Gen-0` `362/540`, `Gen-1` `346/540`, `Gen-3` `358/540`) exhibited **`133/200` (`66.5%`) `reply_first` divergence** across identical-prompt `same-text` `Gen-3 vs. Gen-1` pairs (`11` solved Gen-3 only vs. `11` solved Gen-1 only).
- Adding two independent replicates (`r2` and `r3`) for all three feedback arms (`Gen-0`, `Gen-1`, `Gen-3`) yields `n = 3` replicates per arm (`1,620` episodes per arm, `4,860` episodes total across `r1 + r2 + r3`), reducing server-side run-to-run variance on task/layout means and measuring exact **within-arm** (`r1 vs r2`, `r1 vs r3`, `r2 vs r3`) vs. **cross-arm** (`Gen-3 vs Gen-1`) reply divergence rates under identical prompts.

## Questions

Across all `27` `STAY` tasks (`20` BED layouts per task = `540` `(task, seed)` pairs per replicate, `n = 3` replicates per arm):

1. **Co-primary Q1 (`Gen-1` vs. `Gen-0`):** Averaging success indicators across `3` replicates per `(task, seed)`, does `Gen-1` change the solved rate relative to `Gen-0`?
2. **Co-primary Q2 (`Gen-3` vs. `Gen-1`):** Averaging success indicators across `3` replicates per `(task, seed)`, does reversing the `position`-stage state line (`Gen-3`) change the solved rate relative to `Gen-1`?

## What is held fixed

- **Tasks (`27` `STAY` tasks) & Seeds (`20`):** Identical to `NEWTASKS-LARGER-MODELS.md` (`401, 403-421`).
- **Programs:** `feedback_mw.py` (`88c72993b4fc`), `feedback_mw_gen1.py` (`5356fb6a3d51`), `feedback_mw_gen3.py` (`3450d61bfd17`).
- **Model, node, and server environment:** `Qwen4-35B-A3B-FP8` (`/u701/x366li/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c`) on **`gpu-1-vm`** via `run_vllm_eval_ext.sbatch` (`0d4ce0543efb`), `run_vllm_meta.py` (`098bf0e319d6`), `VLLM_ENV=vllm-qwen4` (`vLLM 0.35.0rc1.dev290`), `VLLM_USE_RUST_FRONTEND=1`, `VLLM_SERVE_ARGS="--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --language-model-only"`, `TEMPLATE_KWARGS='{"enable_thinking":false}'`, `max_steps = 30`, `temperature = 0`, `max_tokens = 256`, `facts` level.

## Jobs

| Arm & Replicate | Slurm job name | Source | Run root | Node | Episodes | Est. GPUh |
|---|---|---|---|---|---:|---:|
| `Gen-0 r1` | `tlf-new-q4-35b-gen0` (`8539`) | Stored (`38015030`) | `runs_newtasks/qwen4-35b-gen0` | `gpu-1-vm` | 540 | 1.70 (done) |
| `Gen-1 r1` | `tlf-new-q4-35b-gen1` (`8540`) | Stored (`38015030`) | `runs_newtasks/qwen4-35b-gen1` | `gpu-1-vm` | 540 | 1.84 (done) |
| `Gen-3 r1` | `tlf-new-q4-35b-gen3` (`8541`) | Stored (`38015030`) | `runs_newtasks/qwen4-35b-gen3` | `gpu-1-vm` | 540 | 1.83 (done) |
| `Gen-0 r2` | `tlf-q4-rep2-gen0` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen0-r2` | `gpu-1-vm` | 540 | ~1.8 |
| `Gen-1 r2` | `tlf-q4-rep2-gen1` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen1-r2` | `gpu-1-vm` | 540 | ~1.8 |
| `Gen-3 r2` | `tlf-q4-rep2-gen3` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen3-r2` | `gpu-1-vm` | 540 | ~1.8 |
| `Gen-0 r3` | `tlf-q4-rep3-gen0` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen0-r3` | `gpu-1-vm` | 540 | ~1.8 |
| `Gen-1 r3` | `tlf-q4-rep3-gen1` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen1-r3` | `gpu-1-vm` | 540 | ~1.8 |
| `Gen-3 r3` | `tlf-q4-rep3-gen3` | New (`NEW_CODE_COMMIT`) | `runs_newtasks/qwen4-35b-gen3-r3` | `gpu-1-vm` | 540 | ~1.8 |

Estimated new GPU time on `gpu-1-vm`: ~`10.7` GPU-hours across 6 sequential jobs (`r2` then `r3`).

## Analysis plan, multiplicity, and reading rules

Implemented in `scripts/learned-feedback-eval/summarize_qwen4_replicates.py` (`b826ef3cd055`, unit tests `test_summarize_qwen4_replicates.py` `ec8f6052cc83` passing `3/3` before submission):

- **Replicate-averaged inference (`Q1` and `Q2`):**
  - `T1` (primary): exact two-sided sign-flip test across the `27` scaled task differences $D_t = \sum_{s, r} (y_{\text{new},t,s,r} - y_{\text{old},t,s,r}) = 3 \bar{d}_t$.
  - `T2`: exact two-sided sign-flip test across the `20` scaled layout differences $L_s = \sum_{t, r} (y_{\text{new},t,s,r} - y_{\text{old},t,s,r})$.
  - `T3`: exact two-sided McNemar test on per-`(task, seed)` majority vote (`>= 2/3` solves) across the `540` pairs (pooled `1,620`-pair discordant counts additionally reported descriptively).
- **Holm multiplicity:** Holm adjustment over `{Q1, Q2}` separately for `T1` and `T2`; `T3` raw.
- **Same-text defect guard & within-arm variance:** Checks all `9` cross-arm `(Gen-3, Gen-1)` replicate pairs and `9` within-arm `(r1-r2, r1-r3, r2-r3)` replicate pairs on the `10` same-text tasks (`200` pairs each). Any `prompt_first > 0` sets `outcome = "not made"` and exits `1`. Both within-arm and cross-arm `reply_first` distributions are reported.
- **Reading rules:** Floor rule (`< 6` nonzero $D_t$ tasks); `> 5%` pooled invalid steps -> listed without a reading; `all(p >= 0.05)` -> `"no difference shown"`; `max(p1, p1_holm, p2, p2_holm, p3) < 0.05` and concordant direction -> `"established: ..."`; otherwise `"not established"`.

## Stop rules & order of reading

1. **While jobs run:** Inspect ONLY Slurm state, `summary.json` count, first `meta.json` identity fields, and `.err`/`.out` headers/errors; never read episode success outcomes.
2. **Step 2 (no scores):** Audit all `9` arms (`COMPLETED 0:0`, `gpu-1-vm`, vLLM `0.35.0rc1.dev290`, `enable_thinking: False`, `540/540` normal episodes, `0` `<think>`, matching `r1` commit `38015030` and `r2/r3` commit `<NEW_CODE_COMMIT>`); commit Part 1 of `QWEN4-REPLICATES-RESULTS.md` before reading scores.
3. **Step 3:** Run `summarize_qwen4_replicates.py --runs runs_newtasks --expect-commit <NEW_CODE_COMMIT> --out q4rep_out` once.
4. **Step 4:** Run a blind standalone recomputation script (`independent_recompute_q4rep.py`, stdlib-only, written before Step 3 outputs exist) confirming `0` mismatches against all five `q4rep_out/*` files before publishing Part 2.

## What will not be claimed

- No generalization beyond `Qwen4-35B-A3B-FP8`, these `27` `STAY` tasks, these `20` layouts, `facts` level, or `vLLM 0.35.0rc1.dev290` on `gpu-1-vm`.

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw.py` | `88c72993b4fc` |
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `run_vllm_meta.py` | `098bf0e319d6` |
| `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` |
| `mw_env.py` | `f7477fd3bf02` |
| `summarize_qwen4_replicates.py` | `b826ef3cd055` |
| `tests/test_summarize_qwen4_replicates.py` | `ec8f6052cc83` |
