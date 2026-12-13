# Gen-3 development-seed gate results

Registration: [`GEN3-GATE.md`](GEN3-GATE.md) (`CODE_COMMIT`: `f6f9310bac8ca87f10f66781933ee9b3d8cf0ad9`, adding `feedback_mw_gen3.py` sha256 `3450d61bfd17`). This file records the completed runs, pre-score checks, gate outcome, descriptive breakdown, and independent recomputation for the two development-seed gate jobs on seeds `101-130`.

**Gate outcome: `passed` (`eligible_for_further_evaluation: true`).** On the development seeds `101-130` (`30` seeds = `18` layouts per task), Gen-3 scored `135.83` of `324` (`240/540` raw) against Gen-1's `123.00` (`210/540` raw), and `Qwen3.5-9B stick-push` tied Gen-1 at `5.33` of `18` (`8/30` raw). Both G1 and G2 hold under both the layout-score rule and the raw-count rule, with `0` invalid replies across `10,548` steps.

**Scope qualifier:** As fixed in [`GEN3-GATE.md`](GEN3-GATE.md), these are the design seeds on which Gen-3's position-line change was chosen out of candidate b, and no statistical test is run here. **This is a screen on the design seeds 101-130 without a test ("passed the screen on its design seeds"); it does not show that Gen-3 is better than Gen-1 on held-out tasks or layouts, nor does it show that the position line alone explains candidate b's gain.**

---

## Jobs & pre-score audit checks

Times are UTC on `2026-12-13`. Both jobs ran once on `gpu-1-vm` with `run_vllm_eval.sbatch` (`ba2e4daae4c8`), the cluster copy of `run_vllm_meta.py` (`098bf0e319d6`, from commit `6909491`), `TEMPLATE_KWARGS='{"enable_thinking":false}'`, and vLLM `0.34.0`.

| Job | Run | Model | State | Submitted / Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|
| `8507` | D3-q | `Qwen/Qwen3.5-9B` | `COMPLETED 0:0` | `05:24:34` | `06:05:57` | `00:41:23` | `gpu-1-vm` |
| `8508` | D3-g | `google/gemma-4-E4B-it` | `COMPLETED 0:0` | `06:05:57` | `06:44:02` | `00:38:05` | `gpu-1-vm` |

- Total GPU time: `1:19:28` (`1.32` GPU-hours).
- Order of reading Step 2 (`gen3_finalcheck.sh 8507 8508`, Slurm no-GPU check at `2026-12-13T06:44:25Z` on `gpu-2-vm`, run before any score or gate output was read):
  - `Qwen3.5-9B` (`runs/qwen3.5-9b-gen3`): `270/270` episodes finished normally, `4,782` steps, `0` invalid replies (`0.00%`), `0` replies with `<think>` or `</think>`, `21,051,544` prompt tokens, `118,493` completion tokens (`21,170,037` total), `2,236.59 s` eval wall (`8.28 s` / episode), `0` stderr traceback/error lines.
  - `Gemma-4-E4B-it` (`runs/gemma-4-e4b-gen3`): `270/270` episodes finished normally, `5,766` steps, `0` invalid replies (`0.00%`), `0` replies with `<think>` or `</think>`, `25,785,574` prompt tokens, `147,338` completion tokens (`25,932,912` total), `2,046.01 s` eval wall (`7.58 s` / episode), `0` stderr traceback/error lines.
  - All `540` `meta.json` files record `feedback_program_sha = 3450d61bfd17`, `code_commit = f6f9310bac8ca87f10f66781933ee9b3d8cf0ad9`, `max_steps = 30`, `temperature = 0.0`, `max_tokens = 256`, `feedback_level = facts`.
  - Both server logs show `vLLM version 0.34.0` and `non-default args` identical to the corresponding Gen-1 jobs (`8385` and `8386`) apart from `port` (`8507` / `8508`) and `served_model_name` (`qwen3.5-9b-gen3` / `gemma-4-e4b-gen3`). Both run roots hold the exact nine knowledge-file copies as in the Gen-1 run roots.

---

## Gate summary

Source: `gen3_gate.json`, produced by `summarize_gen3_gate.py` (`d61ccebf9a8c`) in Order of reading Step 3 (`--expect-commit f6f9310bac8ca87f10f66781933ee9b3d8cf0ad9`, exit code `0`).

- **Reference reproduction:** Gen-0 selection score `104.533` (`176` of `540`; `Qwen3.5-9B stick-push` `12.333`), Gen-1 selection score `123.000` (`210` of `540`; `Qwen3.5-9B stick-push` `5.333`). Both match [`GEN3-GATE.md`](GEN3-GATE.md).
- **G1 (selection score, 0 to 324):** Gen-3 **`135.83`** (`240/540` raw) vs. Gen-1 **`123.00`** (`210/540` raw; Gen-0 `104.53`, `176/540`) — **holds** (layout and raw versions).
- **G2 (`Qwen3.5-9B` `stick-push`):** Gen-3 **`5.33 / 18`** (`8/30` raw) vs. Gen-1 **`5.33 / 18`** (`8/30` raw; Gen-0 `12.33`, `19/30`) — **holds** (ties pass under both versions).
- **Interpretability (invalid replies <= 5%):** `Qwen3.5-9B` `0 / 4,782` (`0.00%`), `Gemma-4-E4B-it` `0 / 5,766` (`0.00%`) — **interpretable**.
- **Two-cell fixed reading (raw counts out of 30; not a gate condition):** `Qwen3.5-9B` `button-press-topdown` **`25/30`** (Gen-1 `4/30`, candidate b `24/30`, halfway count `14`) and `Gemma-4-E4B-it` `drawer-close` **`12/30`** (Gen-1 `6/30`, candidate b `14/30`, halfway count `10`). Pre-registered reading: **"the position line alone reproduces at least half of candidate b's gain on both cells (design seeds)."**

---

## Per-model and per-task scores (development seeds 101-130)

Source: [`gen3_dev.csv`](gen3_dev.csv). Each cell gives `successes/30` followed by the `18`-layout score in parentheses. Tasks in **bold** have a `position` stage; the other four (`reach`, `hand-insert`, `assembly`, `push`) use Gen-1's identical prompt text at every step.

### Qwen3.5-9B

| Task | Group | Gen-0 | Gen-1 | Gen-3 | Gen-3 minus Gen-1 (layout) |
|---|---|---:|---:|---:|---:|
| `reach` | same text | 30/30 (18.000) | 30/30 (18.000) | 30/30 (18.000) | +0.000 |
| `hand-insert` | same text | 23/30 (12.000) | 24/30 (13.000) | 24/30 (13.000) | +0.000 |
| `assembly` | same text | 0/30 (0.000) | 0/30 (0.000) | 0/30 (0.000) | +0.000 |
| `push` | same text | 21/30 (12.000) | 24/30 (13.000) | 24/30 (13.000) | +0.000 |
| **`button-press-topdown`** | position | 1/30 (1.000) | 4/30 (4.000) | 25/30 (15.500) | **+11.500** |
| **`drawer-open`** | position | 0/30 (0.000) | 4/30 (3.000) | 2/30 (1.000) | -2.000 |
| **`door-open`** | position | 0/30 (0.000) | 0/30 (0.000) | 1/30 (1.000) | +1.000 |
| **`stick-push`** | position | 19/30 (12.333) | 8/30 (5.333) | 8/30 (5.333) | +0.000 |
| **`drawer-close`** | position | 22/30 (11.000) | 27/30 (16.000) | 28/30 (17.000) | +1.000 |
| **All 9 tasks** | - | **116/270 (66.333)** | **121/270 (72.333)** | **142/270 (83.833)** | **+11.500** |

- Five position tasks (`150` seeds): Gen-3 `39.83` vs. Gen-1 `28.33` (`+11.50`); raw `64` vs. `43`.
- Four same-text tasks (`120` seeds): Gen-3 `44.00` vs. Gen-1 `44.00` (`+0.00`); raw `78` vs. `78`.
- Leave-one-cell-out largest absolute difference: without `button-press-topdown` (`+11.50`), Gen-3 minus Gen-1 on the remaining eight tasks is `+0.00`.

### Gemma-4-E4B-it

| Task | Group | Gen-0 | Gen-1 | Gen-3 | Gen-3 minus Gen-1 (layout) |
|---|---|---:|---:|---:|---:|
| `reach` | same text | 30/30 (18.000) | 30/30 (18.000) | 30/30 (18.000) | +0.000 |
| `hand-insert` | same text | 8/30 (5.000) | 12/30 (5.167) | 12/30 (5.167) | +0.000 |
| `assembly` | same text | 0/30 (0.000) | 0/30 (0.000) | 0/30 (0.000) | +0.000 |
| `push` | same text | 12/30 (8.000) | 13/30 (5.000) | 13/30 (5.000) | +0.000 |
| **`button-press-topdown`** | position | 0/30 (0.000) | 21/30 (11.000) | 22/30 (11.500) | +0.500 |
| **`drawer-open`** | position | 0/30 (0.000) | 0/30 (0.000) | 3/30 (2.000) | +2.000 |
| **`door-open`** | position | 0/30 (0.000) | 0/30 (0.000) | 0/30 (0.000) | +0.000 |
| **`stick-push`** | position | 8/30 (5.200) | 7/30 (6.500) | 6/30 (4.333) | -2.167 |
| **`drawer-close`** | position | 2/30 (2.000) | 6/30 (5.000) | 12/30 (6.000) | +1.000 |
| **All 9 tasks** | - | **60/270 (38.200)** | **89/270 (50.667)** | **98/270 (52.000)** | **+1.333** |

- Five position tasks (`150` seeds): Gen-3 `23.83` vs. Gen-1 `22.50` (`+1.33`); raw `43` vs. `34`.
- Four same-text tasks (`120` seeds): Gen-3 `28.17` vs. Gen-1 `28.17` (`+0.00`); raw `55` vs. `55`.
- `Gemma-4-E4B-it stick-push` (descriptive; `275` recorded Gen-1 position-stage steps): Gen-3 `6/30` (`4.33 / 18`) vs. Gen-1 `7/30` (`6.50 / 18`).
- Leave-one-cell-out largest absolute difference: without `stick-push` (`-2.17`), Gen-3 minus Gen-1 on the remaining eight tasks is `+3.50`.

### Both models combined

- **Gen-3 minus Gen-1 over both models:** `+12.83` layout score (`135.83` vs. `123.00`). Without the single cell with the largest absolute difference (`Qwen3.5-9B button-press-topdown`, `+11.50`), the remaining 17 cells sum to `+1.33`.
- **Model-task cell signs (layout score):**
  - `10` position cells: Gen-3 above Gen-1 in `6`, equal in `2`, below in `2`.
  - `8` same-text cells: Gen-3 above Gen-1 in `0`, equal in `8`, below in `0`.

---

## Episode comparison: Gen-3 against stored Gen-1

Source: [`gen3_vs_gen1_episodes.csv`](gen3_vs_gen1_episodes.csv). Every `(model, task, seed)` pair (`540` total) compares the recorded prompt/reply trace between Gen-3 and stored Gen-1.

| Model | Task | Group | Identical throughout | Prompt differs first | Reply differs first | Length only | Solved Gen-3 only | Solved Gen-1 only |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` | `reach` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Qwen3.5-9B` | `hand-insert` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Qwen3.5-9B` | `assembly` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Qwen3.5-9B` | `push` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Qwen3.5-9B` | `button-press-topdown` | position | 0 | 30 | 0 | 0 | 22 | 1 |
| `Qwen3.5-9B` | `drawer-open` | position | 0 | 30 | 0 | 0 | 2 | 4 |
| `Qwen3.5-9B` | `door-open` | position | 0 | 30 | 0 | 0 | 1 | 0 |
| `Qwen3.5-9B` | `stick-push` | position | 20 | 10 | 0 | 0 | 0 | 0 |
| `Qwen3.5-9B` | `drawer-close` | position | 0 | 30 | 0 | 0 | 1 | 0 |
| `Gemma-4-E4B-it` | `reach` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Gemma-4-E4B-it` | `hand-insert` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Gemma-4-E4B-it` | `assembly` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Gemma-4-E4B-it` | `push` | same text | 30 | 0 | 0 | 0 | 0 | 0 |
| `Gemma-4-E4B-it` | `button-press-topdown` | position | 0 | 30 | 0 | 0 | 6 | 5 |
| `Gemma-4-E4B-it` | `drawer-open` | position | 0 | 30 | 0 | 0 | 3 | 0 |
| `Gemma-4-E4B-it` | `door-open` | position | 0 | 30 | 0 | 0 | 0 | 0 |
| `Gemma-4-E4B-it` | `stick-push` | position | 10 | 20 | 0 | 0 | 2 | 3 |
| `Gemma-4-E4B-it` | `drawer-close` | position | 0 | 30 | 0 | 0 | 9 | 3 |

- Across all `240` same-text pairs (`120` per model), `240/240` (`100%`) are identical throughout (`0` prompt-first, `0` reply-first).
- Across all `300` position-task pairs, `20` Qwen `stick-push` pairs and `10` Gemma `stick-push` pairs never reached the `position` stage and stayed identical throughout; every differing pair differed first in the prompt (`130/130` for Qwen, `140/140` for Gemma), with `0` reply-first differences observed across all `540` pairs for either model.

---

## Independent recomputation & artifacts

- **Order of reading Step 4:** A standalone script (`independent_recompute.py`, run via Slurm without GPU and importing neither `summarize_gen3_gate.py` nor `summarize_gen2.py`) recomputed every count, layout score, gate condition, invalid-reply count, cell sign breakdown, two-cell reading, and pairwise comparison directly from raw episode `summary.json`, `meta.json`, and `steps.jsonl` files, finding `0` mismatches against [`gen3_gate.json`](gen3_gate.json), [`gen3_dev.csv`](gen3_dev.csv), and [`gen3_vs_gen1_episodes.csv`](gen3_vs_gen1_episodes.csv).
- **Files added alongside this report:**
  - [`gen3_gate.json`](gen3_gate.json)
  - [`gen3_dev.csv`](gen3_dev.csv)
  - [`gen3_vs_gen1_episodes.csv`](gen3_vs_gen1_episodes.csv)
- **What follows:** Gen-3 is now eligible for a single separately registered evaluation on the `27` MetaWorld tasks outside the nine (`EXTENSION-NEWTASKS.md`, using all `27` tasks and matching node placement: `Qwen3.5-9B` on `gpu-8-vm`, `Gemma-4-E4B-it` on `gpu-1-vm`). No evaluation on those tasks has been registered or run here.

---

## Record of the submission and of the closing steps

Added after the commit that added this file (`3ea269e`). Times are UTC on `2026-12-13`.

**Submission.** Both jobs were submitted at `05:24:34` with `submit_gen3_jobs.sh` (sha256, first 16: `a4deea75fad26da8`; kept outside the repository, as `GEN3-GATE.md` says). The script printed the same hashes before the first submission (`05:24:34`) and after the second (`05:24:39`): `run_vllm_meta.py` `098bf0e319d6`, `run_vllm_eval.sbatch` `ba2e4daae4c8`, `feedback_mw_gen3.py` `3450d61bfd17`, `feedback_mw_gen1.py` `5356fb6a3d51`, `feedback_mw.py` `88c72993b4fc`, `mw_env.py` `f7477fd3bf02`, and `248deefa5ea5` for `mw_feedback/*.py` with `knowledge_mw/*.json`. No variable of the refused pattern was set in the submitting shell. Each job had a time limit of two hours. There was no resubmission: every episode of a run root comes from one job. Other scripts kept outside the repository: `gen3_watch.sh` `b90a460527fd8f24`, `gen3_finalcheck.sh` `c006c0af193c24c3`, `ext_infra_check.py` `aa7f550f4fd4f576`.

**Who ran what.** Two working sessions followed the two jobs in parallel. Each ran the step-2 check before the gate script ran: Slurm job `8511` (`06:44:22`, `gpu-8-vm`) and Slurm job `8512` (`06:44:24`, `gpu-2-vm`; the run cited above). A third run of the same check (`8518`, `06:46:16`) was started by a watcher after the gate output existed; the check reads no score. `summarize_gen3_gate.py` was run once, in Slurm job `8513` (`06:44:44` to `06:44:50`, `gpu-2-vm`, no GPU), with the registered commit as `--expect-commit` and `gen3_out` as the output folder. The three tables in this folder are byte-identical to its output (sha256, first 16: `gen3_dev.csv` `cd6d26779da1b039`, `gen3_gate.json` `c70b36ad332da3d3`, `gen3_vs_gen1_episodes.csv` `0621e081969ecfdf`). A second call from the other session (Slurm job `8514`, `06:44:51`) found `gen3_out` in place and stopped before it ran the script.

**The recomputations.** There are two, and only the second is blind.

1. `independent_recompute.py` (sha256, first 16: `5ec6751e9f93f581`; on the cluster in `gen3_out/`, not in the repository; Slurm job `8516`, after a first attempt, `8515`, that failed) is a second implementation that imports neither the gate script nor `summarize_gen2.py`. It was written after the output of the gate script had been read: it asserts the two-cell counts 25 and 12. It is the recomputation named in the section above.
2. Two further recomputations were made without sight of the result. Two agents were each given the episode records and the definitions of `GEN3-GATE.md`, and no access to the gate script, to its output or to this file; each wrote its own code. Each returned 236 values that the gate script also reports: raw count and layout score of the 54 cells, selection scores and raw totals, the stick-push values, the gate in both versions, the 18 rows of the episode comparison, the invalid replies, the two cells and the cell counts. No value differs from the gate script's files, and the two agree with each other. One of them also computed the scores with exact fractions (Gen-3 815/6, Gen-0 1568/15, Gen-1 123) and checked the seed-to-layout rule against the records: grouping the 30 seeds by identical reset observation gives the same 18 groups as the rule, on reach and on push. Both found 270 finished episodes in every run root, the registered program hash and commit in all 540 Gen-3 episodes, and no reply that contains `<think>` or `</think>`.
