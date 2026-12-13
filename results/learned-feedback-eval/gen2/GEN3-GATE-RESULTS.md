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
- **G1 (combined selection score over 324 layouts):** Gen-3 **`135.83`** (`240/540` raw) vs. Gen-1 **`123.00`** (`210/540` raw; Gen-0 `104.53`, `176/540`) — **holds** (layout and raw versions).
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
