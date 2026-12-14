# Four-Model Synthesis on the 27 External Meta-World Tasks (`Gen-0 -> Gen-1 -> Gen-3`)

This synthesis integrates the independently verified results from [`EXTENSION-NEWTASKS-RESULTS.md`](EXTENSION-NEWTASKS-RESULTS.md), [`GEN3-NEWTASKS-RESULTS.md`](GEN3-NEWTASKS-RESULTS.md), and [`NEWTASKS-LARGER-MODELS-RESULTS.md`](NEWTASKS-LARGER-MODELS-RESULTS.md) across all four open-weight models evaluated on the `27` external `STAY` tasks (`20` registered BED start layouts per task = `540` paired episodes per arm, `facts` level, `enable_thinking = False`, `max_steps = 30`), together with verbatim qualitative trajectory diagnostics and a slide map for the `2026-12-16` team presentation.

> **Reproducibility & Verification:** All unified numbers and charts in this report are deterministically generated from the committed summary artifacts by [`synthesize_27tasks_4models.py`](../../../scripts/learned-feedback-eval/synthesize_27tasks_4models.py), which asserts agreement with `gen3_newtasks_summary.json` and `newtasks_larger_summary.json`. Verbatim trajectory excerpts are read directly from `runs_newtasks/<arm>/facts/*/run_*/steps.jsonl`.

---

## 1. Executive Summary & Strict Scope Caveats

1. **`Gen-1` (signed per-axis offsets + explicit algebraic targets + low-z/repeat hints) unlocks `Qwen3.8-27B-FP8`, whereas `Qwen4-35B-A3B-FP8` shows no net shift:**
   - On `Qwen3.8-27B-FP8`, `Gen-1` lifts solved episodes from **`236/540` (`43.7%`) to `350/540` (`64.8%`)** (`+114`, `154` only Gen-1 vs. `40` only Gen-0, `16` tasks up / `3` down / `8` equal; `T1 p = 0.001076`, `Holm 2 = 0.002151`, `T2 p = 0.000002`, `T3 p < 1e-16`) — the **only** comparison among the four models that meets every pre-registered establishment criterion (`established`).
   - On `Qwen3.5-9B` (`187 -> 235/540`, `+48`, `not established`) and `Gemma-4-E4B-it` (`141 -> 165/540`, `+24`, `not established`), layout-level (`T2`) and episode-level (`T3`) tests fall below `0.05` after Holm, whereas the primary task-level test (`T1`) does not because large positive and negative task weights cancel (`window-close` `-19` on `9B`, `handle-press` `-10` on `E4B`).
   - On `Qwen4-35B-A3B-FP8`, `Gen-0` already starts near `Qwen3.8-27B-FP8`'s post-improvement level (`362/540`, `67.0%`), and `Gen-1` settles at `346/540` (`-16`, `no difference shown`): `press plan` gains `+20` (`92/120 -> 112/120`), offset by drops on `rotate plan` (`-15`) and `same-text` tasks (`-27`, led by `plate-slide-back-side` `16 -> 2/20`).
2. **`Gen-3` (reversing the `position`-stage sentence from hand-from-contact to contact-from-hand) produces no established overall difference (`Q2`) over `Gen-1` on any of the four models:**
   - `Gemma-4-E4B-it`: `165 -> 163/540` (`-2`, `no difference shown`)
   - `Qwen3.5-9B`: `235 -> 267/540` (`+32`, `not established`; `T2 p = 0.006439`, `T3 p = 0.007624`, but `T1 p = 0.337646` due to opposing weights such as `window-close` `+19` vs. `door-close` `-17`)
   - `Qwen3.8-27B-FP8`: `350 -> 340/540` (`-10`, `no difference shown`; `handle-pull` `-8`)
   - `Qwen4-35B-A3B-FP8`: `346 -> 358/540` (`+12`, `no difference shown`; `rotate plan` `+15`, `handle-pull` `-5`)
   - Overall `Gen-3 vs. Gen-0` descriptive gains are `+22` (`E4B`), `+80` (`9B`), `+104` (`27B`), and `-4` (`35B`).
3. **Runtime determinism and registered-parser audit (`10` `same-text` tasks = `200` identical-prompt pairs):**
   - `Gemma-4-E4B-it`, `Qwen3.5-9B`, and `Qwen3.8-27B-FP8` all achieved **`200/200` (`100%`) byte-identical trajectories** when prompts matched (`0` `reply_first`, `0` `prompt_first`), with `0`–`3` invalid steps per `540` episodes (`0.00%`–`0.04%`).
   - Under `vLLM 0.35.0rc1.dev290` + FP8 serve flags on `gpu-1-vm`, **`Qwen4-35B-A3B-FP8` diverged first in the model reply on `133/200` (`66.5%`) identical-prompt pairs** (`11` solved Gen-3 only vs. `11` solved Gen-1 only) and had `52` (`0.61%`), `69` (`0.76%`), and `86` (`0.97%`) invalid replies across `Gen-0/1/3`.

> **Non-negotiable Scope Qualifiers (must appear on slides):**
> - No extrapolation beyond these `4` models, `27` external `STAY` tasks (`dial-turn` excluded at readiness check), `20` start layouts, or `facts` feedback level.
> - **Never pool across models** and **never draw cross-node/cross-environment causal conclusions** between `gpu-8-vm` (`9B`, `27B`, `vLLM 0.34.0`) and `gpu-1-vm` (`E4B` `vLLM 0.34.0`; `35B` `vLLM 0.35.0rc1.dev290` + Q4 FP8 flags).
> - Every `Qwen4-35B-A3B-FP8` single-run (`n = 1`) comparison must be interpreted alongside its measured `133/200` (`66.5%`) run-to-run variation (`50/234` earlier in `EXTENSION-PARSER-RESULTS.md`) and registered parser behavior (`run_vllm_meta.py` `098bf0e319d6`).

---

## 2. Unified 4-Model 27-Task Quantitative Synthesis

### Overview Table (`540` paired episodes per arm; `18.70` total GPU-hours across all 12 arms)

Sources: [`four_models_27tasks_overview.csv`](../tables/four_models_27tasks_overview.csv) and [`four_models_27tasks_progression.svg`](../figures/four_models_27tasks_progression.svg).

| Model (Node, vLLM) | GPUh (3 arms) | Gen-0 | Gen-1 | Gen-3 | Q1 (`1-0`) `d` (1 / 0) | Q1 T1 `p` (Holm 2) | Q1 Reading | Q2 (`3-1`) `d` (3 / 1) | Q2 T1 `p` (Holm 2) | Q2 Reading | Same-text `reply_first` | Invalid `G0 / G1 / G3` |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|
| `Gemma-4-E4B-it` (`gpu-1-vm`, `0.34.0`) | 3.83 | 141 (`26.1%`) | 165 (`30.6%`) | 163 (`30.2%`) | `+24` (`72 / 48`) | 0.4568 (0.5025) | **not established** | `-2` (`32 / 34`) | 0.9473 (0.9473) | **no diff shown** | `0 / 200` | `0 / 0 / 0` |
| `Qwen3.5-9B` (`gpu-8-vm`, `0.34.0`) | 3.89 | 187 (`34.6%`) | 235 (`43.5%`) | 267 (`49.4%`) | `+48` (`119 / 71`) | 0.2513 (0.5025) | **not established** | `+32` (`84 / 52`) | 0.3376 (0.6753) | **not established** | `0 / 200` | `0 / 0 / 0` |
| `Qwen3.8-27B-FP8` (`gpu-8-vm`, `0.34.0`) | 5.60 | 236 (`43.7%`) | 350 (`64.8%`) | 340 (`63.0%`) | `+114` (`154 / 40`) | 0.0011 (0.0022) | **established** | `-10` (`20 / 30`) | 0.4258 (0.7126) | **no diff shown** | `0 / 200` | `0 / 3 / 1` |
| `Qwen4-35B-A3B-FP8` (`gpu-1-vm`, `0.35.0rc1.dev290`) | 5.38 | 362 (`67.0%`) | 346 (`64.1%`) | 358 (`66.3%`) | `-16` (`81 / 97`) | 0.5372 (0.5372) | **no diff shown** | `+12` (`62 / 50`) | 0.3563 (0.7126) | **no diff shown** | `133 / 200` | `52 / 69 / 86` |

- **Secondary layout/episode (`T2`, `T3`) & descriptive `Gen-3 vs. Gen-0`:**
  - `Gemma-4-E4B-it`: Q1 `T2 p = 0.008224 (Holm 0.008224)`, `T3 p = 0.035324`; Q2 `T2 p = 0.902531`, `T3 p = 0.902159`; `Gen-3 vs. Gen-0`: `+22` (raw `T1 p = 0.411560`, `T2 p = 0.090576`, `T3 p = 0.060938`).
  - `Qwen3.5-9B`: Q1 `T2 p = 0.000519 (Holm 0.001038)`, `T3 p = 0.000613`; Q2 `T2 p = 0.006439 (Holm 0.012878)`, `T3 p = 0.007624`; `Gen-3 vs. Gen-0`: `+80` (raw `T1 p = 0.026265`, `T2 p = 0.000015`, `T3 p = 0.000000`).
  - `Qwen3.8-27B-FP8`: Q1 `T2 p = 0.000002 (Holm 0.000004)`, `T3 p = 0.000000`; Q2 `T2 p = 0.180298 (Holm 0.360596)`, `T3 p = 0.202639`; `Gen-3 vs. Gen-0`: `+104` (raw `T1 p = 0.002872`, `T2 p = 0.000002`, `T3 p = 0.000000`).
  - `Qwen4-35B-A3B-FP8`: Q1 `T2 p = 0.225235 (Holm 0.225235)`, `T3 p = 0.260829`; Q2 `T2 p = 0.304688 (Holm 0.360596)`, `T3 p = 0.298593`; `Gen-3 vs. Gen-0`: `-4` (raw `T1 p = 0.902312`, `T2 p = 0.809814`, `T3 p = 0.812616`).

![Four-Model Progression on 27 External Tasks](../figures/four_models_27tasks_progression.svg)

### Plan-Group & Subset Breakdown (`position` `17` vs. `same text` `10`)

Sources: [`four_models_27tasks_by_plan.csv`](../tables/four_models_27tasks_by_plan.csv), [`four_models_27tasks_plan_deltas.svg`](../figures/four_models_27tasks_plan_deltas.svg), and [`four_models_27tasks_heatmap.svg`](../figures/four_models_27tasks_heatmap.svg).

| Plan / Subset (`eps/model`) | `Gemma-4-E4B-it` (`G0 / G1 / G3`) | `Qwen3.5-9B` (`G0 / G1 / G3`) | `Qwen3.8-27B-FP8` (`G0 / G1 / G3`) | `Qwen4-35B-A3B-FP8` (`G0 / G1 / G3`) |
|---|---:|---:|---:|---:|
| `no position stage` (`100`) | `34 / 32 / 32` (`-2`, `+0`) | `26 / 31 / 31` (`+5`, `+0`) | `41 / 42 / 42` (`+1`, `+0`) | `55 / 46 / 48` (`-9`, `+2`) |
| `push plan` (`160`) | `46 / 47 / 44` (`+1`, `-3`) | `59 / 74 / 85` (`+15`, `+11`) | `82 / 103 / 102` (`+21`, `-1`) | `109 / 98 / 92` (`-11`, `-6`) |
| `press plan` (`120`) | `37 / 37 / 54` (`+0`, `+17`) | `49 / 73 / 83` (`+24`, `+10`) | `77 / 114 / 116` (`+37`, `+2`) | `92 / 112 / 113` (`+20`, `+1`) |
| `linear plan` (`80`) | `16 / 36 / 24` (`+20`, `-12`) | `27 / 16 / 43` (`-11`, `+27`) | `17 / 41 / 32` (`+24`, `-9`) | `50 / 49 / 49` (`-1`, `+0`) |
| `rotate plan` (`80`) | `8 / 13 / 9` (`+5`, `-4`) | `26 / 41 / 25` (`+15`, `-16`) | `19 / 50 / 48` (`+31`, `-2`) | `56 / 41 / 56` (`-15`, `+15`) |
| **`subset: position` (`340`)** | `66 / 96 / 94` (`+30`, `-2`) | `127 / 150 / 182` (`+23`, `+32`) | `145 / 246 / 236` (`+101`, `-10`) | `235 / 246 / 258` (`+11`, `+12`) |
| **`subset: same text` (`200`)** | `75 / 69 / 69` (`-6`, `+0`) | `60 / 85 / 85` (`+25`, `+0`) | `91 / 104 / 104` (`+13`, `+0`) | `127 / 100 / 100` (`-27`, `+0`) |
| **`all (27 STAY)` (`540`)** | `141 / 165 / 163` (`+24`, `-2`) | `187 / 235 / 267` (`+48`, `+32`) | `236 / 350 / 340` (`+114`, `-10`) | `362 / 346 / 358` (`-16`, `+12`) |

![Plan-Group and Subset Success-Rate Changes](../figures/four_models_27tasks_plan_deltas.svg)

![Per-Task Divergence Matrix Across 27 Tasks](../figures/four_models_27tasks_heatmap.svg)

---

## 3. Cross-Benchmark Context (For the 12/16 Story Arc)

Connecting all verified suites in `results/learned-feedback-eval/` (`Original 8 / Cleaned 8` [`README.md`](../README.md), `32 fresh layouts` [`gen2/README.md`](README.md), `Larger Models 32` [`EXTENSION-MODELS-RESULTS.md`](EXTENSION-MODELS-RESULTS.md), `Parser Sensitivity` [`EXTENSION-PARSER-RESULTS.md`](EXTENSION-PARSER-RESULTS.md), and the `27` external tasks):

| Suite / Experiment | Scope & Bed | Key Models Tested | Core Headline Numbers | Reference |
|---|---|---|---|---|
| **Baseline & Distillation (`PR #8/#9`)** | `12` tasks (`Original 8`, `Cleaned 8`), seeds `101–130` (`240`/suite); `20.77` GPUh | `1.7B`, `E4B`, `9B`, `14B` + `distill/none` (`1.7B, E4B, 9B`) | On Unseen-6 (`Original 8`), distilled `9B` (`22.8%`) & `E4B` (`22.8%`) memorize `Seen-2` (`100%`) while `9B/facts` reaches `35.0%` (`direction` `55.6%`) | [`../README.md`](../README.md), [`seen_vs_unseen_generalization.svg`](../figures/seen_vs_unseen_generalization.svg), [`pareto_success_vs_tokens.svg`](../figures/pareto_success_vs_tokens.svg) |
| **Fresh-Layout Retest (`PR #10/#12`)** | `9` tasks × `32` never-seen layouts (`288`/arm) | `E4B`, `9B`, `14B`, `27B`, `35B` (`Gen-0` vs `Gen-1`) | `Gen-1` improves `9B` (`112 -> 133`), `14B` (`63 -> 116`), `27B` (`149 -> 195`, `R1`); `E4B` (`72 -> 82`, `no diff`), `35B` (`164 -> 185`, `R3`) | [`EXTENSION-MODELS-RESULTS.md`](EXTENSION-MODELS-RESULTS.md), [`models_fresh32_tests.csv`](models_fresh32_tests.csv) |
| **Parser Sensitivity (`PR #12`)** | `9` tasks × `32` layouts (`288`/arm); `3.02` GPUh | `E4B`, `35B` under `action_parser.py` | Corrected parser flips `35B` non-determinism `k = 50/234` (`E4B`: `0/564`); `35B Gen-1` vs `Gen-0` stays inconclusive (`184` vs `182`) | [`EXTENSION-PARSER-RESULTS.md`](EXTENSION-PARSER-RESULTS.md) |
| **Gen-3 Gate (`PR #14`)** | `9` dev tasks × seeds `101–130` (`270`/arm) | `9B`, `E4B` (`Gen-3` vs `Gen-1`) | Layout score `135.83` vs `123.00`, `9B` `stick-push` `5.33` -> **Gate passed** | [`GEN3-GATE-RESULTS.md`](GEN3-GATE-RESULTS.md) |
| **27 External `STAY` Tasks (`PR #12/#15/#16`)** | `27` outside tasks × `20` layouts (`540`/arm); `18.70` GPUh | `E4B`, `9B`, `27B`, `35B` (`Gen-0/1/3`) | Only `27B` `Gen-1` (`236 -> 350/540`) is statistically `established`; `Gen-3` shows `no diff` on `E4B/27B/35B` and `not established` (`+32`) on `9B` | This synthesis + [`four_models_27tasks_overview.csv`](../tables/four_models_27tasks_overview.csv) |

---

## 4. Qualitative Case Studies (Verbatim Trajectory Excerpts)

All excerpts below are verbatim from `runs_newtasks/<arm>/facts/llf-metaworld-<task>-v2/run_*/steps.jsonl`.

### Case Study 1: Why `Qwen3.8-27B-FP8` Jumps on `Gen-1` (`+114/540`, `established`)

- **Mechanism:** `Gen-0` describes contact offsets in ambiguous English phrases (`"0.04 above it"`, `"0.06 on the -x side... 0.08 below it"`). `27B` frequently ignores the English modifier and commands the bare object coordinate (`handle_pos` / `door_pos`), colliding prematurely or hovering at the wrong height for all 30 steps. `Gen-1` replaces the English phrase with an explicit algebraic formula (`x = ..., y = ..., z = ... ± offset`), which `27B` evaluates accurately in a single step.
- **Concrete example (`handle-press`, seed `401`):** `Gen-0` **fails (`30` steps)** vs. `Gen-1` **succeeds (`2` steps)**:
  - `Gen-0` Step 1 prompt feedback (`handle_pos = [0.043, 0.613, 0.17]`):
    > `Stage 1/2 - position: bring the hand to the contact point beside handle_pos.`
    > `The hand is 0.04 sideways from the contact point (over handle_pos, 0.04 above it) and -0.02 from it in z...`
  - `Gen-0` Step 1 reply: `"[0.043, 0.613, 0.17, 1.0]"` (omits `+0.04`, targets `z = 0.17` directly; gripper closes at `0.29`, jamming on the side/top edge for 30 steps).
  - `Gen-1` Step 1 prompt feedback (`handle_pos = [0.043, 0.613, 0.17]`):
    > `The hand is -0.04 in x, -0.01 in y, and -0.02 in z from the contact point (x = handle_pos x, y = handle_pos y, z = handle_pos z +0.04)...`
  - `Gen-1` Step 1 reply: `"[0.043, 0.613, 0.21, 1.0]"` -> aligns cleanly above `handle_pos`, transitions to `Stage 2/2 - press` at Step 2 (`"[0.043, 0.613, 0.12, 1.0]"`), and **solves in `2` steps**. (`handle-press`: `3/20 -> 20/20`, `door-close`: `6/20 -> 20/20`.)

### Case Study 2: Why `Gen-3` Flips Opposing Tasks on `Qwen3.5-9B` (`window-close` `+19` vs. `door-close` `-17`)

- **Mechanism:** `Gen-1` expresses the signed offset as `hand − contact` (`"The hand is -0.18 in x... from the contact point"`), whereas `Gen-3` reverses the sentence to `contact − hand` (`"The contact point (...) is +0.18 in x... from hand_pos"`). That sign flip helps `9B` compute targets on `linear` sliding tasks (`window-close`: `0/20 -> 19/20`, `window-open`: `7/20 -> 16/20`), while breaking hinged `rotate` trajectories (`door-close`: `19/20 -> 2/20`).
- **Concrete example (`window-close`, seed `401`):** `Gen-1` **fails (`30` steps)** vs. `Gen-3` **succeeds (`9` steps)**:
  - `Gen-1` Step 1 (`hand_pos = [0.006, 0.4, 0.195]`, `wndw_pos = [0.21, 0.698, 0.2]`):
    > `The hand is -0.18 in x, -0.30 in y, and -0.11 in z from the contact point (x = wndw_pos x -0.02, y = wndw_pos y, z = wndw_pos z +0.10)...`
    - Reply: `"[0.0, 0.698, 0.3, 1.0]"` (repeats `[0.0, 0.698, 0.3, 1.0]` for 4 steps until the stall note triggers, missing `x ≈ 0.19`).
  - `Gen-3` Step 1:
    > `The contact point (x = wndw_pos x -0.02, y = wndw_pos y, z = wndw_pos z +0.10) is +0.18 in x, +0.30 in y, and +0.11 in z from hand_pos...`
    - Reply: `"[0.18, 0.698, 0.295, 1.0]"` -> contacts frame by Step 3 (`Stage 2/2 - slide`) and **solves in `9` steps**.
- **Opposing flip (`door-close`, seed `401`):** `Gen-1` **succeeds (`5` steps)** vs. `Gen-3` **fails (`30` steps)**:
  - Under `Gen-1`, `Qwen3.5-9B` outputs `[0.0, 0.0, 0.0, 0.0]` for Steps 1–4 before `[0.2, 0.7, 0.35, 0.0]` at Step 5, sweeping the arm straight into the open door and closing it in `5` steps (`19/20`). Under `Gen-3`, `9B` starts moving at Step 3 (`[0.15, 0.2, 0.2, 0.0] -> [0.25, 0.75, 0.35, 0.0] -> [0.27, 0.72, 0.15, 0.0]` at Steps 3–5, after the position line read `+0.10/+0.16/+0.24`, `+0.11/+0.23/+0.10`, and `-0.03/+0.11/-0.07` in x/y/z), overshooting the hinge geometry for 30 steps (`2/20`).

### Case Study 3: Shared Large-Model Regression on `plate-slide-back-side` (`27B: 8 -> 0/20`, `35B: 16 -> 2/20`)

- **Mechanism:** `plate-slide-back-side` is a `same-text` task (`Stage 1/4 - approach`), so `Gen-1` replaces `Gen-0`'s `"The hand is 0.16 sideways from puck_pos"` with `"The hand is +0.16 in x, +0.00 in y, and +0.18 in z from puck_pos"`. Exposing **`+0.18 in z`** on Step 1 tempts both large models to drop the hand straight to table height (`z = 0.05`–`0.10`) *before* moving laterally over `puck_pos`, pushing/knocking the puck across the table instead of clearing it first.
- **Concrete examples:**
  - `Qwen3.8-27B-FP8` (seed `405`, `Gen-0` **succeeds `8` steps** vs. `Gen-1` **fails `30` steps**):
    - `Gen-0` Steps 1–4 keep `z = 0.194` while moving laterally (`[0.0, 0.6, 0.194, -1] -> [-0.075, 0.6, 0.194, -1.0] -> [-0.15, 0.6, 0.194, -1.0]`), cleanly entering `Stage 2/4 - grasp` above the puck.
    - `Gen-1` Step 1 immediately drops `z` (`"[0.0, 0.6, 0.1, -1]"`, Step 2 `"[0.0, 0.6, 0.05, -1.0]"`) while sliding laterally toward `-0.15`, shoving the puck out of reach (`Stage 1/4` never transitions for 30 steps).
  - `Qwen4-35B-A3B-FP8` (seed `401`, `Gen-0` **succeeds `5` steps** vs. `Gen-1` **fails `30` steps**):
    - Shows the exact same premature `z = 0.05` drop at Step 1 (`"[0.006 0.6 0.05 -1]"`), **compounded at Step 2 by emitting Unicode minus signs (`−`)**: `"**Action:** `[−0.15, 0.6, 0.05, −1.0]`"`, which the registered parser reads as positive `+0.15` and `+1.0`, sending the closed hand to `+0.29` away from the puck.

### Case Study 4: `Qwen4-35B-A3B-FP8` Server Non-Determinism & Invalid-Reply Taxonomy (`133/200` `reply_first`)

- **Determinism under byte-identical prompts (`peg-insert-side`, seed `401`, `same-text` task):** `Gen-1` and `Gen-3` receive identical prompts through Exchange 3 (`peg_pos = [0.143, 0.622, 0.025]`, `goal_pos = [-0.289, 0.519, 0.129]`), then emit completely different raw replies:
  - `Gen-1` reply (`fails in 30 steps`): `"Looking at the situation:\n- The peg is held...\n\nI'll move the hand toward the target"` — spends its `256`-token budget on bulleted prose and never prints `[x, y, z, g]`; the registered parser reads the first four numbers of the prose as the action (`[0.29, 0.143, 0.622, 0.025]`), so the step is not counted as `invalid`.
  - `Gen-3` reply (`succeeds in 15 steps`): `"**[0.139, 0.519, 0.13, 1.0]**\n\nRationale:\n- **Stage 3 (carry)**..."` — places the vector first and completes insertion cleanly.
  - Across all 10 `same-text` tasks (`200` pairs), `133/200` (`66.5%`) diverge in reply text first under identical prompts (`0` `prompt_first`), yielding `11` solved Gen-3 only vs. `11` solved Gen-1 only (`0` net bias).
- **`Qwen4-35B` invalid-reply breakdown (`Gen-0: 52`, `Gen-1: 69`, `Gen-3: 86` — all `< 1.0%` of steps), each reply counted once, rules applied in this order:**
  - `1 / 3 / 0` steps per arm: the reply reached the `256`-token limit.
  - `17 / 33 / 49` steps per arm: a bracket with exactly `3` numbers (`[-0.104, 0.623, 0.422]` or space-separated `[0.006 0.725 0.194]`) and no bracket with `4` or more, so the 4th gripper value is missing.
  - `34 / 33 / 37` steps per arm: other replies without an action, such as a bare `**Step 6**` header or a sentence of prose.
  - Recounted from `steps.jsonl` on 2026-12-14 by two independent programs that agree. The list first printed here (`33 / 33 / 33`, `17 / 34 / 49`, `2 / 2 / 4`) is not supported by the records.

![Runtime Determinism and Registered-Parser Audit](../figures/four_models_determinism_and_parser.svg)

---

## 5. Slide Outline & Asset Map for `2026-12-16` Presentation

Recommended 11-slide structure ready to populate directly (all numbers, SVGs, and verbatim quotes verified in this repo; only teammate `C0` Gemini scores await Slack upload):

| Slide | Focus | Key Verified Content & Visual Asset |
|---|---|---|
| **1** | Title & Core Questions | Programmatic feedback (`Gen-0 -> Gen-1 -> Gen-3`) vs. matched-size scripted-expert distillation across `50`-task Meta-World bed; Q1 (`Gen-1 vs Gen-0`) and Q2 (`Gen-3 vs Gen-1`). |
| **2** | Experimental Matrix & Guardrails | `12` tasks (`Original 8 / Cleaned 8`), `9` tasks × `32` fresh layouts, `27` external `STAY` tasks × `20` layouts (`dial-turn` excluded at readiness); pre-registration, blind recomputation (`0` mismatches), no cross-node pooling. |
| **3** | Baseline vs. Distillation (`12` tasks) | [`seen_vs_unseen_generalization.svg`](../figures/seen_vs_unseen_generalization.svg) + [`pareto_success_vs_tokens.svg`](../figures/pareto_success_vs_tokens.svg): distillation hits `100%` on `Seen-2`, drops to `1.7%–22.8%` on `Unseen-6`; `Qwen3.5-9B` `facts` (`35.0%`) / `direction` (`55.6%`) outperform matched SFT. |
| **4** | Diagnosing `Gen-0` -> Designing `Gen-1` | [`FAILURE-ANALYSIS.md`](../FAILURE-ANALYSIS.md): why `original` leaked actions (`98.4%–100%` steps), why `Gen-0` failed (`Stage-1` stalls, ambiguous English offsets), and `Gen-1`'s 4 text fixes; include `32`-fresh-layout validation (`9B: 112->133`, `14B: 63->116`, `27B: 149->195`). |
| **5** | External Generalization: `27` `STAY` Tasks Overview | [`four_models_27tasks_progression.svg`](../figures/four_models_27tasks_progression.svg): `E4B` (`141->165->163`), `9B` (`187->235->267`), `27B` (`236->350->340`, Q1 **`established`**), `35B` (`362->346->358`). *(Add placeholder comparison column for teammate's `C0` Gemini commercial baseline when received.)* |
| **6** | Plan-Group & Subset Structure | [`four_models_27tasks_plan_deltas.svg`](../figures/four_models_27tasks_plan_deltas.svg) + [`four_models_27tasks_heatmap.svg`](../figures/four_models_27tasks_heatmap.svg): `press`/`rotate`/`linear` drive `27B`'s `+101` jump on position tasks; structural `17 position` vs. `10 same-text` split. |
| **7** | Qualitative Case Study 1 (`27B` Algebraic Unlock) | `handle-press` seed `401` (`30` steps fail -> `2` steps pass) & `door-close` (`6 -> 20/20`) verbatim prompt/reply comparison. |
| **8** | Qualitative Case Study 2 (`Gen-3` Sign Flip Trade-Off) | `Qwen3.5-9B` `window-close` (`+19`) vs. `door-close` (`-17`) verbatim excerpts explaining why overall `T1` stays `not established` / `no difference shown`. |
| **9** | Qualitative Case Study 3 (Shared `plate-slide-back-side` Pitfall) | Why adding `+0.18 in z` on `Stage 1/4` triggers premature table-level sliding (`27B: 8->0/20`, `35B: 16->2/20`) + Unicode `−` parser interaction. |
| **10** | Runtime Determinism & Parser Hygiene | [`four_models_determinism_and_parser.svg`](../figures/four_models_determinism_and_parser.svg): `200/200` determinism on `E4B/9B/27B` vs. `133/200 (66.5%)` `reply_first` drift on `35B` (`peg-insert-side` seed `401` prose-first truncation vs. vector-first pass). |
| **11** | Conclusions & What Is Not Claimed | Explicit take-homes (pre-registered evaluation discipline, algebraic feedback unlocks mid-to-large open models on unseen tasks without SFT, limits of `Gen-3` and `35B` single-run stability) + scope disclaimers. |
