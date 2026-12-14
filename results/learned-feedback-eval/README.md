# Learned-Feedback Evaluation & Scripted-Expert Distillation Results

Cross-model evaluation of the MetaWorld learned-dynamics feedback program (`feedback_mw.py` from
`waitingweng/initial` @ `f3e39d1`) across four open-weight models (`Qwen3-1.7B`, `Gemma-4-E4B-it`,
`Qwen3.5-9B`, `Qwen3-14B`) and five feedback levels (`none`, `original`, `facts`, `direction`,
`action`), paired with matched-size scripted-expert distillation baselines (`Qwen3-1.7B` full SFT,
`Gemma-4-E4B-it` LoRA SFT, and `Qwen3.5-9B` LoRA SFT).

Contents: [1 Protocol](#1-evaluation-protocol--scope) | [2 Matched-Size Summary](#2-matched-size-comparison-feedback-levels-vs-scripted-expert-distillation) | [3 Seen vs. Unseen Split](#3-generalization-split-seen-vs-unseen-tasks) | [4 Pareto Cost](#4-performance-vs-resource-cost-pareto-view) | [5 Failure Analysis](#5-failure-analysis--original-feedback-confound) | [6 Per-Task Results](#6-per-task-results) | [7 SFT & Resource Cost](#7-sft-training--resource-cost) | [8 Caveats](#8-caveats--limits) | [9 Artifacts](#9-tables--reproduction)

---

## 1. Evaluation Protocol & Scope

- **Tasks & Suites (12 tasks total, 2 × 8-task suites, 240 episodes per suite):**
  - **Original 8 (teammate-proposed):** `reach`, `hand-insert`, `assembly`, `push`, `button-press-topdown`, `drawer-open`, `door-open`, `stick-push` (all 8 pass the no-LLM Oracle check at `30/30` in `mw_results/bench_all_seeds101-130.txt` on `waitingweng/initial` @ `f3e39d1`).
  - **Cleaned 8:** replaces `assembly`, `drawer-open`, `door-open`, and `stick-push` with `box-close`, `drawer-close`, `door-unlock`, and `hammer`. Note that in `mw_results/bench_all_seeds101-130.txt`, three of the replacement tasks did not pass every check of the Oracle gate (`box-close`: `15/30 FAIL`; `door-unlock`: clean `30/30 pass`, perturbed `22/25 FAIL`; `hammer`: `10/30 FAIL`), whereas `drawer-close` passed (`30/30 pass`).
- **Rollout Settings:** evaluation seeds `101–130` (30 instances per task; unseen during `feedback_mw.py` Gen-0 optimization on seeds `<100` / `>1000`, though later trajectories on `101–130` were used to design Gen-1 `feedback_mw_gen1.py` — see [gen2/README.md](gen2/README.md) for the clean 32-fresh-layout Gen-0 vs. Gen-1 comparison), `max_steps=30`, temperature `0.0`, `max_tokens=256`, `enable_thinking=False` (avoiding context overflow; `total_invalid = 0` across all 23 model/level columns).
- **Distillation Setup (`distill/none`):** student checkpoints trained on `sft_expert_mt.jsonl` (MetaWorld scripted-expert demonstrations; 283 train / 32 val conversations; 1,617 train / 196 val examples; 0 dropped) with `enable_thinking=False`, evaluated under feedback condition `none`:
  - `qwen3-1.7b-distill`: existing full-parameter SFT checkpoint (`Qwen/Qwen3-1.7B`, `lr=1e-5`, 204 steps / 2 epochs).
  - `gemma-4-e4b-distill`: merged BF16 LoRA SFT checkpoint (`google/gemma-4-E4B-it`, `r=16`, `alpha=32`, 258 modules, 34,881,536 / 7,975,982,368 trainable params, `lr=1e-4`, 204 steps / 2 epochs).
  - `qwen3.5-9b-distill`: merged BF16 LoRA SFT checkpoint (`Qwen/Qwen3.5-9B`, `r=16`, `alpha=32`, 176 modules, 36,962,304 / 9,446,776,048 trainable params, `lr=1e-4`, 204 steps / 2 epochs).

---

## 2. Matched-Size Comparison: Feedback Levels vs. Scripted-Expert Distillation

Source: [tables/suite_summary.csv](tables/suite_summary.csv).

| Model Family | Suite | Distill Method | `none` | `original` | `facts` | `direction` | `action` | `distill/none` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Original 8 | Full SFT (`expert-mt`) | 16/240 (6.7%) | 24/240 (10.0%) | 19/240 (7.9%) | 4/240 (1.7%) | 128/240 (53.3%) | **63/240 (26.2%)** |
| Qwen3-1.7B | Cleaned 8 | Full SFT (`expert-mt`) | 22/240 (9.2%) | 44/240 (18.3%) | 38/240 (15.8%) | 13/240 (5.4%) | 146/240 (60.8%) | **96/240 (40.0%)** |
| Gemma-4-E4B-it | Original 8 | LoRA SFT (`r=16`, 258 modules) | 41/240 (17.1%) | 158/240 (65.8%) | 58/240 (24.2%) | 105/240 (43.8%) | 203/240 (84.6%) | **101/240 (42.1%)** |
| Gemma-4-E4B-it | Cleaned 8 | LoRA SFT (`r=16`, 258 modules) | 77/240 (32.1%) | 198/240 (82.5%) | 76/240 (31.7%) | 133/240 (55.4%) | 207/240 (86.2%) | **106/240 (44.2%)** |
| Qwen3.5-9B | Original 8 | LoRA SFT (`r=16`, 176 modules) | 37/240 (15.4%) | 126/240 (52.5%) | 94/240 (39.2%) | 155/240 (64.6%) | 240/240 (100.0%) | **81/240 (33.8%)** |
| Qwen3.5-9B | Cleaned 8 | LoRA SFT (`r=16`, 176 modules) | 78/240 (32.5%) | 164/240 (68.3%) | 118/240 (49.2%) | 163/240 (67.9%) | 212/240 (88.3%) | **108/240 (45.0%)** |
| Qwen3-14B | Original 8 | - (ICL only) | 27/240 (11.2%) | 167/240 (69.6%) | 45/240 (18.8%) | 129/240 (53.8%) | 220/240 (91.7%) | - |
| Qwen3-14B | Cleaned 8 | - (ICL only) | 44/240 (18.3%) | 188/240 (78.3%) | 92/240 (38.3%) | 135/240 (56.2%) | 202/240 (84.2%) | - |

Key empirical observations (within this evaluation protocol):

1. **Distillation improves over unguided `none` on both 8-task suite totals at every matched size, but mixed-unseen results depend on model and split:** On the two 8-task suite totals, `Qwen3-1.7B` improves from `6.7%` -> `26.2%` (Original 8) and `9.2%` -> `40.0%` (Cleaned 8), outperforming `1.7B` in-context `original`, `facts`, and `direction` while trailing `1.7B` `action` (`53.3%` / `60.8%`). On `Gemma-4-E4B-it` (`42.1%` / `44.2%`) and `Qwen3.5-9B` (`33.8%` / `45.0%`), scripted-expert distillation lags `direction` (`43.8%`–`67.9%`), `action` (`84.6%`–`100.0%`), and `original` LLF-Bench feedback (`52.5%`–`82.5%`); across all 10 unseen tasks combined, `Qwen3.5-9B distill` (`48/300 = 16.0%`) falls below `Qwen3.5-9B/none` (`54/300 = 18.0%`).
2. **`facts` vs. `original` depends strongly on model family:** `Qwen3.5-9B` gains substantially from `facts` over `none` (`15.4% -> 39.2%` on Original 8; `32.5% -> 49.2%` on Cleaned 8), whereas `Gemma-4-E4B-it` and `Qwen3-14B` perform notably worse with `facts` than with `original` LLF-Bench feedback.
3. **`Qwen3.5-9B` outperforms `Qwen3-14B` across feedback modes:** `Qwen3.5-9B` reaches `100.0%` (`action`), `64.6%` (`direction`), and `39.2%` (`facts`) on Original 8 (vs. `91.7%`, `53.8%`, `18.8%` for `Qwen3-14B`).

---

## 3. Generalization Split: Seen vs. Unseen Tasks

Against the distillation training set (`configs/mt-distill/mt_distill_split.json`: 8 training tasks),
**only `reach` and `button-press-topdown` overlap with our 12 evaluated tasks**, while the remaining
10 tasks are unseen during SFT. Splitting Original 8 into **Seen (2 tasks, 60 episodes)** and
**Unseen (6 tasks, 180 episodes)** reveals the core generalization gap ([tables/generalization_split.csv](tables/generalization_split.csv)):

![Seen vs. Unseen Task Generalization across Qwen3-1.7B, Gemma-4-E4B-it, and Qwen3.5-9B on Original 8](figures/seen_vs_unseen_generalization.svg)

| Split | Model Family | `none` | `original`* | `facts` | `direction` | `action` | `distill/none` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Seen (2 tasks, 60 eps)** | Qwen3-1.7B | 16/60 (26.7%) | 18/60 (30.0%) | 19/60 (31.7%) | 4/60 (6.7%) | 40/60 (66.7%) | **60/60 (100.0%)** |
| **Seen (2 tasks, 60 eps)** | Gemma-4-E4B-it | 36/60 (60.0%) | 60/60 (100.0%) | 30/60 (50.0%) | 41/60 (68.3%) | 55/60 (91.7%) | **60/60 (100.0%)** |
| **Seen (2 tasks, 60 eps)** | Qwen3.5-9B | 29/60 (48.3%) | 60/60 (100.0%) | 31/60 (51.7%) | 55/60 (91.7%) | 60/60 (100.0%) | **60/60 (100.0%)** |
| **Original 8 — Unseen (6 tasks, 180 eps)** | Qwen3-1.7B | 0/180 (0.0%) | 6/180 (3.3%) | 0/180 (0.0%) | 0/180 (0.0%) | 88/180 (48.9%) | **3/180 (1.7%)** |
| **Original 8 — Unseen (6 tasks, 180 eps)** | Gemma-4-E4B-it | 5/180 (2.8%) | 98/180 (54.4%) | 28/180 (15.6%) | 64/180 (35.6%) | 148/180 (82.2%) | **41/180 (22.8%)** |
| **Original 8 — Unseen (6 tasks, 180 eps)** | Qwen3.5-9B | 8/180 (4.4%) | 66/180 (36.7%) | **63/180 (35.0%)** | **100/180 (55.6%)** | 180/180 (100.0%) | **21/180 (11.7%)** |
| **Original 8 — Unseen (6 tasks, 180 eps)** | Qwen3-14B | 0/180 (0.0%) | 107/180 (59.4%) | 15/180 (8.3%) | 72/180 (40.0%) | 167/180 (92.8%) | - |
| **Oracle-Pass Unseen (7 tasks, 210 eps)** | Qwen3-1.7B | 6/210 (2.9%) | 17/210 (8.1%) | 8/210 (3.8%) | 9/210 (4.3%) | 112/210 (53.3%) | **16/210 (7.6%)** |
| **Oracle-Pass Unseen (7 tasks, 210 eps)** | Gemma-4-E4B-it | 15/210 (7.1%) | 127/210 (60.5%) | 30/210 (14.3%) | 82/210 (39.0%) | 178/210 (84.8%) | **42/210 (20.0%)** |
| **Oracle-Pass Unseen (7 tasks, 210 eps)** | Qwen3.5-9B | 27/210 (12.9%) | 96/210 (45.7%) | **85/210 (40.5%)** | **124/210 (59.0%)** | 210/210 (100.0%) | **40/210 (19.0%)** |

- **Distillation reaches `100.0%` on seen tasks across all three sizes (`60/60`), with mixed unseen generalization (`1.7%–22.8%` on Original 8 Unseen):** Across all 10 unseen tasks (`All 12 — Unseen`, 300 episodes), `Qwen3.5-9B distill` drops to `48/300 (16.0%)`, below the unguided `Qwen3.5-9B/none` baseline (`54/300 = 18.0%`), whereas `Qwen3-1.7B distill` (`36/300 = 12.0%` vs. `6/300 = 2.0%`) and `Gemma-4-E4B-it distill` (`57/300 = 19.0%` vs. `41/300 = 13.7%`) remain above `none`. On Original 8 Unseen (6 tasks), `Gemma-4-E4B-it distill` (`41/180 = 22.8%`) exceeds `Gemma-4-E4B-it facts` (`28/180 = 15.6%`).
- **`Qwen3.5-9B` with `facts` and `direction` outperforms `Qwen3.5-9B distill` by 3x–4.7x on Original 8 Unseen (6 tasks):** On those 6 unseen tasks, `Qwen3.5-9B` reaches `35.0%` (`63/180`) with `facts` and `55.6%` (`100/180`) with `direction` vs. `11.7%` (`21/180`) for `Qwen3.5-9B distill`. Note that task coverage differs between the two baselines: distillation saw demonstrations on 8 training tasks (2 overlapping the 12 evaluated), whereas `feedback_mw.py` encodes task dynamics learned from scripted exploration across all 50 tasks without expert action demonstrations.

---

## 4. Performance vs. Resource Cost (Pareto View)

Source: [tables/pareto_cost.csv](tables/pareto_cost.csv). Plotting **Original 8 Unseen (6 tasks)** success rate against inference tokens per episode alongside the **no-LLM Oracle (`0` tokens, `100.0%`)** separates autonomous feedback reasoning from scripted action delivery:

![Unseen-6 Success Rate vs. Inference Tokens per Episode](figures/pareto_success_vs_tokens.svg)

- **Why an LLM is needed vs. Oracle:** Pure scripted `Oracle` uses `0` tokens and solves `100%` of the 7 Oracle-passing unseen tasks; `action` mode embeds an explicit suggested 4-D action every step (`Qwen3.5-9B/action` achieves `100.0%` at `16.6k` tok/ep, `602.2 s` eval wall). Among non-action-leaked conditions (`none`, `distill/none`, `facts`, `direction`), **`Gemma-4-E4B distill`** (`22.8%` at `48.5k` tok/ep; `1,456.0 s` SFT + `1,787.7 s` eval) and **`Qwen3.5-9B direction`** (`55.6%` at `77.0k` tok/ep; `0 s` SFT + `1,665.5 s` eval) define the empirical non-action-leaked frontier; **`Qwen3.5-9B facts`** (`35.0%` at `93.3k` tok/ep; `0 s` SFT + `1,795.7 s` eval) is the top-scoring feedback condition without direction or action vectors, though it uses more tokens and achieves lower success than `Qwen3.5-9B direction` (and in `pareto_cost.csv`, `is_pareto_tokens` evaluates all modes including `action`).

---

## 5. Failure Analysis & `original` Feedback Confound

Quantitative audit of all **2,880** `original` + `facts` trajectories ([FAILURE-ANALYSIS.md](FAILURE-ANALYSIS.md), [tables/original_leakage.csv](tables/original_leakage.csv), [tables/facts_failure_modes.csv](tables/facts_failure_modes.csv)):

1. **`original` is action-leaked privilege (`99.19%–99.80%`):** Across all 12 tasks and 4 models (`26,405` steps), `99.19%–99.80%` of `original` feedback messages explicitly emit a scripted target action vector (`I would try the target [x y z g]`), explaining why `Gemma-4-E4B` and `Qwen3-14B` score much higher on `original` than `facts`.
2. **Four `facts` failure mechanisms driving `Gen-1` feedback redesign:**
   - *Vertical-clearance collisions (`button-press-topdown`):* `24–30/30` failed episodes hit front-wall collisions at low `z` and stay pinned in Stage 1 (`98.7%–99.3%` of steps) without linking collision to height deficit.
   - *Contact offset arithmetic (`drawer-open`, `door-open`):* models copy raw `obj_pos` in Stage 1 (`39.21%` for `9B` on `drawer-open`, `96.73%` for `14B` and `33.41%` for `9B` on `door-open`) instead of applying prose offsets.
   - *Unsigned `"sideways"` distance (`assembly`):* `0/30` failed `9B`/`E4B`/`14B` episodes get stuck in Stage 1, yet unsigned Euclidean `"sideways"` hides `x` vs. `y` attribution during Stage-3 carry.
   - *Action-repetition loops:* across all 12 tasks under `facts`, `51.9%` (`14B`), `60.3%` (`E4B`), `64.7%` (`9B`), and `96.1%` (`1.7B`) of steps repeat the exact prior failed action.

---

## 6. Per-Task Results

Source: [tables/per_task_summary.csv](tables/per_task_summary.csv) and [tables/suite_summary.csv](tables/suite_summary.csv). Each cell reports `success_count/30 (success_rate%)`.

### Original 8 Tasks (Teammate Proposed)

| Task | Oracle | qwen3-1.7b/none | qwen3-1.7b/original | qwen3-1.7b/facts | qwen3-1.7b/direction | qwen3-1.7b/action | qwen3-1.7b-distill/none | gemma-4-e4b-it/none | gemma-4-e4b-it/original | gemma-4-e4b-it/facts | gemma-4-e4b-it/direction | gemma-4-e4b-it/action | gemma-4-e4b-distill/none | qwen3.5-9b/none | qwen3.5-9b/original | qwen3.5-9b/facts | qwen3.5-9b/direction | qwen3.5-9b/action | qwen3.5-9b-distill/none | qwen3-14b/none | qwen3-14b/original | qwen3-14b/facts | qwen3-14b/direction | qwen3-14b/action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reach | 30/30 (pass) | 16/30 (53%) | 16/30 (53%) | 19/30 (63%) | 4/30 (13%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 25/30 (83%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 20/30 (67%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) |
| hand-insert | 30/30 (pass) | 0/30 (0%) | 2/30 (7%) | 0/30 (0%) | 0/30 (0%) | 23/30 (77%) | 3/30 (10%) | 3/30 (10%) | 20/30 (67%) | 8/30 (27%) | 19/30 (63%) | 29/30 (97%) | 8/30 (27%) | 3/30 (10%) | 17/30 (57%) | 23/30 (77%) | 28/30 (93%) | 30/30 (100%) | 18/30 (60%) | 0/30 (0%) | 17/30 (57%) | 1/30 (3%) | 11/30 (37%) | 30/30 (100%) |
| assembly | 30/30 (pass) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 3/30 (10%) | 0/30 (0%) | 0/30 (0%) | 2/30 (7%) | 0/30 (0%) | 3/30 (10%) | 11/30 (37%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 30/30 (100%) | 0/30 (0%) | 0/30 (0%) | 9/30 (30%) | 0/30 (0%) | 0/30 (0%) | 18/30 (60%) |
| push | 30/30 (pass) | 0/30 (0%) | 4/30 (13%) | 0/30 (0%) | 0/30 (0%) | 26/30 (87%) | 0/30 (0%) | 2/30 (7%) | 28/30 (93%) | 12/30 (40%) | 19/30 (63%) | 29/30 (97%) | 22/30 (73%) | 0/30 (0%) | 3/30 (10%) | 21/30 (70%) | 16/30 (53%) | 30/30 (100%) | 3/30 (10%) | 0/30 (0%) | 23/30 (77%) | 14/30 (47%) | 14/30 (47%) | 29/30 (97%) |
| button-press-topdown | 30/30 (pass) | 0/30 (0%) | 2/30 (7%) | 0/30 (0%) | 0/30 (0%) | 10/30 (33%) | 30/30 (100%) | 6/30 (20%) | 30/30 (100%) | 0/30 (0%) | 11/30 (37%) | 25/30 (83%) | 30/30 (100%) | 4/30 (13%) | 30/30 (100%) | 1/30 (3%) | 25/30 (83%) | 30/30 (100%) | 30/30 (100%) | 7/30 (23%) | 30/30 (100%) | 0/30 (0%) | 27/30 (90%) | 23/30 (77%) |
| drawer-open | 30/30 (pass) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 7/30 (23%) | 0/30 (0%) | 0/30 (0%) | 30/30 (100%) | 0/30 (0%) | 1/30 (3%) | 27/30 (90%) | 0/30 (0%) | 0/30 (0%) | 30/30 (100%) | 0/30 (0%) | 26/30 (87%) | 30/30 (100%) | 0/30 (0%) | 0/30 (0%) | 30/30 (100%) | 0/30 (0%) | 16/30 (53%) | 30/30 (100%) |
| door-open | 30/30 (pass) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 2/30 (7%) | 22/30 (73%) | 9/30 (30%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 29/30 (97%) | 30/30 (100%) | 0/30 (0%) | 0/30 (0%) | 14/30 (47%) | 0/30 (0%) | 30/30 (100%) | 30/30 (100%) |
| stick-push | 30/30 (pass) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 29/30 (97%) | 0/30 (0%) | 0/30 (0%) | 18/30 (60%) | 8/30 (27%) | 20/30 (67%) | 30/30 (100%) | 2/30 (7%) | 5/30 (17%) | 16/30 (53%) | 19/30 (63%) | 1/30 (3%) | 30/30 (100%) | 0/30 (0%) | 0/30 (0%) | 14/30 (47%) | 0/30 (0%) | 1/30 (3%) | 30/30 (100%) |
| **Total** | - | **16/240 (6.7%)** | **24/240 (10.0%)** | **19/240 (7.9%)** | **4/240 (1.7%)** | **128/240 (53.3%)** | **63/240 (26.2%)** | **41/240 (17.1%)** | **158/240 (65.8%)** | **58/240 (24.2%)** | **105/240 (43.8%)** | **203/240 (84.6%)** | **101/240 (42.1%)** | **37/240 (15.4%)** | **126/240 (52.5%)** | **94/240 (39.2%)** | **155/240 (64.6%)** | **240/240 (100.0%)** | **81/240 (33.8%)** | **27/240 (11.2%)** | **167/240 (69.6%)** | **45/240 (18.8%)** | **129/240 (53.8%)** | **220/240 (91.7%)** |

### Cleaned 8 Tasks

| Task | Oracle | qwen3-1.7b/none | qwen3-1.7b/original | qwen3-1.7b/facts | qwen3-1.7b/direction | qwen3-1.7b/action | qwen3-1.7b-distill/none | gemma-4-e4b-it/none | gemma-4-e4b-it/original | gemma-4-e4b-it/facts | gemma-4-e4b-it/direction | gemma-4-e4b-it/action | gemma-4-e4b-distill/none | qwen3.5-9b/none | qwen3.5-9b/original | qwen3.5-9b/facts | qwen3.5-9b/direction | qwen3.5-9b/action | qwen3.5-9b-distill/none | qwen3-14b/none | qwen3-14b/original | qwen3-14b/facts | qwen3-14b/direction | qwen3-14b/action |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reach | 30/30 (pass) | 16/30 (53%) | 16/30 (53%) | 19/30 (63%) | 4/30 (13%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 25/30 (83%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 20/30 (67%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) |
| hand-insert | 30/30 (pass) | 0/30 (0%) | 2/30 (7%) | 0/30 (0%) | 0/30 (0%) | 23/30 (77%) | 3/30 (10%) | 3/30 (10%) | 20/30 (67%) | 8/30 (27%) | 19/30 (63%) | 29/30 (97%) | 8/30 (27%) | 3/30 (10%) | 17/30 (57%) | 23/30 (77%) | 28/30 (93%) | 30/30 (100%) | 18/30 (60%) | 0/30 (0%) | 17/30 (57%) | 1/30 (3%) | 11/30 (37%) | 30/30 (100%) |
| box-close | 15/30 (FAIL) | 0/30 (0%) | 1/30 (3%) | 0/30 (0%) | 0/30 (0%) | 6/30 (20%) | 0/30 (0%) | 0/30 (0%) | 25/30 (83%) | 2/30 (7%) | 9/30 (30%) | 10/30 (33%) | 0/30 (0%) | 0/30 (0%) | 23/30 (77%) | 0/30 (0%) | 11/30 (37%) | 20/30 (67%) | 0/30 (0%) | 0/30 (0%) | 28/30 (93%) | 4/30 (13%) | 6/30 (20%) | 16/30 (53%) |
| push | 30/30 (pass) | 0/30 (0%) | 4/30 (13%) | 0/30 (0%) | 0/30 (0%) | 26/30 (87%) | 0/30 (0%) | 2/30 (7%) | 28/30 (93%) | 12/30 (40%) | 19/30 (63%) | 29/30 (97%) | 22/30 (73%) | 0/30 (0%) | 3/30 (10%) | 21/30 (70%) | 16/30 (53%) | 30/30 (100%) | 3/30 (10%) | 0/30 (0%) | 23/30 (77%) | 14/30 (47%) | 14/30 (47%) | 29/30 (97%) |
| button-press-topdown | 30/30 (pass) | 0/30 (0%) | 2/30 (7%) | 0/30 (0%) | 0/30 (0%) | 10/30 (33%) | 30/30 (100%) | 6/30 (20%) | 30/30 (100%) | 0/30 (0%) | 11/30 (37%) | 25/30 (83%) | 30/30 (100%) | 4/30 (13%) | 30/30 (100%) | 1/30 (3%) | 25/30 (83%) | 30/30 (100%) | 30/30 (100%) | 7/30 (23%) | 30/30 (100%) | 0/30 (0%) | 27/30 (90%) | 23/30 (77%) |
| drawer-close | 30/30 (pass) | 6/30 (20%) | 11/30 (37%) | 8/30 (27%) | 9/30 (30%) | 24/30 (80%) | 13/30 (43%) | 10/30 (33%) | 29/30 (97%) | 2/30 (7%) | 18/30 (60%) | 30/30 (100%) | 1/30 (3%) | 19/30 (63%) | 30/30 (100%) | 22/30 (73%) | 24/30 (80%) | 30/30 (100%) | 19/30 (63%) | 1/30 (3%) | 30/30 (100%) | 16/30 (53%) | 20/30 (67%) | 30/30 (100%) |
| door-unlock | 30/30 clean; 22/25 pert. (FAIL) | 0/30 (0%) | 8/30 (27%) | 11/30 (37%) | 0/30 (0%) | 17/30 (57%) | 20/30 (67%) | 26/30 (87%) | 30/30 (100%) | 11/30 (37%) | 15/30 (50%) | 30/30 (100%) | 15/30 (50%) | 27/30 (90%) | 30/30 (100%) | 16/30 (53%) | 9/30 (30%) | 30/30 (100%) | 7/30 (23%) | 16/30 (53%) | 30/30 (100%) | 13/30 (43%) | 3/30 (10%) | 30/30 (100%) |
| hammer | 10/30 (FAIL) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) | 10/30 (33%) | 0/30 (0%) | 0/30 (0%) | 6/30 (20%) | 11/30 (37%) | 12/30 (40%) | 24/30 (80%) | 0/30 (0%) | 0/30 (0%) | 1/30 (3%) | 5/30 (17%) | 20/30 (67%) | 12/30 (40%) | 1/30 (3%) | 0/30 (0%) | 0/30 (0%) | 14/30 (47%) | 24/30 (80%) | 14/30 (47%) |
| **Total** | - | **22/240 (9.2%)** | **44/240 (18.3%)** | **38/240 (15.8%)** | **13/240 (5.4%)** | **146/240 (60.8%)** | **96/240 (40.0%)** | **77/240 (32.1%)** | **198/240 (82.5%)** | **76/240 (31.7%)** | **133/240 (55.4%)** | **207/240 (86.2%)** | **106/240 (44.2%)** | **78/240 (32.5%)** | **164/240 (68.3%)** | **118/240 (49.2%)** | **163/240 (67.9%)** | **212/240 (88.3%)** | **108/240 (45.0%)** | **44/240 (18.3%)** | **188/240 (78.3%)** | **92/240 (38.3%)** | **135/240 (56.2%)** | **202/240 (84.2%)** |

---

## 7. SFT Training & Resource Cost

### SFT Training (`sft_info.json`)

Source: [tables/sft_summary.csv](tables/sft_summary.csv).

| Checkpoint Alias | Base Model | Method | Train / Val Ex | Dropped | Steps / Epochs | LR | Val Loss (Before -> After) | Final Train Loss | SFT Time (s) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `qwen3-1.7b-distill` | `Qwen/Qwen3-1.7B` | Full SFT | 1617 / 196 | 0 | 204 / 2.0 | 1e-05 | 1.8129 -> 0.0267 | 0.000051 | 683.4 |
| `gemma-4-e4b-distill` | `google/gemma-4-E4B-it` | LoRA r=16, alpha=32 (258 mod; 34,881,536/7,975,982,368) | 1617 / 196 | 0 | 204 / 2.0 | 0.0001 | 0.6377 -> 0.0123 | 0.000565 | 1456.0 |
| `qwen3.5-9b-distill` | `Qwen/Qwen3.5-9B` | LoRA r=16, alpha=32 (176 mod; 36,962,304/9,446,776,048) | 1617 / 196 | 0 | 204 / 2.0 | 0.0001 | 0.4193 -> 0.0140 | 0.000117 | 2722.1 |

### Inference Token & Wall-Time Usage (`aggregate.json`)

Source: [tables/suite_summary.csv](tables/suite_summary.csv).

- **`facts` and `direction` require the highest token budgets** (`13.7M`–`32.5M` total tokens per 240 episodes) due to longer per-step state/feedback prompts and longer rollouts.
- **`distill/none` cuts prompt tokens markedly** (`8.05M`–`10.98M` total tokens per 240 episodes), using shorter prompts without per-step feedback text.

#### Original 8 Tasks (240 episodes per row)

| Model / Level | Succ / Total | Rate | Mean Steps | Invalid | Prompt Tokens | Completion Tokens | Total Tokens | Eval Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-1.7b/none` | 16/240 | 6.7% | 28.19 | 0 | 14,308,860 | 165,255 | 14,474,115 | 1262.4 |
| `qwen3-1.7b/original` | 24/240 | 10.0% | 27.48 | 0 | 20,532,397 | 153,879 | 20,686,276 | 1207.4 |
| `qwen3-1.7b/facts` | 19/240 | 7.9% | 27.83 | 0 | 27,178,594 | 161,478 | 27,340,072 | 1260.1 |
| `qwen3-1.7b/direction` | 4/240 | 1.7% | 29.55 | 0 | 32,378,033 | 171,953 | 32,549,986 | 1369.3 |
| `qwen3-1.7b/action` | 128/240 | 53.3% | 18.47 | 0 | 19,964,818 | 102,998 | 20,067,816 | 861.3 |
| `qwen3-1.7b-distill/none` | 63/240 | 26.2% | 23.16 | 0 | 10,808,055 | 172,329 | 10,980,384 | 1176.4 |
| `gemma-4-e4b-it/none` | 41/240 | 17.1% | 26.00 | 0 | 13,382,327 | 156,834 | 13,539,161 | 2073.8 |
| `gemma-4-e4b-it/original` | 158/240 | 65.8% | 15.57 | 0 | 9,381,979 | 89,158 | 9,471,137 | 1236.6 |
| `gemma-4-e4b-it/facts` | 58/240 | 24.2% | 24.83 | 0 | 25,340,325 | 151,009 | 25,491,334 | 2074.6 |
| `gemma-4-e4b-it/direction` | 105/240 | 43.8% | 19.77 | 0 | 21,189,981 | 122,031 | 21,312,012 | 1690.8 |
| `gemma-4-e4b-it/action` | 203/240 | 84.6% | 11.71 | 0 | 9,937,195 | 65,597 | 10,002,792 | 950.0 |
| `gemma-4-e4b-distill/none` | 101/240 | 42.1% | 19.79 | 0 | 8,711,652 | 147,219 | 8,858,871 | 1882.5 |
| `qwen3.5-9b/none` | 37/240 | 15.4% | 26.50 | 0 | 13,716,740 | 156,038 | 13,872,778 | 2853.6 |
| `qwen3.5-9b/original` | 126/240 | 52.5% | 18.77 | 0 | 12,514,005 | 107,873 | 12,621,878 | 2021.8 |
| `qwen3.5-9b/facts` | 94/240 | 39.2% | 20.41 | 0 | 21,061,554 | 120,091 | 21,181,645 | 2246.1 |
| `qwen3.5-9b/direction` | 155/240 | 64.6% | 16.33 | 0 | 15,318,588 | 102,099 | 15,420,687 | 1895.9 |
| `qwen3.5-9b/action` | 240/240 | 100.0% | 7.32 | 0 | 3,712,404 | 38,239 | 3,750,643 | 749.0 |
| `qwen3.5-9b-distill/none` | 81/240 | 33.8% | 21.65 | 0 | 9,831,458 | 161,076 | 9,992,534 | 2772.2 |
| `qwen3-14b/none` | 27/240 | 11.2% | 27.62 | 0 | 13,883,566 | 167,879 | 14,051,445 | 4278.6 |
| `qwen3-14b/original` | 167/240 | 69.6% | 15.25 | 0 | 9,059,330 | 87,727 | 9,147,057 | 2374.6 |
| `qwen3-14b/facts` | 45/240 | 18.8% | 25.61 | 0 | 25,315,320 | 158,069 | 25,473,389 | 4162.1 |
| `qwen3-14b/direction` | 129/240 | 53.8% | 18.65 | 0 | 17,888,905 | 117,673 | 18,006,578 | 3164.7 |
| `qwen3-14b/action` | 220/240 | 91.7% | 10.20 | 0 | 7,234,106 | 57,272 | 7,291,378 | 1567.4 |

#### Cleaned 8 Tasks (240 episodes per row)

| Model / Level | Succ / Total | Rate | Mean Steps | Invalid | Prompt Tokens | Completion Tokens | Total Tokens | Eval Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-1.7b/none` | 22/240 | 9.2% | 27.47 | 0 | 13,328,623 | 157,947 | 13,486,570 | 1176.9 |
| `qwen3-1.7b/original` | 44/240 | 18.3% | 25.40 | 0 | 18,274,030 | 142,748 | 18,416,778 | 1151.5 |
| `qwen3-1.7b/facts` | 38/240 | 15.8% | 25.76 | 0 | 23,892,454 | 152,819 | 24,045,273 | 1143.3 |
| `qwen3-1.7b/direction` | 13/240 | 5.4% | 28.46 | 0 | 30,713,954 | 170,009 | 30,883,963 | 1341.0 |
| `qwen3-1.7b/action` | 146/240 | 60.8% | 15.69 | 0 | 15,657,708 | 87,247 | 15,744,955 | 697.7 |
| `qwen3-1.7b-distill/none` | 96/240 | 40.0% | 19.87 | 0 | 8,582,924 | 147,839 | 8,730,763 | 1027.2 |
| `gemma-4-e4b-it/none` | 77/240 | 32.1% | 22.71 | 0 | 11,027,564 | 137,974 | 11,165,538 | 1829.0 |
| `gemma-4-e4b-it/original` | 198/240 | 82.5% | 10.80 | 0 | 5,290,744 | 62,515 | 5,353,259 | 878.0 |
| `gemma-4-e4b-it/facts` | 76/240 | 31.7% | 23.37 | 0 | 22,178,273 | 141,779 | 22,320,052 | 1932.8 |
| `gemma-4-e4b-it/direction` | 133/240 | 55.4% | 16.42 | 0 | 15,733,972 | 101,960 | 15,835,932 | 1380.0 |
| `gemma-4-e4b-it/action` | 207/240 | 86.2% | 10.58 | 0 | 8,448,480 | 59,595 | 8,508,075 | 867.8 |
| `gemma-4-e4b-distill/none` | 106/240 | 44.2% | 19.24 | 0 | 7,907,185 | 143,127 | 8,050,312 | 1832.9 |
| `qwen3.5-9b/none` | 78/240 | 32.5% | 23.26 | 0 | 11,303,933 | 137,767 | 11,441,700 | 2521.9 |
| `qwen3.5-9b/original` | 164/240 | 68.3% | 14.00 | 0 | 8,374,260 | 80,225 | 8,454,485 | 1534.7 |
| `qwen3.5-9b/facts` | 118/240 | 49.2% | 18.07 | 0 | 16,600,253 | 108,636 | 16,708,889 | 2015.5 |
| `qwen3.5-9b/direction` | 163/240 | 67.9% | 15.32 | 0 | 13,649,364 | 96,052 | 13,745,416 | 1762.8 |
| `qwen3.5-9b/action` | 212/240 | 88.3% | 8.76 | 0 | 6,219,793 | 46,348 | 6,266,141 | 900.4 |
| `qwen3.5-9b-distill/none` | 108/240 | 45.0% | 19.59 | 0 | 8,114,600 | 145,762 | 8,260,362 | 2520.9 |
| `qwen3-14b/none` | 44/240 | 18.3% | 25.78 | 0 | 12,365,951 | 160,275 | 12,526,226 | 4045.6 |
| `qwen3-14b/original` | 188/240 | 78.3% | 11.27 | 0 | 5,872,959 | 64,982 | 5,937,941 | 1766.1 |
| `qwen3-14b/facts` | 92/240 | 38.3% | 21.41 | 0 | 19,470,442 | 132,914 | 19,603,356 | 3538.4 |
| `qwen3-14b/direction` | 135/240 | 56.2% | 17.78 | 0 | 16,599,870 | 113,278 | 16,713,148 | 3037.1 |
| `qwen3-14b/action` | 202/240 | 84.2% | 10.92 | 0 | 8,611,511 | 61,603 | 8,673,114 | 1698.7 |

### Slurm Job Accounting (`sacct`)

Source: [tables/slurm_jobs.csv](tables/slurm_jobs.csv). All 14 jobs ran on `gpu-1-vm` (`1x GPU, 8 CPU, 64G MEM`) and finished `COMPLETED` (`0:0`), totaling **74,762 s (20.77 GPU-hours)**.

| JobID | JobName | State | ExitCode | Elapsed | TotalCPU | AllocTRES | NodeList |
|---|---|---|---|---|---|---|---|
| 8367 | tlf-qwen35-orig | COMPLETED | 0:0 | 01:25:52 | 01:13:27 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8368 | tlf-gemma4-orig | COMPLETED | 0:0 | 01:24:17 | 01:22:26 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8369 | tlf-qwen35-clean | COMPLETED | 0:0 | 00:51:11 | 44:06.017 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8370 | tlf-gemma4-clean | COMPLETED | 0:0 | 00:42:28 | 41:35.104 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8371 | tlf-qwen35-base | COMPLETED | 0:0 | 01:57:07 | 01:40:11 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8372 | tlf-gemma4-base | COMPLETED | 0:0 | 01:21:51 | 01:19:44 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8377 | tlf-qwen3-1.7b-all | COMPLETED | 0:0 | 02:30:06 | 03:00:43 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8378 | tlf-qwen3-1.7b-distill-eval | COMPLETED | 0:0 | 00:32:15 | 38:52.017 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8379 | tlf-qwen3-14b-orig | COMPLETED | 0:0 | 04:23:25 | 02:35:40 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8380 | tlf-qwen3-14b-clean | COMPLETED | 0:0 | 02:09:42 | 01:15:56 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8381 | tlf-qwen35-sft | COMPLETED | 0:0 | 00:47:37 | 46:44.853 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8382 | tlf-qwen35-distill-eval | COMPLETED | 0:0 | 01:16:56 | 01:05:26 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8383 | tlf-gemma4-sft | COMPLETED | 0:0 | 00:26:26 | 25:27.706 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |
| 8384 | tlf-gemma4-distill-eval | COMPLETED | 0:0 | 00:56:49 | 55:24.477 | billing=8,cpu=8,gres/gpu=1,mem=64G,node=1 | gpu-1-vm |

---

## 8. Caveats & Limits

- **Zero invalid actions / no context-limit truncation:** With `enable_thinking=False` and `max_steps=30`, `total_invalid = 0` across all 23 model/level columns (including all 12 tasks × 30 seeds).
- **Cleaned 8 Oracle failure:** `box-close` (`15/30 FAIL`), `door-unlock` (clean `30/30 pass`, perturbed `22/25 FAIL`), and `hammer` (`10/30 FAIL`) did not pass every check of the Oracle gate in `feedback_mw.py`'s benchmark, so low `facts`/`direction` scores on those tasks reflect feedback-program limits as well as model capability.
- **Unmatched SFT regime on 1.7B vs. 4B/9B:** `qwen3-1.7b-distill` used the existing full-weight checkpoint (`lr=1e-5`), whereas `gemma-4-e4b-distill` and `qwen3.5-9b-distill` used BF16-merged LoRA SFT (`r=16`, `alpha=32`, `lr=1e-4`) on the same 1,617-example `sft_expert_mt.jsonl` split.
- **Training task overlap:** `sft_expert_mt.jsonl` covers 8 MetaWorld training tasks, so per-task breakdowns on Original 8 and Cleaned 8 mix in-distribution and out-of-distribution tasks relative to `sft_expert_mt.jsonl`.

---

## 9. Tables & Reproduction

- [FAILURE-ANALYSIS.md](FAILURE-ANALYSIS.md) — `original` action-leakage audit and quantitative `facts` failure diagnosis (`Gen-0 -> Gen-1` redesign spec)
- [gen2/README.md](gen2/README.md) — Gen-0 against Gen-1 on 32 fresh layouts, and the Gen-2 sign-direction candidates on seeds 101-130 ([protocol](gen2/PROTOCOL.md), [decision](gen2/DECISION.md))
- [gen2/EXTENSION-MODELS-RESULTS.md](gen2/EXTENSION-MODELS-RESULTS.md) — the same comparison on the fresh layouts for three larger models, Qwen3-14B, Qwen3.8-27B-FP8 and Qwen4-35B-A3B-FP8 ([registration](gen2/EXTENSION-MODELS.md))
- [gen2/EXTENSION-NEWTASKS-RESULTS.md](gen2/EXTENSION-NEWTASKS-RESULTS.md) — Gen-0 against Gen-1 on 27 tasks outside the twelve evaluated with these programs, for Qwen3.5-9B and Gemma-4-E4B-it ([registration](gen2/EXTENSION-NEWTASKS.md))
- [gen2/EXTENSION-PARSER-RESULTS.md](gen2/EXTENSION-PARSER-RESULTS.md) — post-hoc sensitivity analysis: the same comparison re-run for Gemma-4-E4B-it and Qwen4-35B-A3B-FP8 with a corrected action parser ([registration](gen2/EXTENSION-PARSER.md))
- [gen2/GEN3-GATE-RESULTS.md](gen2/GEN3-GATE-RESULTS.md) — Gen-3 (Gen-1 with the position-stage state line reversed) on the development seeds 101-130: a screen on its design seeds, without a test, which it passed ([registration](gen2/GEN3-GATE.md))
- [gen2/GEN3-NEWTASKS-RESULTS.md](gen2/GEN3-NEWTASKS-RESULTS.md) — Gen-3 against stored Gen-1 (and descriptively against Gen-0) on the 27 external STAY tasks for Qwen3.5-9B and Gemma-4-E4B-it ([registration](gen2/GEN3-NEWTASKS.md))
- [gen2/NEWTASKS-LARGER-MODELS-RESULTS.md](gen2/NEWTASKS-LARGER-MODELS-RESULTS.md) — Gen-0, Gen-1, and Gen-3 across the 27 external STAY tasks for Qwen3.8-27B-FP8 (`236/540` -> `350/540` Q1 `established`, `340/540` Q2 `no difference shown`) and Qwen4-35B-A3B-FP8 (`362/540` -> `346/540` Q1 `no difference shown`, `358/540` Q2 `no difference shown`) ([registration](gen2/NEWTASKS-LARGER-MODELS.md))
- [gen2/QWEN4-REPLICATES-RESULTS.md](gen2/QWEN4-REPLICATES-RESULTS.md) — Three-replicate (`r1+r2+r3`, `4,860` episodes) Qwen4-35B-A3B-FP8 evaluation on the 27 external STAY tasks (`Gen-0` mean `365.00/540`, `Gen-1` mean `351.33/540`, `Gen-3` mean `350.00/540`; `Q1` and `Q2` `no difference shown`; within-arm vs. cross-arm determinism measured) ([registration](gen2/QWEN4-REPLICATES.md))
- [gen2/DISTILL-MATCHED-RESULTS.md](gen2/DISTILL-MATCHED-RESULTS.md) — Matched-coverage `32`-task LoRA distillation under `none` (`multiturn_sft`) on the 27 external STAY tasks (`Gemma-4-E4B-it`: `399/540` vs `205/540` u8 and `165/540` Gen-1; `Qwen3.5-9B`: `433/540` vs `227/540` u8 and `235/540` Gen-1; `D-Q1` and `D-Q2` both `established`, both `224/240` on `Original 8`) ([registration](gen2/DISTILL-MATCHED.md))
- [gen2/FOUR-MODEL-SYNTHESIS.md](gen2/FOUR-MODEL-SYNTHESIS.md) — unified 4-model (`E4B`, `9B`, `27B`, `35B`) 27-task quantitative tables, 4 SVG figures, verbatim qualitative case studies, and 12/16 presentation outline ([overview CSV](tables/four_models_27tasks_overview.csv), [plan CSV](tables/four_models_27tasks_by_plan.csv), [task matrix CSV](tables/four_models_27tasks_per_task_matrix.csv))
- [figures/seen_vs_unseen_generalization.svg](figures/seen_vs_unseen_generalization.svg) — Seen (2 tasks) vs. Unseen (6 tasks) grouped comparison chart
- [figures/pareto_success_vs_tokens.svg](figures/pareto_success_vs_tokens.svg) — Unseen-6 success rate vs. inference tokens/episode scatter and frontier
- [figures/four_models_27tasks_progression.svg](figures/four_models_27tasks_progression.svg) — 4-model Gen-0 -> Gen-1 -> Gen-3 progression across the 27 STAY tasks (`540` eps/arm)
- [figures/four_models_27tasks_plan_deltas.svg](figures/four_models_27tasks_plan_deltas.svg) — 4-panel plan-group and subset (`17` position vs. `10` same-text) delta chart
- [figures/four_models_27tasks_heatmap.svg](figures/four_models_27tasks_heatmap.svg) — 27-task × 4-model per-task difference heatmap (`Gen-1 - Gen-0` and `Gen-3 - Gen-1`)
- [figures/four_models_determinism_and_parser.svg](figures/four_models_determinism_and_parser.svg) — Same-text `200`-pair determinism and registered-parser invalid/arithmetic audit
- [tables/per_task_summary.csv](tables/per_task_summary.csv) — all 23 `(model, level)` pairs across all 12 tasks (`276` rows)
- [tables/suite_summary.csv](tables/suite_summary.csv) — aggregated success rates, mean steps, tokens, and wall-clock time for Original 8 and Cleaned 8 (`46` rows)
- [tables/generalization_split.csv](tables/generalization_split.csv) — Seen vs. Unseen splits (`138` rows across 6 splits × 23 arms)
- [tables/pareto_cost.csv](tables/pareto_cost.csv) — token, inference wall-time, SFT training-time, and Pareto flags (`72` rows)
- [tables/original_leakage.csv](tables/original_leakage.csv) — step-level `original` action-vector leakage rates (`48` rows)
- [tables/facts_failure_modes.csv](tables/facts_failure_modes.csv) — per-task `facts` Stage-1 lock, `obj_pos` copying, collision blocks, and action repetition stats (`48` rows)
- [tables/sft_summary.csv](tables/sft_summary.csv) — SFT hyperparameters, validation losses, and training times (`3` checkpoints)
- [tables/slurm_jobs.csv](tables/slurm_jobs.csv) — Slurm `sacct` accounting for jobs `8367–8372` and `8377–8384` (`14` jobs)
- Runner and summary scripts: [../../scripts/learned-feedback-eval/README.md](../../scripts/learned-feedback-eval/README.md)
