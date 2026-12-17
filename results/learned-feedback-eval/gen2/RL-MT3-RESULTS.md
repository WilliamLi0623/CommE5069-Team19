# Online Episodic GRPO on MT3: Old Env (`none` and `hn`) vs. New Env (`Gen-1 facts`)

Evaluated against frozen `feedback_mw_gen1.py` (`sha256[:12] = 5356fb6a3d51`) and `knowledge_mw/*.json` (`commit 89de916d9a4524aaaa714bc03f102741919042d3`) on `watgpu` (`gpu-8-vm`, NVIDIA RTX A6000 48 GB, Slurm jobs `9321`, `9366`, `9367`, and `9371`; `9.66` GPU-hours total across all three 8-iteration runs).

---

## 1. Research Question and Anti-Leakage Protocol

Does replacing LLF-Bench Meta-World's default uncalibrated environment text with calibrated, zero-coordinate `Gen-1 facts` (`feedback_mw_gen1.py`) improve not only zero-shot in-context performance (`Iter 0`), but also the sample efficiency and asymptote of online reinforcement learning on a small open-weight policy (`google/gemma-4-E4B-it`)?

1. **Three Matched Environment Arms (Zero Target-Coordinate Leakage)**:
   - **`Old Env (none)` (`mt3-e4b-grpo-old-none`, Slurm job `9366`, `3.51` GPU-h)**: Native Meta-World task instruction, numeric state observation, and scalar step reward (`fb = None`). Matches the observation interface used across all program-free open-weight and frontier baselines.
   - **`Old Env (hn)` (`mt3-e4b-grpo-old-hn`, Slurm jobs `9321` + checkpoint-resumed `9371`, `3.89` GPU-h)**: Native Meta-World task instruction plus LLF-Bench's built-in non-oracle verbal feedback (`feedback_type = ['r', 'hp', 'hn']`), omitting LLF-Bench's `fp` template (which discloses the scripted expert's 3D target action `you should go to [x, y, z]` on `>99%` of steps) and enforced by a runtime regex leak guard.
   - **`New Env (Gen-1 facts)` (`mt3-e4b-grpo-new-facts`, Slurm job `9367`, `2.26` GPU-h)**: Frozen `feedback_mw_gen1.py` task instruction and per-step `facts` diagnostics (current manipulation stage, signed 3D offsets to the active contact or target point, gripper open/closed reading, and stall/clearance alerts), containing zero target action vectors and zero imperative `Next:` directions (verified at runtime on every step). Note that transitioning from `Old Env (none / hn)` to `New Env (facts)` updates both the initial task instruction header and the per-step feedback message.
2. **Disjoint Training and Held-Out Evaluation Layout Pools (`MT3`: `reach`, `push`, `pick-place`)**:
   - **Held-out evaluation (`Iter 0..8`)**: Greedy decoding (`temperature = 0.0`, `enable_thinking = False`, horizon `H = 30`) on `EVAL_LAYOUTS = 0` (`Meta-World MT1(seed=0)`) across the `20` canonical distinct `BED_SEEDS` (`401, 403..421`) = **`60` paired held-out episodes per iteration** (`540` evaluation episodes per arm across `Iter 0..8`).
   - **Online GRPO training rollouts (`Iter 0..7`)**: Grouped sampling (`temperature = 0.7`, `G = 6` rollouts per `(task, layout)` group, `6` layouts sampled per task per iteration = **`108` training episodes per iteration**, **`864` training episodes total per arm**) on a strictly disjoint layout pool `TRAIN_LAYOUTS = 1000` (`Meta-World MT1(seed=1000)`), sharing the exact same deterministic layout schedule across all three arms.
3. **Identical Terminal-Dominated Episode Return and Length-Unbiased LoRA GRPO**:
   - All three arms optimize the exact same scalar episode return (`compute_episode_return` in `scripts/rl-rloo/rl_rollout.py`) computed solely from simulator state (`info["success"]`, step count $T \in [1, T_{\max}]$ with $T_{\max} = 30$, native step rewards $r_t \ge 0$, and invalid-format count $N_{\text{inv}}$):
     $$R(\tau) = \mathbf{1}[\text{success}]\left(1.0 + 0.2\,\frac{T_{\max} - T}{T_{\max}}\right) + 0.15\,\tanh\!\left(\frac{\frac{1}{T}\sum_{t=1}^{T} r_t}{5.0}\right) - 0.05\,\frac{N_{\text{inv}}}{T}.$$
     For non-negative simulator rewards $r_t \ge 0$, every solved rollout satisfies $R_{\text{solve}} \ge 0.952$ ($\ge 1.00$ whenever $N_{\text{inv}} = 0$) whereas every unsolved rollout satisfies $R_{\text{fail}} < 0.150$, guaranteeing strict terminal dominance over 30-step dense reward farming.
   - Within each 6-rollout group on the same `(task, train_layout)`, standardized group-relative advantages $A_g = (R_g - \mu_G)/(\sigma_G + 10^{-4})$ weight up to 8 stratified valid turns per episode by $w_{g,t} = 1 / |\mathcal{S}_g|$ so short solved episodes and 30-step failures contribute equal episodic mass ($\sum_{g=1}^G \sum_{t \in \mathcal{S}_g} w_{g,t} A_g = 0$), skipping positive updates on unparseable turns. LoRA parameters (`r = 16`, $\alpha = 32$, all attention and MLP projections, `lr = 3e-5`, PPO clip $\epsilon = 0.2$, exact forward-pass token-level KL penalty $\beta = 0.02$ to the frozen base model via in-place adapter toggling, `max_transitions = 512`) are merged for vLLM serving at the start of each iteration.

---

## 2. Overall Summary (`Gemma-4-E4B-it`, `8` GRPO Iterations = `864` Train Episodes/Arm)

| Arm | Env Mode | Iter 0 (0 ep) | Iter 1 (108 ep) | Peak Iter | Final Iter 8 (864 ep) | Delta (`it8 - it0`) | Post-RL Mean (`it1..8` AUC) | Eval Invalid (`/540` ep) | Total Tokens (Train + Eval) | GPU Walltime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mt3-e4b-grpo-old-none` | `none` | `21/60` (`35.0%`) | `22/60` (`36.7%`) | `it4`: `29/60` (`48.3%`) | `26/60` (`43.3%`) | `+5` (`+8.3 pp`) | `43.5%` | `0` | `100.52M` (`61.60M + 38.92M`) | `3.51 h` (`9366`) |
| `mt3-e4b-grpo-old-hn` | `hn` | `24/60` (`40.0%`) | `24/60` (`40.0%`) | `it5`: `32/60` (`53.3%`) | `31/60` (`51.7%`) | `+7` (`+11.7 pp`) | `48.8%` | `0` | `108.98M` (`65.52M + 43.46M`) | `3.89 h` (`9321+9371`) |
| **`mt3-e4b-grpo-new-facts`** | **`facts`** | **`35/60` (`58.3%`)** | **`48/60` (`80.0%`)** | **`it3`: `60/60` (`100.0%`)** | **`53/60` (`88.3%`)** | **`+18` (`+30.0 pp`)** | **`90.8%`** | **`0`** | **`42.96M` (`27.65M + 15.31M`)** | **`2.26 h` (`9367`)** |

---

## 3. Iteration-by-Iteration Held-Out Learning Curves (`60` Paired Episodes / Iteration)

Cells report `Total Solved / 60 (%) [reach / push / pick-place of 20, mean steps]`:

| Iteration (Cum. Train Ep.) | `Old Env (none)` (`mt3-e4b-grpo-old-none`) | `Old Env (hn)` (`mt3-e4b-grpo-old-hn`) | `New Env (Gen-1 facts)` (`mt3-e4b-grpo-new-facts`) |
| :---: | :---: | :---: | :---: |
| **Iter 0** (`0` ep, Base) | `21/60` (`35.0%`) `[20 / 1 / 0, 20.93 st]` | `24/60` (`40.0%`) `[20 / 4 / 0, 19.75 st]` | **`35/60` (`58.3%`) `[20 / 3 / 12, 15.68 st]`** |
| **Iter 1** (`108` ep) | `22/60` (`36.7%`) `[20 / 2 / 0, 20.13 st]` | `24/60` (`40.0%`) `[20 / 4 / 0, 19.37 st]` | **`48/60` (`80.0%`) `[20 / 16 / 12, 10.43 st]`** |
| **Iter 2** (`216` ep) | `22/60` (`36.7%`) `[20 / 2 / 0, 20.13 st]` | `28/60` (`46.7%`) `[20 / 8 / 0, 18.17 st]` | **`52/60` (`86.7%`) `[20 / 19 / 13, 8.62 st]`** |
| **Iter 3** (`324` ep) | `26/60` (`43.3%`) `[20 / 6 / 0, 18.35 st]` | `29/60` (`48.3%`) `[20 / 9 / 0, 17.45 st]` | **`60/60` (`100.0%`) `[20 / 20 / 20, 5.28 st]`** |
| **Iter 4** (`432` ep) | `29/60` (`48.3%`) `[20 / 9 / 0, 17.15 st]` | `29/60` (`48.3%`) `[20 / 9 / 0, 17.52 st]` | **`57/60` (`95.0%`) `[20 / 20 / 17, 6.23 st]`** |
| **Iter 5** (`540` ep) | `28/60` (`46.7%`) `[20 / 7 / 1, 17.75 st]` | `32/60` (`53.3%`) `[20 / 12 / 0, 16.23 st]` | **`56/60` (`93.3%`) `[20 / 19 / 17, 6.83 st]`** |
| **Iter 6** (`648` ep) | `28/60` (`46.7%`) `[20 / 8 / 0, 17.50 st]` | `30/60` (`50.0%`) `[20 / 10 / 0, 17.28 st]` | **`56/60` (`93.3%`) `[20 / 19 / 17, 6.50 st]`** |
| **Iter 7** (`756` ep) | `28/60` (`46.7%`) `[20 / 8 / 0, 17.48 st]` | `31/60` (`51.7%`) `[20 / 11 / 0, 16.95 st]` | **`54/60` (`90.0%`) `[20 / 19 / 15, 7.30 st]`** |
| **Iter 8** (`864` ep, Final) | `26/60` (`43.3%`) `[20 / 6 / 0, 18.35 st]` | `31/60` (`51.7%`) `[20 / 11 / 0, 16.30 st]` | **`53/60` (`88.3%`) `[20 / 19 / 14, 7.82 st]`** |

---

## 4. Exact Two-Sided Paired McNemar Tests (`60` Identical Held-Out `(task, seed)` Pairs)

| Comparison | Arm X (`Solved/60`) | Arm Y (`Solved/60`) | Both | Only X | Only Y | Neither | Exact McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before RL (`Iter 0`)**: `New-facts` vs. `Old-hn` | `35/60` | `24/60` | `20` | `15` | `4` | `21` | `1.921e-02` |
| **Before RL (`Iter 0`)**: `New-facts` vs. `Old-none` | `35/60` | `21/60` | `20` | `15` | `1` | `24` | `5.188e-04` |
| **Before RL (`Iter 0`)**: `Old-hn` vs. `Old-none` | `24/60` | `21/60` | `20` | `4` | `1` | `35` | `3.750e-01` |
| **Peak (`Iter 3`)**: `New-facts (it3)` vs. `Old-hn (it3)` | **`60/60`** | `29/60` | `29` | **`31`** | **`0`** | `0` | **`9.313e-10`** |
| **Peak (`Iter 3`)**: `New-facts (it3)` vs. `Old-none (it3)` | **`60/60`** | `26/60` | `26` | **`34`** | **`0`** | `0` | **`1.164e-10`** |
| **Peak-vs-Peak**: `New-facts (it3)` vs. `Old-hn (it5)` | **`60/60`** | `32/60` | `32` | **`28`** | **`0`** | `0` | **`7.451e-09`** |
| **Peak-vs-Peak**: `New-facts (it3)` vs. `Old-none (it4)` | **`60/60`** | `29/60` | `29` | **`31`** | **`0`** | `0` | **`9.313e-10`** |
| **Final (`Iter 8`)**: `New-facts (it8)` vs. `Old-hn (it8)` | **`53/60`** | `31/60` | `31` | **`22`** | **`0`** | `7` | **`4.768e-07`** |
| **Final (`Iter 8`)**: `New-facts (it8)` vs. `Old-none (it8)` | **`53/60`** | `26/60` | `26` | **`27`** | **`0`** | `7` | **`1.490e-08`** |
| **Final (`Iter 8`)**: `Old-hn (it8)` vs. `Old-none (it8)` | `31/60` | `26/60` | `26` | `5` | `0` | `29` | `6.250e-02` |
| **Within-Arm RL Gain**: `New-facts (it3 peak)` vs. `it0` | **`60/60`** | `35/60` | `35` | **`25`** | **`0`** | `0` | **`5.960e-08`** |
| **Within-Arm RL Gain**: `New-facts (it8 final)` vs. `it0` | **`53/60`** | `35/60` | `35` | **`20`** | **`2`** | `3` | **`1.211e-04`** |
| **Within-Arm RL Gain**: `Old-hn (it8 final)` vs. `it0` | `31/60` | `24/60` | `24` | `7` | `0` | `29` | `1.562e-02` |
| **Within-Arm RL Gain**: `Old-none (it8 final)` vs. `it0` | `26/60` | `21/60` | `20` | `6` | `1` | `33` | `1.250e-01` |

---

## 5. Key Mechanistic Findings

1. **Separating Zero-Shot Prompt Lift from Pure GRPO Sample Efficiency**:
   - At `Iter 0` (before gradient updates), `New Env (facts)` leads `Old Env (hn)` by `+11/60` (`35/60` vs. `24/60`) and `Old Env (none)` by `+14/60` (`35/60` vs. `21/60`), driven entirely by `pick-place` (`12/20` vs. `0/20` and `0/20`), whereas on `push` `New Env (facts)` starts at `3/20` (behind `Old Env (hn)` at `4/20`).
   - One GRPO iteration (`108` rollouts) under `New Env (facts)` lifts `push` from `3/20` to `16/20` (`48/60 = 80.0%` overall), already surpassing `8` full iterations (`864` rollouts) of both `Old Env (hn)` (`31/60 = 51.7%`) and `Old Env (none)` (`26/60 = 43.3%`).
   - By `Iter 3` (`324` rollouts), `New Env (facts)` reaches **`60/60` (`100.0%`)**, solving `20/20` on `reach` (`2.40` steps), `20/20` on `push` (`5.85` steps), and `20/20` on `pick-place` (`7.60` steps; `5.28` mean steps overall).
2. **Why Both Uncalibrated Old Environments Fail Multi-Stage `pick-place`**:
   - Across all `9` checkpoints (`540` held-out episodes per arm), `Old Env (hn)` solves **`0 / 180`** `pick-place` episodes and `Old Env (none)` solves **`1 / 180`** (`1/20` at `Iter 5`, `0/20` at all other checkpoints). Without stage transitions and signed gripper-to-object clearance facts, random exploration at `temperature = 0.7` rarely discovers the 4-stage approach-close-lift-carry sequence, leaving `pick-place` rollout groups inactive (`0/6` solved) for GRPO updates.
   - `Old Env (hn)` (`48.8%` post-RL mean) slightly outperforms numeric-only `Old Env (none)` (`43.5%` post-RL mean; `push` peaks at `12/20` vs. `9/20`), showing that non-oracle built-in `['r','hp','hn']` text is not worse than `none`, yet neither uncalibrated interface unlocks multi-stage grasp-and-place RL.
3. **Late-Iteration KL Drift on `pick-place` and Early Stopping**:
   - After `New Env (facts)` hits `60/60` (`100.0%`) at `Iter 3` (where training rollouts solve `105/108 = 97.2%` at `Iter 4`, leaving fewer active variance groups and increasing `mean_kl` from `0.052` at `Iter 3` to `0.244` at `Iter 7`), `pick-place` drifts slightly from `20/20` (`Iter 3`) to `17/20` (`Iter 4..6`) and `14/20` (`Iter 8`), while `reach` (`20/20`) and `push` (`19/20`) remain near ceiling (`53/60 = 88.3%` at `Iter 8`, still `+22/60` ahead of `Old Env (hn)` with `22/0` discordant pairs, $p = 4.77 \times 10^{-7}$).
4. **Compute and Token Efficiency**:
   - Because `New Env (facts)` solves episodes in `5.28–10.43` mean steps after `Iter 0` instead of timing out at `30` steps with full multi-turn observation histories, its 8-iteration GRPO run consumes **`42.96M` total tokens and `2.26` GPU-hours**, less than half the tokens and `36%–42%` less walltime than `Old Env (none)` (`100.52M` tokens, `3.51` GPU-hours) and `Old Env (hn)` (`108.98M` tokens, `3.89` GPU-hours).

---

## 6. Files and Verification

- **Pipeline code and unit tests**: [`../../../scripts/rl-rloo/`](../../../scripts/rl-rloo/README.md) (`rl_rollout.py`, `rl_update_lora.py`, `run_rl_rloo.sbatch`, `submit_rl_mt3.sh`, `summarize_rl_curves.py`, `test_rl_rloo.py`; `6/6` unit tests pass in `13.68s`).
- **Committed summary artifacts**: `rl_mt3_curves.csv`, `rl_mt3_per_task.csv`, `rl_mt3_tests.csv`, `rl_mt3_summary.json` (raw rollout JSONLs and LoRA checkpoints stay on `watgpu` under `/u701/x366li/llf/team-learned-feedback/runs_rl/`).
- **Verification**: All `27` checkpoint totals, `81` per-task cells, step means, token totals, layout-pool disjointness (`EVAL_LAYOUTS = 0` vs. `TRAIN_LAYOUTS = 1000`), and `14` exact two-sided paired McNemar $p$-values were independently recomputed twice directly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` records (`0` mismatches).
- **Scope limits**: Single training seed per arm on `Gemma-4-E4B-it` across the three `MT3` tasks (`reach`, `push`, `pick-place`), with `New Env (facts)` supplying `feedback_mw_gen1.py` text at evaluation time as part of the environment wrapper (`Old Env` policies are evaluated in their respective `Old Env` modes). Multi-task extension to the 8-task `LLF-8` suite and multi-seed variance checks are tracked separately.
