# P1 Zero-GPU Offline Audits (`P1-4.1`–`P1-4.4`)

Deterministic outputs produced by [`scripts/learned-feedback-eval/audit_p1_offline.py`](../../../scripts/learned-feedback-eval/audit_p1_offline.py) (`p1_offline_audits.json`, `p1_paired_cis_effects.csv`).

---

## 1. `P1-4.1`: `SFT->RL` SFT-Stage Overlap with `Clean LLF-8`

Checkpoint `runs_rl/llf8-e4b-grpo-sft2rl-none` initialized from `ckpt/gemma-4-e4b-matched32-lora`, trained on `sft_matched/sft_matched_32tasks.jsonl` (`32` tasks × `20` demos = `640` episodes).

- **Task overlap:** **`7/8`** `Clean LLF-8` tasks are present in `sft_matched_32tasks.jsonl` (`assembly`, `bin-picking`, `button-press-wall`, `faucet-open`, `hand-insert`, `push`, `reach`). **`pick-place` is genuinely SFT-unseen** (`0` demos in `sft_matched_32tasks.jsonl`; verified locally and on `watgpu`), yet `SFT->RL` solves **`19/20` at `it0` and `19/20` at `it8`** via same-family `grasp` transfer (`bin-picking`, `pick-out-of-hole`, `shelf-place`).
- **Exact `(task, layout_idx)` and `obs_0` (`L2 < 1e-6`) overlap:** **`20/160` eval episodes** (`5` each on the `4` `Original-8` tasks `assembly`, `hand-insert`, `push`, `reach`; `0` on `bin-picking`, `button-press-wall`, `faucet-open`, `pick-place`).

| Subset | `n` | `SFT->RL` (`it0 → it8`, `rep1`) | `it8 vs it0` McNemar `p` | `facts` (`it0 → it8`) | `sft2rl vs facts` `it8` `p` |
|---|---:|---|---:|---|---:|
| All `Clean LLF-8` | `160` | `105 → 123` (`122`) | `9.12e-4` | `45 → 112` | `0.0266` |
| SFT-unseen task (`pick-place`) | `20` | `19 → 19` (`19`) | `1.000` | `7 → 17` | `0.500` |
| SFT-seen tasks (all) | `140` | `86 → 104` (`103`) | `9.12e-4` | `38 → 95` | `0.0636` |
| SFT-layout-overlap | `20` | `15 → 15` (`15`) | `1.000` | `5 → 15` | `1.000` |
| SFT-seen & SFT-layout-disjoint | `120` | `71 → 89` (`88`) | `9.12e-4` | `33 → 80` | `0.0636` |
| All SFT-layout-disjoint | `140` | `90 → 108` (`107`) | `9.12e-4` | `40 → 97` | `0.0266` |
| RL-layout-disjoint (`sft2rl`) | `40` | `26 → 31` (`31`) | `0.0625` | `10 → 29` | `0.500` |
| **Jointly SFT+RL layout-disjoint** | **`28`** | **`17 → 22` (`22`)** | **`0.0625`** | **`7 → 20`** | **`0.500`** |
| `d_NN < 5 mm` | `30` | `21 → 22` (`22`) | `1.000` | `6 → 22` | `1.000` |
| `d_NN >= 5 mm` or unseen task | `130` | `84 → 101` (`100`) | `1.51e-3` | `39 → 90` | `0.0266` |

All `+18` episodes of `SFT->RL` improvement over `it0` occur on the `140` SFT-layout-disjoint episodes (`90 → 108/140`, `p = 9.12e-4`), and `+5` occur on the `28` jointly SFT+RL layout-disjoint episodes (`17 → 22/28`, `p = 0.0625`).

---

## 2. `P1-4.2`: `d_NN` Reproduction, `Qwen3.8-27B-FP8`, Clean 3D Position Keys & Within-Task Median Split

- **Legacy raw-float reproduction gate (`Table 9` / `z3_nn_curve.csv`):** **`0` mismatches** (`n = 63, 190, 159, 68`; all `E4B`/`9B` percentages reproduced verbatim).
- **Important measurement correction:** Legacy `parse_start_vec()` extracted **all regex floats** (`6`–`54` floats/task, including split scientific-notation exponents from quaternion fields like `peg_rot` on `peg-insert-side`), not 3D coordinates. Below we report **clean 3D position-key Euclidean distance** over observed `*_pos` 3-vectors (excluding `_prev_obs` and rotations).

### (a) Pooled Clean 3D Position-Key Bins (`Cov-24`, `480` Episodes)

| Bin (`n`) | `E4B` (`none` / `27B` / `Opus` / `m32`) | `Qwen3.5-9B` (`none` / `27B` / `Opus` / `m32`) | `Qwen3.8-27B` (`none` / `Gen-1` / `m32`) |
|---|---|---|---|
| `<5 mm` (`n=76`) | `35.5%` / `50.0%` / `72.4%` / `88.2%` | `34.2%` / `50.0%` / `57.9%` / `84.2%` | `17.1%` / `60.5%` / `94.7%` |
| `5–20 mm` (`n=207`) | `33.8%` / `45.4%` / `69.1%` / `81.2%` | `34.8%` / `48.8%` / `74.4%` / `93.7%` | `29.0%` / `69.1%` / `97.6%` |
| `20–50 mm` (`n=159`) | `27.7%` / `55.3%` / `83.0%` / `82.4%` | `27.0%` / `52.8%` / `81.8%` / `88.7%` | `34.0%` / `67.9%` / `96.9%` |
| **`>=50 mm` (`n=38`)** | `10.5%` / `42.1%` / `86.8%` / **`86.8%`** | `13.2%` / `42.1%` / `89.5%` / **`89.5%`** | `7.9%` / `47.4%` / **`94.7%`** |

*(Legacy raw-float `>=50 mm`, `n=68`: `27B` `7.4%` none / `47.1%` `Gen-1` / **`94.1%`** `m32`.)*

### (b) Within-Task Median Split (`10` Closer vs `10` Farther per Task = `240` Each, Clean 3D Position Keys)

| Model & Arm | Closer `10`/task (`/240`) | Farther `10`/task (`/240`) | `Far − Close` | Task sign-flip `p` |
|---|---:|---:|---:|---:|
| `E4B-it` `none` | `76` (`31.7%`) | `69` (`28.8%`) | `-7` | `0.624` |
| `E4B-it` `t27b` SFT | `117` (`48.8%`) | `119` (`49.6%`) | `+2` | `0.938` |
| `E4B-it` `Opus` SFT | `178` (`74.2%`) | `185` (`77.1%`) | `+7` | `0.361` |
| `E4B-it` `m32` SFT | `211` (`87.9%`) | `188` (`78.3%`) | `-23` | `0.080` |
| `Qwen3.5-9B` `none` | `78` (`32.5%`) | `68` (`28.3%`) | `-10` | `0.370` |
| `Qwen3.5-9B` `t27b` SFT | `113` (`47.1%`) | `126` (`52.5%`) | `+13` | `0.300` |
| `Qwen3.5-9B` `Opus` SFT | `181` (`75.4%`) | `181` (`75.4%`) | `0` | `1.000` |
| `Qwen3.5-9B` `m32` SFT | `222` (`92.5%`) | `211` (`87.9%`) | `-11` | `0.183` |
| `Qwen3.8-27B` `none` | `65` (`27.1%`) | `65` (`27.1%`) | `0` | `1.000` |
| `Qwen3.8-27B` `Gen-1` | `162` (`67.5%`) | `153` (`63.8%`) | `-9` | `0.455` |
| `Qwen3.8-27B` `m32` SFT | `231` (`96.2%`) | `233` (`97.1%`) | `+2` | `0.871` |

No arm shows a statistically significant drop (`p < 0.05`) on within-task farther starts; `27B m32` stays flat at `96.2%` vs `97.1%`.

---

## 3. `P1-4.3`: Paired 95% CIs & Effect Sizes (`p1_paired_cis_effects.csv`)

Full `55`-row table saved to [`p1_paired_cis_effects.csv`](p1_paired_cis_effects.csv) (Newcombe-Wilson Method 10 paired score 95% CI, `20,000`-resample cluster bootstrap 95% CI over tasks or layouts, and Cohen's `h`). Key headline rows:

| Contrast | `n` | `Δ` (pp) | Newcombe 95% CI (pp) | Cluster Boot 95% CI (pp) | Cohen's `h` |
|---|---:|---:|---|---|---:|
| `32`-lay `Qwen3.5-9B` `G1 vs G0` | `288` | `+7.29` | `[+2.75, +11.77]` | `[+2.43, +12.15]` (32 lay.) | `0.148` |
| `32`-lay `Qwen3-14B` `G1 vs G0` | `288` | `+18.40` | `[+12.89, +23.78]` | `[+14.24, +22.57]` (32 lay.) | `0.402` |
| `32`-lay `Qwen3.8-27B` `G1 vs G0` | `288` | `+15.97` | `[+11.33, +20.48]` | `[+11.81, +20.14]` (32 lay.) | `0.327` |
| `27`-task `Qwen3.8-27B` `G1 vs G0` | `540` | `+21.11` | `[+16.30, +25.76]` | `[+10.19, +32.22]` (27 tasks) | `0.427` |
| `27`-task `E4B-it` `m32 vs none` | `540` | `+47.04` | `[+42.17, +51.49]` | `[+34.26, +60.00]` (27 tasks) | `0.979` |
| `27`-task `Qwen3.5-9B` `m32 vs none` | `540` | `+53.15` | `[+48.52, +57.32]` | `[+40.19, +65.56]` (27 tasks) | `1.125` |
| `27`-task `Qwen3.8-27B` `m32 vs none` | `540` | `+59.63` | `[+54.72, +63.98]` | `[+42.04, +75.74]` (27 tasks) | `1.296` |
| `27`-task `E4B-it` `m32 vs Opus-SFT` | `540` | `+6.67` | `[+2.77, +10.54]` | `[-2.22, +16.30]` (27 tasks) | `0.146` |
| `27`-task `Qwen3.5-9B` `m32 vs Opus-SFT` | `540` | `+12.41` | `[+8.53, +16.27]` | `[+1.67, +24.63]` (27 tasks) | `0.285` |
| `Clean LLF-8` `E4B` `facts vs hn` | `160` | `+38.12` | `[+29.90, +45.38]` | `[+32.50, +43.12]` (20 lay.) | `0.782` |
| `Clean LLF-8` `E4B` `facts vs textremoved` | `160` | `+45.00` | `[+36.67, +52.15]` | `[+39.38, +50.00]` (20 lay.) | `0.935` |
| `MT3` `Q14B` `facts vs hn` | `60` | `+33.33` | `[+18.57, +45.96]` | `[+20.00, +46.67]` (20 lay.) | `0.703` |

---

## 4. `P1-4.4`: Waypoint / Triangulation Audit (`assembly` `0/32`) & Unified `Gen-1`/`Gen-3`/`Gen-4` Gap-vs-Direction Reconciliation

### (a) `assembly` `0/32` Diagnosis & Hidden-Goal Triangulation
- Standalone `feedback_mw_gen1.py` solves **`32/32` (`100%`, mean `7.03` steps)** on `assembly` fresh-32 layouts (confirming the program's waypoint/stage controller is sound).
- LLM failures under `Gen-1` stall predominantly in **`carry`** (and `approach`):
  - `E4B-it` (`0/32`, mean cmd err `0.1121`): `18` `carry`, `10` `approach`, `4` `grasp`.
  - `Qwen3.5-9B` (`0/32`, err `0.1478`): `25` `carry`, `6` `approach`, `1` `grasp`.
  - `Qwen3-14B` (`0/32`, err `0.1041`): `19` `carry`, `8` `approach`, `3` `place`, `2` `grasp`.
  - `Qwen3.8-27B` (`5/32`, err `0.0823`): `16` `carry`, `9` `approach`, `1` `grasp`, `1` `place`.
  - `Qwen4-35B` (`14/32`, err `0.1707`): `16` `approach`, `2` `carry`.
- Hidden-goal online triangulation check (`| ||sc*(obj - T_hat)|| - info['obj_to_target'] |` after up to 15 steps on 10 fresh layouts): `7/8` tasks achieve **`0.0000–0.0117 m`** residual (`plate-slide-back` `0.0000`, `plate-slide-side` `0.0001`, `plate-slide-back-side` `0.0002`, `plate-slide` `0.0002`, `shelf-place` `0.0003`, `door-lock` `0.0082`, `door-unlock` `0.0117`). `sweep-into` logged `8.784` because its fitted knowledge file stores an anomalous axis scale `scale = [55.466, 55.465, 1.0]` with `z` offset `-0.3431` (though `success_rate_inside = 1.0` at radius `0.0501`).

### (b) Unified Gap-vs-Direction Reconciliation (`max_i |g_i - s * v_i| <= 0.01`)
Computed with one identical parser and `±0.01` tolerance over all states emitting a `(dx, dy, dz)` triple in `facts` (excluding `grasp` states with no triple, which is why `stay27_q27b_gen1` counts `7,078` states vs `Z5`'s `8,644`):

| Run | Triple States | Negated (`-dir`) | Same-sign (`+dir`) | Key Stage / Task Rates (`-dir` / `+dir`) |
|---|---:|---:|---:|---|
| `rev9_q9b_gen1` | `5,346` | `8.0%` | `0.1%` | `reach` `100.0% / 0.0%`, `place` `27.3% / 0.0%`, `door-open` `26.9% / 0.0%` |
| `rev9_q27b_gen1` | `3,506` | `27.6%` | `0.2%` | `reach` `100.0% / 0.0%`, `place` `88.5% / 6.9%`, `door-open` `84.2% / 0.0%` |
| `stay27_q27b_gen1` | `7,078` | `7.9%` | `0.8%` | `reach-wall` `41.4% / 0.0%`, `place` `100.0% / 0.0%`, `approach`/`carry` `0.0%` |
| `stay27_q27b_gen3` | `7,344` | `3.2%` | `4.7%` | `position` flips `13.7%/1.6% → 0.8%/12.3%` |
| `stay27_q9b_gen4_fresh` | `9,574` | `4.6%` | `10.9%` | `position` `5.1%/19.6%`, `handle-press` `1.4%/90.3%` |

This resolves the earlier apparent discrepancy between the `9`-task and `27`-task audits: `reach` matches `-direction` on `100%` of steps whereas `reach-wall` (the sole reach task in `STAY-27`) bypasses the wall (`41.4%`), and `approach`/`carry` dominate `STAY-27` (`0.0%` match).
