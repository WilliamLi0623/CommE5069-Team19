# `IterCode_4x` Iterative Code Synthesis Baseline (`P0-3` Use 0)

Four rounds of `claude-opus-5-5@medium` surgical refinement starting from `OneShot_Universal` (`r0`), calibrated strictly on **`seeds 101..105`** (`5` seeds × `50` tasks = `250` clean + `250` noisy = `500` eps/round, `2,000` total calibration episodes; **zero contact with `BED_SEEDS` `401..421`**; total Opus spend **`$2.20`**). All rounds had **`0` runtime errors**. Final controller saved to [`scripts/learned-feedback-eval/itercode_best_policy.py`](../../../scripts/learned-feedback-eval/itercode_best_policy.py).

## 1. Calibration & Blind `BED_SEEDS` Learning Curve

| Round | Cal Clean (`/250`) | Cal Noisy (`/250`) | Kept? | Cost (USD) | Blind `BED` Clean (`/1000`) | Blind `BED` Noisy (`/1000`) |
|---|---:|---:|---|---:|---:|---:|
| `r0` (`OneShot_Universal`)* | `185` (`74.0%`) | `128` (`51.2%`) | Base | `$0.00` | `752` (`75.2%`) | `485` (`48.5%`) |
| `r1` | `193` (`77.2%`) | `132` (`52.8%`) | Yes | `$0.55` | `785` (`78.5%`) | `505` (`50.5%`) |
| `r2` | `204` (`81.6%`) | `140` (`56.0%`) | Yes | `$0.54` | `817` (`81.7%`) | `526` (`52.6%`) |
| `r3` | `220` (`88.0%`) | `146` (`58.4%`) | Yes | `$0.64` | `875` (`87.5%`) | `547` (`54.7%`) |
| **`r4` (`IterCode_4x`)** | **`227` (`90.8%`)** | **`147` (`58.8%`)** | **Yes (Best)** | `$0.48` | **`900` (`90.0%`)** | **`550` (`55.0%`)** |

*\*Note: Under this script's RNG seed (`10000+sd*31`) and gripper-flip loop, `r0` scored `752/485` vs. `eval_oneshot_scripts.py`'s stored `744/492`.*

## 2. Summary vs. `OneShot_Universal` and `CL_Full` (`BED_SEEDS`, `1,000` Episodes/Arm)

- **All-50 Clean:** `IterCode_4x` **`900/1,000` (`90.0%`)** vs. `OneShot_Universal` `744/1,000` (`752` re-eval) and `CL_Full` **`925/1,000` (`92.5%`)**.
- **All-50 Noisy (`0.02` pos. jitter + `10%` gripper flips):** `IterCode_4x` **`550/1,000` (`55.0%`)** vs. `OneShot_Universal` `492/1,000` (`485` re-eval) and `CL_Full` **`775/1,000` (`77.5%`)** (**`+225` advantage for `CL_Full`**).
- **`27`-Task Clean:** `IterCode_4x` **`511/540` (`94.6%`)** vs. `CL_Full` `537/540` (`99.4%`).
- **Tasks `>= 18/20` Clean:** `IterCode_4x` **`43/50`** vs. `OneShot_Universal` `34/50` and `CL_Full` `45/50`.

## 3. Per-Family Clean / Noisy Breakdown (`IterCode_4x`, `1,000` Episodes)

| Family | Tasks (Eps) | `IterCode_4x` (Clean / Noisy) | `CL_Full` (Clean / Noisy) |
|---|---|---:|---:|
| `grasp` | `16` (`320`) | `305 / 68` | **`309 / 240`** |
| `rotate` | `8` (`160`) | `126 / 114` | **`140 / 130`** |
| `press` | `7` (`140`) | **`140 / 129`** | `140 / 117` |
| `linear` | `6` (`120`) | `102 / 104` | **`120`** `/ 89` |
| `insert` | `5` (`100`) | **`99`** `/ 42` | `86 /` **`87`** |
| `push` | `4` (`80`) | `68 / 44` | **`70 / 53`** |
| `reach` | `2` (`40`) | **`40 / 40`** | **`40 / 40`** |
| `tool` | `2` (`40`) | **`20`** `/ 9` | **`20 / 19`** |
| **All 50** | **`50` (`1,000`)** | **`900 / 550`** | **`925 / 775`** |

Iterative code synthesis closes ~86% of the clean gap to `CL_Full` (`+148` clean in 4 rounds, `$2.20`, and leads noisy *press* `129` vs `117` and noisy *linear* `104` vs `89`), yet trails sharply on noisy *grasp* (`68` vs `240`) and *insert* (`42` vs `87`) where `CL_Full`'s play-calibrated gripper-hold and stall-recovery logic dominates.
