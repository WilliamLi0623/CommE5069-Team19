# 32-Task Scripted-Expert Distillation Baseline (`expert32`, SLURM Jobs `9485–9488`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), total **`4.15` GPU-hours** (`9485`: `E4B` SFT `00:47:47 = 0.80 h`, `val_loss=0.0722`; `9486`: `E4B` eval `00:49:48 = 0.83 h`; `9487`: `Q9B` SFT `01:32:46 = 1.55 h`, `val_loss=0.0583`; `9488`: `Q9B` eval `00:58:23 = 0.97 h`)
- **Dataset:** `sft_expert32/sft_expert32_32tasks.jsonl` (`555/640` demos, `30/32` tasks; `477` unmodified `env.expert_action` + `78` verified native `Sawyer*V2Policy` waypoint replays through unmodified `env.step`; `handle-pull` and `handle-pull-side` have `0/20` demos; `<20`: `peg-insert-side 8`, `shelf-place 10`, `stick-push 10`, `sweep 16`, `push-back 16`, `button-press-wall 18`, `handle-press-side 18`, `door-open 19`)
- **Audit integrity:** `0` TSV vs raw `summary.json` mismatches, `0` non-normal terminations, `0` invalid replies across all `12` audited arms (`6,480` episodes total)

## 1. Use 2 Distillation Summary (`27` tasks, `540` paired episodes/model, `Test Text = None`)

| Teacher Arm (Demos / Tasks) | `E4B` All-27 | `E4B` Cov-24 | `E4B` Excl-3 | `E4B` Tok | `Q9B` All-27 | `Q9B` Cov-24 | `Q9B` Excl-3 | `Q9B` Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrained baseline | `145` | `145` | `0` | `27.7M` | `146` | `146` | `0` | `28.2M` |
| `8`-task expert (`315 / 8`) | `205` | `205` | `0` | `21.4M` | `227` | `227` | `0` | `21.0M` |
| `27B + Gen-1` (`395 / 28`) | `238` | `236` | `2` | `19.4M` | `259` | `239` | `20` | `19.7M` |
| `Claude Opus 5.5` (`604 / 32`) | `363` | `363` | `0` | `11.0M` | `366` | `362` | `4` | `11.0M` |
| **`32`-task scripted expert (`555 / 30`)** | **`357`** | **`357`** | **`0`** | **`12.3M`** | **`390`** | **`390`** | **`0`** | **`10.1M`** |
| Program teacher `m32` (`640 / 32`) | `399` | `399` | `0` | `9.8M` | `433` | `433` | `0` | `7.8M` |

## 2. Paired Exact Contrasts (Outside Pre-Registered Holm Family)

### All-27 (`540` episodes)

| Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Tasks (`+/-/=`) | `T1` | `T2` | `T3` | Cohen's `h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E4B m32 vs expert32` | `399` vs `357` | `+42` (`+7.8 [+3.7,+11.8]`) | `84/42` | `13/7/7` | `0.1442` | `0.00462` | `2.30e-4` | `+0.170` |
| `E4B expert32 vs Opus` | `357` vs `363` | `-6` (`-1.1 [-5.1,+2.9]`) | `59/65` | `10/10/7` | `0.8707` | `0.6909` | `0.6536` | `-0.024` |
| `E4B expert32 vs 27B` | `357` vs `238` | `+119` (`+22.0 [+17.2,+26.7]`) | `160/41` | `20/5/2` | `0.00369` | `1.0e-5` | `8.36e-18` | `+0.447` |
| `E4B expert32 vs u8` | `357` vs `205` | `+152` (`+28.1 [+23.7,+32.4]`) | `170/18` | `19/2/6` | `2.40e-4` | `1.0e-5` | `3.30e-32` | `+0.571` |
| `E4B expert32 vs none` | `357` vs `145` | `+212` (`+39.3 [+34.2,+44.0]`) | `239/27` | `19/3/5` | `5.0e-5` | `1.0e-5` | `1.32e-43` | `+0.809` |
| `Q9B m32 vs expert32` | `433` vs `390` | `+43` (`+8.0 [+4.2,+11.8]`) | `78/35` | `11/6/10` | `0.1227` | `9.16e-5` | `6.45e-5` | `+0.188` |
| `Q9B expert32 vs Opus` | `390` vs `366` | `+24` (`+4.4 [+0.4,+8.5]`) | `74/50` | `9/9/9` | `0.5156` | `0.02115` | `0.03845` | `+0.097` |
| `Q9B expert32 vs 27B` | `390` vs `259` | `+131` (`+24.3 [+18.9,+29.4]`) | `187/56` | `18/6/3` | `0.01305` | `1.0e-5` | `1.14e-17` | `+0.501` |
| `Q9B expert32 vs u8` | `390` vs `227` | `+163` (`+30.2 [+25.3,+34.9]`) | `194/31` | `13/5/9` | `7.48e-4` | `1.0e-5` | `5.08e-30` | `+0.620` |
| `Q9B expert32 vs none` | `390` vs `146` | `+244` (`+45.2 [+40.0,+50.0]`) | `273/29` | `21/2/4` | `3.0e-5` | `1.0e-5` | `6.44e-51` | `+0.938` |

### Coverage Decomposition: Shared `Cov-22` (`440` ep) vs Zero-Demo `handle-pull*` (`40` ep)

| Subset / Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | `T1` | `T2` | `T3` |
|---|---:|---:|---:|---:|---:|---:|
| `E4B m32 vs expert32` (`Cov-22`) | `377` vs `355` | `+22` (`+5.0 [+0.5,+9.5]`) | `63/41` | `0.3851` | `0.0839` | `0.0390` |
| `Q9B m32 vs expert32` (`Cov-22`) | `403` vs `386` | `+17` (`+3.9 [-0.3,+8.1]`) | `52/35` | `0.4338` | `0.0553` | `0.0857` |
| `E4B m32 vs expert32` (`handle-pull*`) | `22` vs `2` | `+20` (`+50.0 [+30.8,+64.8]`) | `21/1` | `0.500` | `6.10e-5` | `1.10e-5` |
| `Q9B m32 vs expert32` (`handle-pull*`) | `30` vs `4` | `+26` (`+65.0 [+47.0,+76.3]`) | `26/0` | `0.500` | `1.53e-5` | `2.98e-8` |

## 3. Takeaway

A matched `32`-task scripted-expert teacher (`555/640`, `30/32` tasks) closes much of the earlier `8`-task expert gap (`205/227 -> 357/390`, matching or edging `Opus 5.5` at `363/366`). Program SFT (`399/433`) leads All-27 by `+42/+43` episodes (`T1=0.144/0.123`, not task-level significant), of which **`+20/+26` come from the two zero-demo tasks (`handle-pull`, `handle-pull-side`)** where the scripted expert yields `0/20` demos; on the `22` shared covered tasks (`440` ep), the gap narrows to `+22/+17` (`T1=0.385/0.434`). Thus, `feedback_mw.py`'s practical distillation edge over the scripted expert comes primarily from `100%` demo yield (`640/640` vs `555/640`) rather than stronger trajectories on already-solvable tasks.
