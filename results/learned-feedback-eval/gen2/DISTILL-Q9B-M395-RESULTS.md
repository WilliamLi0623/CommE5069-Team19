# Yield-Matched `Qwen3.5-9B` Program SFT Control (`m395`, SLURM Jobs `9491–9492`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), total **`2.28` GPU-hours** (`9491`: SFT `01:11:32 = 1.192 h`, `val_loss 0.3792 -> 0.0343`, `ckpt/qwen3.5-9b-m32-match27b-lora`; `9492`: eval `01:05:03 = 1.084 h`, `COMPLETED 0:0` at `2026-12-20T03:46:38Z`)
- **Dataset:** `sft_p0p1/sft_m32_match27b.jsonl` (`395` demos, `28` tasks matching `27B + Gen-1` teacher yield and task coverage exactly; `2,340` train / `281` val turns, `dropped=0`)
- **TSV:** `runs_maintrack/q9b-m32-match27b/summary_q9b-m32-match27b_1797738398.tsv`
- **Audit integrity:** `0` TSV vs raw `summary.json` mismatches, `0` non-normal terminations, `0` invalid replies across all `5` audited arms (`2,700` episodes)

## 1. `Qwen3.5-9B` Stay-27 Summary (`540` paired episodes, `Test Text = None`)

| Arm (Demos / Tasks) | All-27 (`/540`) | Cov-24 (`/480`) | Excl-3 (`/60`) | Invalid | Eval Tok. |
|---|---:|---:|---:|---:|---:|
| Untrained `none` | `146` (`27.0%`) | `146` | `0` | `0` | `28.23M` |
| `27B + Gen-1` teacher (`395 / 28`) | `259` (`48.0%`) | `239` | `20` | `0` | `19.70M` |
| **`Program m395` (`395 / 28`, matched)** | **`356` (`65.9%`)** | **`356`** | **`0`** | **`0`** | **`12.33M`** |
| `Claude Opus 5.5` teacher (`604 / 32`) | `366` (`67.8%`) | `362` | `4` | `0` | `11.00M` |
| Program `m32` (`640 / 32`, full) | `433` (`80.2%`) | `433` | `0` | `0` | `7.82M` |

## 2. Paired Exact Contrasts (Outside Pre-Registered Holm Family)

| Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Tasks (`+/-/=`) | `T1` | `T2` | `T3` | Cohen's `h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q9B m395 vs t27b` (`All-27`) | `356` vs `259` | `+97` (`+18.0 [+13.1,+22.7]`) | `144/47` | `19/2/6` | `0.01055` | `1.0e-5` | `1.21e-12` | `+0.365` |
| `Q9B m395 vs t27b` (`Cov-24`) | `356` vs `239` | `+117` (`+24.4 [+19.4,+29.1]`) | `144/27` | `19/1/4` | `9.0e-5` | `1.0e-5` | `1.68e-20` | `+0.509` |
| `Q9B m32 vs m395` (`All-27`) | `433` vs `356` | `+77` (`+14.3 [+10.5,+18.0]`) | `96/19` | `14/4/9` | `0.00176` | `1.0e-5` | `1.45e-13` | `+0.324` |
| `Q9B m32 vs m395` (`Cov-24`) | `433` vs `356` | `+77` (`+16.0 [+11.9,+20.2]`) | `96/19` | `14/4/6` | `0.00176` | `1.0e-5` | `1.45e-13` | `+0.430` |
| `Q9B m395 vs Opus` (`All-27`) | `356` vs `366` | `-10` (`-1.9 [-6.4,+2.7]`) | `74/84` | `8/12/7` | `0.8209` | `0.3127` | `0.4741` | `-0.039` |
| `Q9B m395 vs none` (`All-27`) | `356` vs `146` | `+210` (`+38.9 [+33.7,+43.7]`) | `242/32` | `20/2/5` | `4.0e-5` | `1.0e-5` | `4.46e-41` | `+0.801` |

## 3. Exact Additive Decomposition (`+174 = +97 + 77`)

Matching `feedback_mw.py` demos down to the exact `395` episodes and `28` tasks covered by `Qwen3.8-27B-FP8 + Gen-1` cleanly splits the total `+174`-episode `m32 vs 27B` margin on `Qwen3.5-9B`:
- **Trajectory quality (`m395 - 27B`, same `395` demos / `28` tasks):** **`+97` (`55.7%` of gap; `T1=0.0106`, `Cov-24 +117`, `T1=9e-5`)**
- **Yield and extra `4`-task coverage (`m32 - m395`):** **`+77` (`44.3%` of gap; `T1=0.0018`)**
