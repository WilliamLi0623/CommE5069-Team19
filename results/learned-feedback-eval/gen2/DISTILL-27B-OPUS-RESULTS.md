# `Qwen3.8-27B-FP8` `Claude Opus 5.5` Teacher Distillation (SLURM Jobs `9489–9490`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), total **`7.50` GPU-hours** (`9489`: SFT `04:59:34 = 4.99 h`, `val_loss_after=0.0933`, `peak_vram_gb=68.65`, `ckpt/qwen3.8-27b-opus55-lora`; `9490`: eval `02:30:17 = 2.50 h`, completed all `27/27` tasks with `rc=0` and `vllm stopped` at `2026-12-20T01:29:57Z` right as SLURM marked epilog `TIMEOUT`)
- **TSV:** `runs_opus_teacher/qwen3.8-27b-opus55-stay27/summary_qwen3.8-27b-opus55-stay27_1797730186.tsv`
- **Audit integrity:** `0` TSV vs raw `summary.json` mismatches, `0` non-normal terminations, `0` invalid replies on `27b_opus`, `27b_m32`, `27b_none`, and `27b_gen0` (`3` invalid on `27b_gen1`)

## 1. `Qwen3.8-27B-FP8` Stay-27 Summary (`540` paired episodes)

| Arm | All-27 (`/540`) | Cov-24 (`/480`) | Excl-3 (`/60`) | Invalid | Eval Tok. |
|---|---:|---:|---:|---:|---:|
| Untrained `none` | `142` (`26.3%`) | `130` | `12` | `0` | `27.87M` |
| `Gen-0` `facts` | `236` (`43.7%`) | `208` | `28` | `0` | `46.67M` |
| `Gen-1` `facts` | `350` (`64.8%`) | `315` | `35` | `3` | `33.37M` |
| **`Claude Opus 5.5` student (`604` demos)** | **`403` (`74.6%`)** | **`399`** | **`4`** | **`0`** | **`9.55M`** |
| Program student `m32` (`640` demos) | `464` (`85.9%`) | `464` | `0` | `0` | `6.20M` |

## 2. Paired Exact Contrasts (Outside Pre-Registered Holm Family)

| Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Tasks (`+/-/=`) | `T1` | `T2` | `T3` | Cohen's `h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `27B m32 vs Opus` (`All-27`) | `464` vs `403` | `+61` (`+11.3 [+8.0,+14.7]`) | `76/15` | `10/6/11` | `0.08868` | `1.0e-5` | `5.48e-11` | `+0.287` |
| `27B m32 vs Opus` (`Cov-24`) | `464` vs `399` | `+65` (`+13.5 [+10.0,+17.3]`) | `76/11` | `10/5/9` | `0.05237` | `1.0e-5` | `4.21e-13` | `+0.479` |
| `27B Opus vs Gen-1` (`All-27`) | `403` vs `350` | `+53` (`+9.8 [+4.5,+15.0]`) | `135/82` | `16/8/3` | `0.3191` | `1.22e-4` | `3.91e-4` | `+0.214` |
| `27B Opus vs Gen-0` (`All-27`) | `403` vs `236` | `+167` (`+30.9 [+25.8,+35.8]`) | `206/39` | `19/6/2` | `0.00242` | `1.0e-5` | `1.31e-28` | `+0.641` |
| `27B Opus vs none` (`All-27`) | `403` vs `142` | `+261` (`+48.3 [+43.0,+53.2]`) | `291/30` | `20/3/4` | `1.05e-4` | `1.0e-5` | `7.61e-55` | `+1.009` |
| `27B m32 vs Gen-1` (`All-27`) | `464` vs `350` | `+114` (`+21.1 [+16.1,+26.0]`) | `161/47` | `17/5/5` | `0.02588` | `1.0e-5` | `8.38e-16` | `+0.501` |
| `27B m32 vs none` (`All-27`) | `464` vs `142` | `+322` (`+59.6 [+54.7,+64.0]`) | `338/16` | `22/1/4` | `1.0e-5` | `1.0e-5` | `1.18e-79` | `+1.296` |

## 3. Takeaway

On `Qwen3.8-27B-FP8`, the `Claude Opus 5.5` student solves **`403/540` (`74.6%`, `9.55M` tok)**, replicating the exact same ordering seen on `E4B` (`399` vs `363`) and `9B` (`433` vs `366`): program SFT (`m32`: `464/540`, `6.20M` tok) leads by **`+61` episodes (`+65` on `Cov-24`, `76/11`, `T1=0.052`, `T3=4.21e-13`)** at `0.65x` the eval tokens. Most of the `m32` margin concentrates on the same three handle tasks where the `Opus` teacher struggles across all three model scales (`handle-press 3/20`, `handle-pull 0/20`, `handle-pull-side 0/20` vs `m32` `20/19/20`), while `Opus` holds `4/60` on `Excl-3` (`plate-slide-back-side`).
