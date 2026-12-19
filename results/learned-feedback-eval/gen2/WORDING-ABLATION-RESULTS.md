# Pre-Registered Wording Ablation Results (`Gen-S` & `Gen-O` vs. `Gen-1`)

Verified from raw JSONL logs via `summarize_wording_ablation.py` (`0` precheck errors; registration commit `01fe2ce01a01a64b02f5d51181d6d21d6dd31ba0`).

## Programs Evaluated (27 External Tasks × 20 Layouts = 540 Pairs/Model)

- **`Gen-1`** (baseline, SHA `5356fb6a3d51`)
- **`Gen-S`** (`wq1`, key-value structured format, SHA `a9ef6d893d03`)
- **`Gen-O`** (`wq2`, alert-and-state-first line ordering, SHA `6e2b31a7a77a`)
- **`Gen-3`** (descriptive reference, perspective flip, SHA `f5...` / `GEN3_SHA` from stored `runs_newtasks`)

## 1. Pre-Registered Tests (`Holm m = 2` per comparison across models)

| Model | Comparison | New / Old (`/540`) | Diff (`sum_d`) | Nonzero Tasks | T1 Raw (Holm) | T2 Raw (Holm) | Only New / Old | T3 McNemar | Reading |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.5-9B` | `wq1` (`Gen-S` vs `Gen-1`) | `230 / 235` | `-5` | `21` | `0.8876` (`1.0000`) | `0.7731` (`0.7731`) | `63 / 68` | `0.7269` | **no difference shown** |
| `Qwen3.5-9B` | `wq2` (`Gen-O` vs `Gen-1`) | `194 / 235` | `-41` | `22` | `0.1017` (`0.2034`) | `0.0015` (`0.0029`) | `45 / 86` | `0.00043` | **not established** |
| `Qwen3.8-27B-FP8` | `wq1` (`Gen-S` vs `Gen-1`) | `336 / 350` | `-14` | `15` | `0.5854` (`1.0000`) | `0.1161` (`0.2322`) | `51 / 65` | `0.2273` | **no difference shown** |
| `Qwen3.8-27B-FP8` | `wq2` (`Gen-O` vs `Gen-1`) | `320 / 350` | `-30` | `19` | `0.1301` (`0.2034`) | `0.0030` (`0.0030`) | `32 / 62` | `0.00259` | **not established** |

## 2. Compute & Invalid-Reply Accounting

| Model | Arm | Solved (`/540`) | Total Steps | Invalid | Total Tokens | Eval Wall (s) | SLURM Job (Elapsed) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3.5-9B` | `Gen-S` | `230` | `11,012` | `0` | `51,478,864` | `4,594.42` | `8821` (`01:18:59`) |
| `Qwen3.5-9B` | `Gen-O` | `194` | `11,714` | `0` | `54,071,793` | `4,901.87` | `8822` (`01:23:56`) |
| `Qwen3.8-27B-FP8` | `Gen-S` | `336` | `8,592` | `0` | `35,445,004` | `6,009.41` | `9442` (`01:43:20`; `8823` cancelled `00:00:54`) |
| `Qwen3.8-27B-FP8` | `Gen-O` | `320` | `8,816` | `1` | `35,538,858` | `6,245.35` | `8824` (`01:46:24`) |

Total completed SLURM runtime: **`6.21` GPU-hours** (`6.22 h` including cancelled `8823`).
