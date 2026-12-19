# Audited `Qwen3.8-27B-FP8` Untrained `none` & Program SFT Results (27 STAY Tasks)

Blind-audited strictly from raw `run_*/summary.json` files on `watgpu` (`0` mismatches against all four summary TSVs; `finished_normally = true` for all `2,160` episodes).

## 1. Per-Arm Audited Totals (`540` Paired Episodes/Arm, `27` Tasks × `20` Layouts)

| Arm | Solved (`/540`) | `Cov-24` (`/480`) | `Excl-3` (`/60`) | Eval Invalid | Total Tokens | Eval Wall (s) | SLURM GPU-h | TSV Match |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `27b_none` (untrained, no feedback) | `142` (`26.3%`) | `130` (`27.1%`) | `12` (`20.0%`) | `0` | `27,872,318` (`27.9M`) | `8,633.42` | `2.48 h` (`8806` `02:00:02` + `9136` `00:28:44`) | `True` |
| `27b_gen0` (untrained, `Gen-0` facts) | `236` (`43.7%`) | `208` (`43.3%`) | `28` (`46.7%`) | `0` | `46,666,820` (`46.7M`) | `7,706.59` | (in `89.49 h` base) | `True` |
| `27b_gen1` (untrained, `Gen-1` facts) | `350` (`64.8%`) | `315` (`65.6%`) | `35` (`58.3%`) | `3` | `33,374,100` (`33.4M`) | `5,936.17` | (in `89.49 h` base) | `True` |
| `27b_m32` (Program SFT, no test text) | **`464` (`85.9%`)** | **`464` (`96.7%`)** | `0` (`0.0%`) | `0` | **`6,201,379` (`6.2M`)** | `7,030.17` | `4.50 h` SFT (`9137`) + `2.00 h` eval (`9138`) | `True` |

Eval token ratio of `27b_m32` vs. untrained `27b_gen1` readers: **`0.186x`** (`0.19x`). Failed launch `8807` (`00:01:14` = `0.02 h`) preceded `9137`.

## 2. Exact Paired Two-Sided Comparisons (Outside Registered `E4B+9B` Holm Family)

| Comparison | Pairs | Arm A / Arm B | Diff | Only A / Only B | Tasks (`+/-/=`) | T1 (task sign-flip) | T2 (layout sign-flip) | T3 (McNemar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `27b_m32` vs `27b_none` | `540` | `464 / 142` | `+322` | `338 / 16` | `22/1/4` | `<= 1.00e-5` (`200k` MC) | `1.91e-6` | `1.18e-79` |
| `27b_m32` vs `27b_gen1` | `540` | `464 / 350` | `+114` | `161 / 47` | `17/5/5` | `0.0254` | `3.81e-6` | `8.37e-16` |
| `27b_gen1` vs `27b_none` | `540` | `350 / 142` | `+208` | `244 / 36` | `23/4/0` | `2.20e-4` (`200k` MC) | `1.91e-6` | `3.86e-39` |
| `27b_gen0` vs `27b_none` | `540` | `236 / 142` | `+94` | `156 / 62` | `16/7/4` | `0.0491` (`200k` MC) | `1.91e-6` | `1.57e-10` |

Note: No `27B` `Claude Opus 5.5`-taught student was run (`9139`/`9140` cancelled unstarted). `d_NN` start-distance stratification was not recomputed for `27B`.
