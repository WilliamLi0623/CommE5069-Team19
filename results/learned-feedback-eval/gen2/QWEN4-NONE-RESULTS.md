# Audited `Qwen4-35B-A3B-FP8` Untrained `no feedback` (`27` STAY Tasks)

Blind-audited strictly from raw `run_*/summary.json` files on `watgpu` (`/u701/x366li/llf/team-learned-feedback/runs_opus_teacher/qwen4-35b-none-stay27/`): **`0` TSV mismatches** across all `27` rows (`540/540` episodes `finished_normally = true`). Served on `vllm-qwen4` (`n = 1` run; `8811` `02:00:04` completed `414/540`, resumed by `9482` `00:34:58` completing the remaining `126/540`, total **`2.58` L40S GPU-hours**).

## 1. Audited Totals

| Arm | Solved (`/540`) | `Cov-24` (`/480`) | `Excl-3` (`/60`) | Invalid Steps | Total Tokens | SLURM GPU-h | TSV Match |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen4-35b-none-stay27` (`n=1`) | **`235` (`43.5%`)** | `214` (`44.6%`) | `21` (`35.0%`) | `37 / 11,459` (`0.323%`) | `25,189,358` (`25.2M`) | `2.58 h` (`8811`+`9482`) | `True` (`0` mm) |

## 2. Paired Comparisons vs. `Qwen4` `Gen-0` / `Gen-1` (Outside Registered Holm Families)

| Comparison | Pairs | Arm A / Arm B | `diff` | `only_A / only_B` | Tasks (`+/-/=`) | `T1` (task sign-flip) | `T2` (layout sign-flip) | `T3` (McNemar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gen-0` `r1` vs `none` | `540` | `362 / 235` | `+127` | `176 / 49` | `22 / 5 / 0` | `2.10e-4` | `1.91e-6` | `5.35e-18` |
| `Gen-1` `r1` vs `none` | `540` | `346 / 235` | `+111` | `163 / 52` | `19 / 7 / 1` | `2.07e-3` | `1.91e-6` | `1.59e-14` |
| `Gen-0` 3-run maj. vs `none` | `540` | `363 / 235` | `+128` | `170 / 42` | `20 / 4 / 3` | `1.90e-4` | `1.91e-6` | `1.86e-19` |
| `Gen-1` 3-run maj. vs `none` | `540` | `346 / 235` | `+111` | `160 / 49` | `18 / 7 / 2` | `2.41e-3` | `1.91e-6` | `6.11e-15` |

Note: `Qwen4` runs on `vllm-qwen4` (non-deterministic on identical prompts); `none` is a single run (`n = 1`) and is not pooled across models. Both `Gen-0` and `Gen-1` `facts` substantially outperform `no feedback` (`+111` to `+128` episodes).
