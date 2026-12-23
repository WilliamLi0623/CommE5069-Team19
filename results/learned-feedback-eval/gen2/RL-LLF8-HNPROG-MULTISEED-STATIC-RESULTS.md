# Clean LLF-8 3-Seed `hn_prog` and Seed-42 `static_only` 2x2 Results (Jobs 9533, 9534, 9535)

Blind raw-JSONL audit across all 15 `Clean LLF-8` GRPO runs (`Gemma-4-E4B-it`, `feedback_program_sha=5356fb6a3d51`, `0` mismatches, `0/0` invalid replies across every new run).

## Compute Accounting

- Job `9533` (`llf8-e4b-grpo-s42-static`, `gpu-1-vm`): `COMPLETED`, `04:38:15` (`4.64` GPU-h), `0` mismatches, `0/0` invalid, `150.70M` tok, `256` opt steps, `kl_mean=0.0317`.
- Job `9534` (`llf8-e4b-grpo-s102-hnprog`, `gpu-1-vm`): `COMPLETED`, `04:54:21` (`4.91` GPU-h), `0` mismatches, `0/0` invalid, `179.01M` tok, `255` opt steps, `kl_mean=0.0230`.
- Job `9535` (`llf8-e4b-grpo-s202-hnprog`, `gpu-1-vm`): `COMPLETED`, `04:59:34` (`4.99` GPU-h), `0` mismatches, `0/0` invalid, `184.13M` tok, `254` opt steps, `kl_mean=0.0274`.
- Total new GPU-hours: **`14.54` GPU-h** (plus prior job `9528` `s42-hnprog`, `4.91` GPU-h).

## Full 3-Seed `{42, 102, 202}` Summary (`Clean LLF-8`, `/160`)

| Arm | `it0` (s42/s102/s202) | `it8` (s42/s102/s202) | `it8` Mean +/- SD | Gain Mean +/- SD | AUC Mean +/- SD | Disjoint `it8` Mean +/- SD |
|---|---|---|---:|---:|---:|---:|
| `facts` | 45/50/50 | 112/100/110 | **107.3 +/- 6.4** (67.1 +/- 4.0%) | +59.0 +/- 8.5 | 55.2 +/- 1.6% | 66.8 +/- 7.4% |
| `hn_prog` | 52/57/49 | 99/97/97 | **97.7 +/- 1.2** (61.0 +/- 0.7%) | +45.0 +/- 4.4 | 50.6 +/- 1.3% | 63.1 +/- 1.0% |
| `hn` | 45/43/46 | 51/52/60 | **54.3 +/- 4.9** (34.0 +/- 3.1%) | +9.7 +/- 4.0 | 31.9 +/- 0.7% | 35.8 +/- 6.4% |
| `none` | 39/40/39 | 44/51/54 | **49.7 +/- 5.1** (31.0 +/- 3.2%) | +10.3 +/- 5.0 | 26.9 +/- 0.6% | 33.1 +/- 5.8% |

## 3-Seed Paired Differences (`it8`, Exact McNemar per Seed)

| Contrast | Diffs (s42/s102/s202) | Mean +/- SD (pp) | Seed 42 (`p`, `h`, disj `p`) | Seed 102 (`p`, `h`, disj `p`) | Seed 202 (`p`, `h`, disj `p`) |
|---|---|---:|---|---|---|
| `hn_prog - hn` | +48/+45/+37 | +43.3 +/- 5.7 (+27.1 +/- 3.5) | `1.1e-11`, `+0.611`, disj `1.55e-06` | `1.97e-11`, `+0.572`, disj `7.63e-05` | `5.73e-08`, `+0.467`, disj `0.00739` |
| `hn_prog - none` | +55/+46/+43 | +48.0 +/- 6.2 (+30.0 +/- 3.9) | `3.29e-14`, `+0.707`, disj `4.17e-07` | `1.04e-11`, `+0.585`, disj `7.63e-06` | `4.24e-09`, `+0.545`, disj `0.00235` |
| `facts - hn_prog` | +13/+3/+13 | +9.7 +/- 5.8 (+6.0 +/- 3.6) | `0.0192`, `+0.172`, disj `0.0215` | `0.728`, `+0.038`, disj `0.508` | `0.041`, `+0.170`, disj `0.581` |
| `facts - hn` | +61/+48/+50 | +53.0 +/- 7.0 (+33.1 +/- 4.4) | `1.39e-17`, `+0.782`, disj `9.31e-10` | `3.5e-11`, `+0.610`, disj `0.00131` | `2.97e-11`, `+0.637`, disj `0.00258` |

Key 3-seed finding: `hn_prog` captures **`81.8%`** (`43.3 / 53.0`) of the 3-seed `facts - hn` margin (`97.7 +/- 1.2` vs `107.3 +/- 6.4`, `hn 54.3 +/- 4.9`, `none 49.7 +/- 5.1`). The residual `facts - hn_prog` margin (`+9.7 +/- 5.8`, `+6.0 +/- 3.6` pp) is inconsistent across seeds (`+13, +3, +13`; full `p = 0.019, 0.728, 0.041`; layout-disjoint `p = 0.021, 0.508, 0.581`, with `hn_prog` ahead `36` vs `33/56` on Seed 102 disjoint).

## Exact Seed-42 2x2 Decomposition (`(Static Plan/Formula) x (Per-Step Feedback)`)

| Arm | Static `t=0` Plan/Formula | Per-Step Feedback | `it0..8` (`/160`) | `it8` | Disjoint (`n=72`) |
|---|---|---|---|---:|---:|
| `none` | No (native inst.) | None | `39 -> 41 -> 39 -> 40 -> 45 -> 45 -> 48 -> 45 -> 44` | **44** (27.5%) | 17 -> 20/72 |
| `hint` | No (prog inst. only) | None | `44 -> 43 -> 45 -> 44 -> 44 -> 45 -> 44 -> 45 -> 44` | **44** (27.5%) | 18 -> 19/72 |
| `hn` | No (native inst.) | LLF-Bench `hn` | `45 -> 47 -> 50 -> 52 -> 46 -> 51 -> 52 -> 52 -> 51` | **51** (31.9%) | 21 -> 22/72 |
| `static_only` (9533) | Yes | None | `53 -> 54 -> 56 -> 67 -> 69 -> 78 -> 88 -> 82 -> 94` | **94** (58.8%) | 25 -> 39/72 |
| `hn_prog` (9528) | Yes | LLF-Bench `hn` | `52 -> 43 -> 58 -> 77 -> 88 -> 105 -> 97 -> 99 -> 99` | **99** (61.9%) | 26 -> 45/72 |
| `facts` | Yes | Program `facts` | `45 -> 57 -> 64 -> 69 -> 84 -> 101 -> 113 -> 116 -> 112` | **112** (70.0%) | 18 -> 53/72 |

### Seed-42 Paired Exact McNemar Tests

| Contrast | `A` vs `B` | Diff | Disc. (`A/B`) | McNemar `p` | Cohen's `h` | Disjoint (`n=72`, `p`) |
|---|---|---:|---:|---:|---:|---|
| `static_only vs hint` | 94 vs 44 | +50 | 52/2 | 1.65e-13 | +0.643 | 39 vs 19 (`1.097e-05`) |
| `static_only vs none` | 94 vs 44 | +50 | 55/5 | 1.038e-11 | +0.643 | 39 vs 20 (`6.604e-05`) |
| `static_only vs hn` | 94 vs 51 | +43 | 46/3 | 6.981e-11 | +0.547 | 39 vs 22 (`7.629e-05`) |
| `hn_prog vs static_only` | 99 vs 94 | +5 | 19/14 | 0.4869 | +0.064 | 45 vs 39 (`0.2632`) |
| `facts vs static_only` | 112 vs 94 | +18 | 23/5 | 0.0009122 | +0.236 | 53 vs 39 (`0.0001221`) |
| `facts vs hn_prog` | 112 vs 99 | +13 | 20/7 | 0.01916 | +0.172 | 53 vs 45 (`0.02148`) |

## Per-Task `it8` Breakdown (3-Seed Mean `/20` and Seed-42 `static_only`)

| Task | `none` 3s | `hn` 3s | `hn_prog` 3s (s42/s102/s202) | `facts` 3s (s42/s102/s202) | `static_only` s42 |
|---|---:|---:|---:|---:|---:|
| `reach` | 20.0 | 20.0 | 20.0 (20/20/20) | 20.0 (20/20/20) | 20 |
| `push` | 7.0 | 11.7 | 15.0 (19/15/11) | 19.3 (19/19/20) | 10 |
| `pick-place` | 0.0 | 0.0 | 19.0 (19/20/18) | 18.7 (17/19/20) | 16 |
| `button-press-wall` | 7.7 | 8.7 | 20.0 (20/20/20) | 18.3 (20/15/20) | 19 |
| `bin-picking` | 0.0 | 0.0 | 0.0 (0/0/0) | 0.0 (0/0/0) | 0 |
| `hand-insert` | 3.7 | 4.0 | 5.3 (1/4/11) | 17.0 (20/15/16) | 15 |
| `faucet-open` | 11.3 | 10.0 | 18.3 (20/18/17) | 11.7 (16/10/9) | 14 |
| `assembly` | 0.0 | 0.0 | 0.0 (0/0/0) | 2.3 (0/2/5) | 0 |
