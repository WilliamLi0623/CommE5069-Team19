# Unified Pure-CPU Audits (Exp 3: Round-5 Red-Team Closers)

Generated from `scripts/learned-feedback-eval/run_cpu_maintrack_audits.py` on `watgpu` (`conda activate llf`, `env -u MUJOCO_GL`), archived in `cpu_audits_unified_summary.json`. Zero runtime errors across all five audits.

## 1. Unified-Harness 7-Controller Benchmark (14,000 Episodes)

Canonical Table 1 harness: fresh `mw_env.make(env_name)` per `(task, arm, mode)`, `env.reset(seed=sd)`, `np.random.default_rng(0)` per `(task, arm, mode)`, 20 `BED_SEEDS`, horizon 30, noisy execution = `N(0, 0.02)` on `xyz` plus 10% gripper flip, action clipped to `[-1, 1]` and rounded to 3 decimals. Zero mismatches against all six published Table 1 rows. (Initial reused-env run flipped `box-close` clean by 1 episode on `OneShot_Universal` 18 vs 19 and `OL_Direct` 0 vs 1; fresh-env check reproduced 19/20 and 1/20, while `IterCode_4x` stayed 18/20 clean and 8/20 noisy on both.)

| Controller Arm | All-50 Clean | All-50 Noisy | Gate-27 Clean / Noisy | NonGate-23 Clean / Noisy | >= 18/20 |
|---|---:|---:|---:|---:|---:|
| `OneShot_PerTask` | 631 (63.1%) | 579 (57.9%) | 349 / 321 (540 ep) | 282 / 258 (460 ep) | 29/50 |
| `OneShot_Universal` | 744 (74.4%) | 492 (49.2%) | 401 / 291 | 343 / 201 | 34/50 |
| `IterCode_4x` | 895 (89.5%) | 553 (55.3%) | 510 / 360 | 385 / 193 | 43/50 |
| `OL_Direct` | 687 (68.7%) | 449 (44.9%) | 366 / 265 | 321 / 184 | 31/50 |
| `OL_InternalSim` | 790 (79.0%) | 514 (51.4%) | 458 / 302 | 332 / 212 | 36/50 |
| `CL_NoRecovery` | 864 (86.4%) | 757 (75.7%) | 495 / 416 | 369 / 341 | 38/50 |
| `CL_Full` (`feedback_mw.py`) | 925 (92.5%) | 775 (77.5%) | 537 / 428 | 388 / 347 | 45/50 |

Alternate-harness cross-check (`mw_env.make(..., visual=False, text=True)`, `mw_env.reset(env, sd)`, per-seed RNG `10000 + 31*sd + (0|7)` from `run_itercode_baseline.py`): `OneShot_Universal` `752/485` (`g27=401/296`, `ng23=351/189`), `IterCode_4x` `900/550` (`g27=511/355`, `ng23=389/195`), and `CL_Full` `926/772` (`g27=539/431`, `ng23=387/341`). This fully explains the prior `744/492` vs `752/485` discrepancy on `r0`.

### Paired Contrasts: `CL_Full` vs `IterCode_4x` (Canonical Harness)

| Condition / Split | `CL_Full` | `IterCode_4x` | Diff | McNemar `p` | Task T1 `p` | Newcombe 95% CI (pp) | Cohen's `h` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean All-50 (`1,000`) | 925 | 895 | +30 | 0.00785 | 0.508 | [+0.85, +5.18] | +0.1052 |
| Clean Gate-27 (`540`) | 537 | 510 | +27 | 1.40e-6 | 0.312 | [+3.05, +7.29] | +0.3267 |
| Clean NonGate-23 (`460`) | 388 | 385 | +3 | 0.83 | 0.984 | [-3.37, +4.67] | +0.0178 |
| Noisy All-50 (`1,000`) | 775 | 553 | +222 | 2.96e-30 | 1.80e-4 | [+18.51, +25.81] | +0.4762 |
| Noisy Gate-27 (`540`) | 428 | 360 | +68 | 3.13e-6 | 0.137 | [+7.39, +17.71] | +0.2853 |
| Noisy NonGate-23 (`460`) | 347 | 193 | +154 | 1.14e-33 | 4.58e-5 | [+28.38, +38.27] | +0.6952 |

Key reading: clean performance outside `Gate-27` is tied (`388` vs `385/460`, T1 `0.984`), whereas the noisy robustness margin is larger outside `Gate-27` (`+154/460 = +33.5` pp, T1 `4.58e-5`, `h = +0.695`) than inside `Gate-27` (`+68/540 = +12.6` pp).

### Unified `IterCode_4x` vs `CL_Full` by Manipulation Family (Clean / Noisy)

- `grasp` (16 tasks, 320 ep): `IterCode_4x` `303 / 88` vs `CL_Full` `309 / 240`
- `rotate` (8 tasks, 160 ep): `IterCode_4x` `123 / 113` vs `CL_Full` `140 / 130`
- `press` (7 tasks, 140 ep): `IterCode_4x` `140 / 118` vs `CL_Full` `140 / 117`
- `linear` (6 tasks, 120 ep): `IterCode_4x` `102 / 107` vs `CL_Full` `120 / 89`
- `insert` (5 tasks, 100 ep): `IterCode_4x` `99 / 36` vs `CL_Full` `86 / 87`
- `push` (4 tasks, 80 ep): `IterCode_4x` `68 / 45` vs `CL_Full` `70 / 53`
- `reach` (2 tasks, 40 ep): `IterCode_4x` `40 / 40` vs `CL_Full` `40 / 40`
- `tool` (2 tasks, 40 ep): `IterCode_4x` `20 / 6` vs `CL_Full` `20 / 19`

## 2. Standalone Program Ceilings on RL Suites (`EVAL_LAYOUTS=0`, `BED_SEEDS`)

Both `feedback_mw.py` (`Gen-0`) and `feedback_mw_gen1.py` (`Gen-1`) at `level="action"` solve **100%** of both RL suites:
- **`MT3` (`60` ep):** `60/60 (100.0%)`
- **`Clean LLF-8` (`160` ep):** `160/160 (100.0%)`
- Per-task mean solved steps (identical across `Gen-0` and `Gen-1`): `reach 2.40`, `pick-place 4.70`, `push 5.05`, `hand-insert 6.00`, `assembly 7.05`, `faucet-open 7.45`, `bin-picking 8.00`, `button-press-wall 11.45` (all `20/20`).

## 3. Multi-Tolerance and Cosine Gap-vs-Direction Leak Audit

Reconciliation for `stay27_q27b_gen1` (540 episodes): `8,994` total logged rows = `350` solved terminal rows + `190` unsolved final step-30 observations + `8,454` non-terminal unsolved rows (`8,454 + 190 = 8,644` total unsolved rows). The `8,454` non-terminal rows split into `1,376` triple-free `grasp` states + `7,078` coordinate-triple states.

| Suite | Non-term (Parsed) | `L_inf` neg `@0.005 / 0.01 / 0.02 / 0.05` | `cos(-gap, dir) >= 0.90 / 0.95 / 0.99` | Dom-axis neg | All-axis sign neg |
|---|---:|---:|---:|---:|---:|
| `rev9_q9b_gen1` | 5,657 (5,346) | 5.6% / 8.0% / 8.2% / 12.8% | 17.7% / 11.3% / 7.3% | 28.8% | 7.9% |
| `rev9_q27b_gen1` | 3,955 (3,506) | 9.3% / 27.6% / 27.6% / 39.1% | 53.1% / 48.8% / 27.7% | 57.1% | 31.2% |
| `stay27_q27b_gen1` | 8,454 (7,078) | 5.0% / 7.9% / 9.8% / 15.9% | 29.9% / 27.3% / 19.5% | 42.5% | 17.2% |
| `stay27_q27b_gen3` | 8,720 (7,344) | 1.5% / 3.2% / 5.8% / 13.5% | 26.1% / 22.7% / 15.1% | 36.9% | 14.0% |
| `stay27_q9b_gen4_fresh` | 10,295 (9,574) | 3.4% / 4.6% / 5.3% / 14.1% | 16.0% / 12.9% / 9.3% | 20.1% | 12.1% |

Cosine similarity confirms that `facts` states substantially more directional alignment than strict `±0.01` `L_inf` matching suggests (`cos >= 0.95`: `11.3%`, `48.8%`, `27.3%`; dominant-axis sign match: `28.8%`, `57.1%`, `42.5%`), concentrated in `reach` (`100%` on `rev9`), `place` (`100%` on `stay27`), `press` (`88.9%`), `push` (`90.5%`), and `slide` (`72.8%`), while `approach` (`3.7%`) and `carry` (`7.9%`) on `stay27_q27b_gen1` stay low.

## 4. Direct Per-Step `facts` Fidelity Audit

Comparing generated `facts` text against the controller's internal state and waypoints (with `copy.deepcopy(traj)` before `decide()` so `make_feedback()`'s in-place `traj[-1].stage` update does not trigger a second-call flip on `door-lock` / `faucet-open`):
- `stay27_q27b_gen1`: stage `8,454/8,454 (100.0%)`, steps-left `8,454/8,454`, no-command-leak `8,454/8,454`, 3D gap within `±0.005` rounding `7,078/7,078 (100.0%, max_err=0.005000)`, grasp z-clearance `1,376/1,376`, gripper reading `2,603/2,603`, position mover-to-target distance `2,674/2,674`.
- `rev9_q9b_gen1`: stage `5,657/5,657 (100.0%)`, steps-left `5,657/5,657`, no-command-leak `5,657/5,657`, 3D gap within `±0.005` rounding `5,346/5,346 (100.0%, max_err=0.005000)`, grasp z-clearance `311/311`, gripper reading `3,334/3,334`, position mover-to-target distance `2,836/2,836`.
- Internal `target_point` vs `info['obj_to_target']`: across 24/25 real object-moving tasks, median residual is `0.0000` to `0.0012 m` (max `0.0106 m` on `plate-slide-back`); `sweep-into` retains the known anomalous `[55.466, 55.465, 1.0]` scale (`mean_err=11.91`), and `reach-wall` tracks `hand_pos` rather than `obj_pos` (`mean_err=0.1814`).

## 5. Re-Timed `mw_play.py` CPU Cost Audit

`play_mw/` raw JSONL files are not retained on `watgpu`; counts were verified directly from the 50 `knowledge_mw/*.json` files:
- **Exact total:** **`96,101` episodes**, **`2,247,326` transitions** across 8 families (`push 29,200`, `rotate 15,600`, `linear 13,601`, `grasp 12,400`, `press 11,600`, `insert 9,700`, `tool 2,400`, `reach 1,600`).
- **Timed sample:** 320 episodes across 8 representative tasks (1 per family: `reach`, `pick-place`, `assembly`, `push`, `button-press`, `drawer-open`, `door-open`, `stick-push`; 20 `explore` + 20 `--program feedback_mw.py --noise 0.02` episodes/task) on `watgpu` CPU node.
- **Measured throughput:** `explore 1.0112 s/ep`, `prog_noisy 0.5517 s/ep`, overall mean `0.7814 s/ep` (range `[0.1842, 1.2217]`), `38.882 ms/step`.
- **Extrapolated 96,101-episode cost:** **`20.86` single-core CPU-hours** (range `[4.92, 32.61]`; **`1.74` wall-hours on 12 CPU cores**; `explore`-rate `26.99 h`, `prog_noisy`-rate `14.73 h`), excluding offline `analyze_mw.py` fitting time and slightly over-counting per-call env startup overhead on 20-episode batches.
