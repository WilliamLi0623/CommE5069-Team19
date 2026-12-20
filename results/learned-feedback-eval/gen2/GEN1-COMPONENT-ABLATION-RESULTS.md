# `Qwen3.8-27B-FP8` `Gen-1` Single-Edit Additive Component Ablation (Jobs `9493+9525`, `9494`, `9495`)

*(Design note: These three arms are **single-edit add-ons to `Gen-0`** (`Gen-0 + edit`), not leave-one-out removals from `Gen-1`.)*

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), total **`6.00` GPU-hours**
  - `q27b-g1a` (`feedback_mw_gen1a_signed.py`, SHA `8ad2b90e4c9b`): `9493` (`01:30:25`, `TIMEOUT` at `436/540`) + `9525` (`00:32:16`, `COMPLETED 0:0` finishing `104/104` remaining) = **`2.05` h** (`540/540`)
  - `q27b-g1b` (`feedback_mw_gen1b_contact.py`, SHA `748389dcf069`): `9494` (`01:46:50`, `COMPLETED 0:0`) = **`1.78` h** (`540/540`)
  - `q27b-g1c` (`feedback_mw_gen1c_notes.py`, SHA `f8f94b3dec47`): `9495` (`02:10:40`, `COMPLETED 0:0`) = **`2.18` h** (`540/540`)
- **Audit integrity:** `0` TSV vs raw `summary.json` mismatches, `0` non-normal terminations across all `5` arms (`2,700` episodes)

## 1. Stay-27 Summary (`540` paired episodes, `facts` level)

| Arm | Single Edit Added to `Gen-0` | Solved (`/540`) | Invalid | Eval Tok. | vs. `Gen-0` (`T1` / Holm `m=3`) |
|---|---|---:|---:|---:|---|
| `Gen-0` | Baseline (unsigned gaps, prose `contact_def`, `notes[:2]`) | `236` (`43.7%`) | `0` | `46.67M` | Ref. |
| `Gen-1a` | `+` signed per-axis state gaps (`_axis_gap`) | `270` (`50.0%`) | `1` | `42.65M` | `+34` (`0.2142` / `0.4284`) |
| **`Gen-1b`** | **`+` algebraic `contact_def` (`x = key x +dx, ...`)** | **`324` (`60.0%`)** | **`0`** | **`34.89M`** | **`+88` (`3.05e-4` / `9.16e-4`)** |
| `Gen-1c` | `+` low-`z` clearance / repeat-stall notes (up to `3`) | `244` (`45.2%`) | `0` | `46.47M` | `+8` (`0.4941` / `0.4941`) |
| `Gen-1` | All edits combined | `350` (`64.8%`) | `3` | `33.37M` | `+114` (`0.00102`) |

## 2. Paired Exact Contrasts

| Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Tasks (`+/-/=`) | `T1` | `T2` | `T3` | Cohen's `h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g1a vs gen0` | `270` vs `236` | `+34` (`+6.3 [+1.9,+10.6]`) | `90/56` | `10/10/7` | `0.2142` | `0.00781` | `0.00612` | `+0.126` |
| **`g1b vs gen0`** | **`324` vs `236`** | **`+88` (`+16.3 [+12.5,+20.0]`)** | **`106/18`** | **`14/1/12`** | **`3.05e-4`** | **`1.0e-5`** | **`2.31e-16`** | **`+0.328`** |
| `g1c vs gen0` | `244` vs `236` | `+8` (`+1.5 [-0.7,+3.7]`) | `23/15` | `4/6/17` | `0.4941` | `0.2848` | `0.2559` | `+0.030` |
| `gen1 vs g1b` | `350` vs `324` | `+26` (`+4.8 [+0.7,+8.9]`) | `79/53` | `12/8/7` | `0.2760` | `0.02463` | `0.02917` | `+0.099` |
| `gen1 vs g1a` | `350` vs `270` | `+80` (`+14.8 [+11.2,+18.4]`) | `96/16` | `17/1/9` | `2.67e-4` | `1.0e-5` | `4.38e-15` | `+0.301` |
| `gen1 vs g1c` | `350` vs `244` | `+106` (`+19.6 [+15.0,+24.1]`) | `144/38` | `17/4/6` | `0.00181` | `1.0e-5` | `1.00e-15` | `+0.397` |
| `g1b vs g1a` | `324` vs `270` | `+54` (`+10.0 [+5.6,+14.3]`) | `102/48` | `18/3/6` | `0.03792` | `3.59e-4` | `1.23e-5` | `+0.201` |
| `g1c vs g1b` | `244` vs `324` | `-80` (`-14.8 [-18.4,-11.1]`) | `17/97` | `1/16/10` | `1.22e-4` | `7.63e-6` | `8.64e-15` | `-0.298` |

## 3. Takeaway

Algebraic contact-point formulas (`Gen-1b`) **alone** deliver `+88/114` (`77%`) of the entire `Gen-0 -> Gen-1` improvement on `Qwen3.8-27B-FP8` (`236 -> 324`, Holm `m=3: 9.16e-4`, `14` tasks up vs `1` down, tokens `46.67M -> 34.89M`). Signed per-axis gaps (`Gen-1a`) yield `+34` (n.s. on `T1`, Holm `0.428`, notably flipping `plate-slide-back 0 -> 15` and `handle-press 3 -> 17`), and clearance/stall notes (`Gen-1c`) yield `+8` (n.s. across all tests). Full `Gen-1` (`350`) adds `+26` above `Gen-1b` (`T1=0.276`).
