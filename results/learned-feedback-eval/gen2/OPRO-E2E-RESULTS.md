# End-to-End `OPRO / ProTeGi` Prompt-Only Baseline (Use 1, SLURM Jobs `9516–9518`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), total **`8.05` GPU-hours** (`9516` opt: `02:53:27 = 2.89 h`; `9517` `9B` eval: `02:00:15 = 2.00 h`; `9518` `27B` eval: `03:09:31 = 3.16 h`; all `COMPLETED 0:0`)
- **Audit integrity:** `0` TSV vs raw `summary.json` mismatches, `0` non-normal terminations, `0` invalid replies across all `4` held-out OPRO evaluations (`1,656` episodes) and all `7` dev evaluations (`1,134` episodes)

## 1. Optimization Trajectory (`162`-ep dev split, `Qwen3.5-9B`, `3` rounds × `2` candidates)

| Candidate | Dev Solved (`/162`) | Rate | Invalid | Notes |
|---|---:|---:|---:|---|
| `g0` (`feedback_mw.py`) | `69` | `42.6%` | `0` | Baseline |
| `r1_c0` | `53` | `32.7%` | `0` | `axis_signed` + header + warn |
| `r1_c1` | `68` | `42.0%` | `0` | Rejected candidate |
| **`r2_c0` (selected)** | **`70`** | **`43.2%`** | **`0`** | `gap_format=default`, `warn="Avoid repetitive motions that do not change state."`, SHA1 `3d958626d945` |
| `r2_c1` | `54` | `33.3%` | `0` | Rejected candidate |
| `r3_c0` | `65` | `40.1%` | `0` | Rejected candidate |
| `r3_c1` | `65` | `40.1%` | `0` | Rejected candidate |

## 2. Held-Out Evaluation (`fresh32`: `288` ep; `stay27`: `540` ep; `facts` level)

| Model / Split | `Gen-0` | **`OPRO` (`r2_c0`)** | `Gen-1` | `OPRO` Tok. | `Gen-1` vs `OPRO` (`T1`/`T2`/`T3`) | `OPRO` vs `Gen-0` (`T1`/`T2`/`T3`) |
|---|---:|---:|---:|---:|---|---|
| `Qwen3.5-9B` `fresh32` | `112` (`38.9%`) | `110` (`38.2%`) | **`133` (`46.2%`)** | `26.72M` | `+23` (`34/11`, `0.0156`/`0.0084`/`8.24e-4`, `h=+0.162`) | `-2` (`6/8`, `0.875`/`0.807`/`0.791`) |
| `Qwen3.5-9B` `stay27` | `187` (`34.6%`) | `229` (`42.4%`) | `235` (`43.5%`) | `47.80M` | `+6` (`81/75`, `0.880`/`0.612`/`0.689`, `h=+0.022`) | **`+42`** (`60/18`, `0.0406`/`1.07e-4`/`1.97e-6`, `h=+0.160`) |
| `Qwen3.8-27B` `fresh32` | `149` (`51.7%`) | `156` (`54.2%`) | **`195` (`67.7%`)** | `21.02M` | `+39` (`46/7`, `0.109`/`5.0e-6`/`4.00e-8`, `h=+0.279`) | `+7` (`19/12`, `0.313`/`0.300`/`0.281`) |
| `Qwen3.8-27B` `stay27` | `236` (`43.7%`) | `241` (`44.6%`) | **`350` (`64.8%`)** | `46.89M` | **`+109`** (`143/34`, `6.1e-4`/`1.0e-5`/`4.19e-17`, `h=+0.408`) | `+5` (`33/28`, `0.751`/`0.591`/`0.609`) |

## 3. Takeaway

Black-box prompt optimization (`OPRO`, `1,134` dev episodes) selects a single anti-repetition warning (`"Avoid repetitive motions that do not change state."`) that helps `Qwen3.5-9B` on `stay27` (`+42` over `Gen-0`, `229` vs `Gen-1` `235`, `T1=0.88`). However, prompt-only edits cannot recover the structural algebraic `contact_def` formula (`Gen-1b`): `Gen-1` leads `OPRO` by **`+23` on `9B fresh32` (`T1=0.0156`), `+39` on `27B fresh32` (`T2=5.0e-6`), and `+109` on `27B stay27` (`T1=6.1e-4`, `T3=4.19e-17`)**.
