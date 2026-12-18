# RL Wave custom

Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `runs_rl` (`audit_mismatch_count = 0`).

## 1. Overall Arm Summary

| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mt3-e4b-grpo-old-none` | `none` / `shaped` | `21/60` (`35.0%`) | `it4: 29/60` (`48.3%`) | `it8: 26/60` (`43.3%`) | `+5` (`+8.3 pp`) | `43.5%` | `0` | `100.52M` | `61` / `18` / `54` (of `144`) |
| `mt3-e4b-grpo-old-hn` | `hn` / `shaped` | `24/60` (`40.0%`) | `it5: 32/60` (`53.3%`) | `it8: 31/60` (`51.7%`) | `+7` (`+11.7 pp`) | `48.8%` | `0` | `108.98M` | `56` / `22` / `64` (of `144`) |
| `mt3-e4b-grpo-new-facts` | `facts` / `shaped` | `35/60` (`58.3%`) | `it3: 60/60` (`100.0%`) | `it8: 53/60` (`88.3%`) | `+18` (`+30.0 pp`) | `90.8%` | `0` | `42.96M` | `2` / `50` / `92` (of `144`) |
| `mt3-e4b-grpo-new-facts-binrew` | `facts` / `binary` | `35/60` (`58.3%`) | `it8: 60/60` (`100.0%`) | `it8: 60/60` (`100.0%`) | `+25` (`+41.7 pp`) | `93.1%` | `0` | `42.57M` | `0` / `63` / `80` (of `144`) |

## 2. Checkpoint Trajectories

- **`mt3-e4b-grpo-old-none`**: it0:21/60 -> it1:22/60 -> it2:22/60 -> it3:26/60 -> it4:29/60 -> it5:28/60 -> it6:28/60 -> it7:28/60 -> it8:26/60
- **`mt3-e4b-grpo-old-hn`**: it0:24/60 -> it1:24/60 -> it2:28/60 -> it3:29/60 -> it4:29/60 -> it5:32/60 -> it6:30/60 -> it7:31/60 -> it8:31/60
- **`mt3-e4b-grpo-new-facts`**: it0:35/60 -> it1:48/60 -> it2:52/60 -> it3:60/60 -> it4:57/60 -> it5:56/60 -> it6:56/60 -> it7:54/60 -> it8:53/60
- **`mt3-e4b-grpo-new-facts-binrew`**: it0:35/60 -> it1:36/60 -> it2:57/60 -> it3:57/60 -> it4:59/60 -> it5:59/60 -> it6:59/60 -> it7:60/60 -> it8:60/60

## 3. Exact Paired McNemar & Task Sign-Flip Tests

| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it0_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-none` | Iter 0 | `35/60` | `21/60` | 20 | 15 | 1 | 24 | `5.188e-04` | -- | `2/0/1` | `5.000e-01` |
| `refpeak_it3_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-none` | Matched Peak (it3) | `60/60` | `26/60` | 26 | 34 | 0 | 0 | `1.164e-10` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-e4b-grpo-new-facts_it3_vs_mt3-e4b-grpo-old-none_it4` | Peak vs Peak | `60/60` | `29/60` | 29 | 31 | 0 | 0 | `9.313e-10` | -- | `2/0/1` | `5.000e-01` |
| `final_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-none` | Final | `53/60` | `26/60` | 26 | 27 | 0 | 7 | `1.490e-08` | `4.470e-08` | `2/0/1` | `5.000e-01` |
| `it0_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-hn` | Iter 0 | `35/60` | `24/60` | 20 | 15 | 4 | 21 | `1.921e-02` | -- | `1/1/1` | `1.000e+00` |
| `refpeak_it3_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-hn` | Matched Peak (it3) | `60/60` | `29/60` | 29 | 31 | 0 | 0 | `9.313e-10` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-e4b-grpo-new-facts_it3_vs_mt3-e4b-grpo-old-hn_it5` | Peak vs Peak | `60/60` | `32/60` | 32 | 28 | 0 | 0 | `7.451e-09` | -- | `2/0/1` | `5.000e-01` |
| `final_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-old-hn` | Final | `53/60` | `31/60` | 31 | 22 | 0 | 7 | `4.768e-07` | `9.537e-07` | `2/0/1` | `5.000e-01` |
| `it0_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-new-facts-binrew` | Iter 0 | `35/60` | `35/60` | 29 | 6 | 6 | 19 | `1.000e+00` | -- | `1/1/1` | `1.000e+00` |
| `refpeak_it3_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-new-facts-binrew` | Matched Peak (it3) | `60/60` | `57/60` | 57 | 3 | 0 | 0 | `2.500e-01` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-e4b-grpo-new-facts_it3_vs_mt3-e4b-grpo-new-facts-binrew_it8` | Peak vs Peak | `60/60` | `60/60` | 60 | 0 | 0 | 0 | `1.000e+00` | -- | `0/0/3` | `1.000e+00` |
| `final_mt3-e4b-grpo-new-facts_vs_mt3-e4b-grpo-new-facts-binrew` | Final | `53/60` | `60/60` | 53 | 0 | 7 | 0 | `1.563e-02` | `1.563e-02` | `0/2/1` | `5.000e-01` |
| `within_mt3-e4b-grpo-old-none_peak_vs_it0` | Within-Arm Peak | `29/60` | `21/60` | 21 | 8 | 0 | 31 | `7.813e-03` | -- | `1/0/2` | `1.000e+00` |
| `within_mt3-e4b-grpo-old-none_final_vs_it0` | Within-Arm Final | `26/60` | `21/60` | 20 | 6 | 1 | 33 | `1.250e-01` | -- | `1/0/2` | `1.000e+00` |
| `within_mt3-e4b-grpo-old-hn_peak_vs_it0` | Within-Arm Peak | `32/60` | `24/60` | 24 | 8 | 0 | 28 | `7.813e-03` | -- | `1/0/2` | `1.000e+00` |
| `within_mt3-e4b-grpo-old-hn_final_vs_it0` | Within-Arm Final | `31/60` | `24/60` | 24 | 7 | 0 | 29 | `1.563e-02` | -- | `1/0/2` | `1.000e+00` |
| `within_mt3-e4b-grpo-new-facts_peak_vs_it0` | Within-Arm Peak | `60/60` | `35/60` | 35 | 25 | 0 | 0 | `5.960e-08` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-e4b-grpo-new-facts_final_vs_it0` | Within-Arm Final | `53/60` | `35/60` | 33 | 20 | 2 | 5 | `1.211e-04` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-e4b-grpo-new-facts-binrew_peak_vs_it0` | Within-Arm Peak | `60/60` | `35/60` | 35 | 25 | 0 | 0 | `5.960e-08` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-e4b-grpo-new-facts-binrew_final_vs_it0` | Within-Arm Final | `60/60` | `35/60` | 35 | 25 | 0 | 0 | `5.960e-08` | -- | `2/0/1` | `5.000e-01` |
