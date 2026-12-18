# RL Wave MT3 (Qwen3-14B)

Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `/u701/x366li/llf/team-learned-feedback/runs_rl` (`audit_mismatch_count = 0`).

## 1. Overall Arm Summary

| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mt3-q14b-grpo-old-none` | `none` / `shaped` | `14/60` (`23.3%`) | `it8: 22/60` (`36.7%`) | `it8: 22/60` (`36.7%`) | `+8` (`+13.3 pp`) | `31.7%` | `0` | `118.23M` | `56` / `16` / `35` (of `144`) |
| `mt3-q14b-grpo-old-hn` | `hn` / `shaped` | `19/60` (`31.7%`) | `it8: 27/60` (`45.0%`) | `it8: 27/60` (`45.0%`) | `+8` (`+13.3 pp`) | `38.5%` | `0` | `124.78M` | `64` / `23` / `43` (of `144`) |
| `mt3-q14b-grpo-new-facts` | `facts` / `shaped` | `29/60` (`48.3%`) | `it8: 47/60` (`78.3%`) | `it8: 47/60` (`78.3%`) | `+18` (`+30.0 pp`) | `69.6%` | `0` | `90.66M` | `13` / `50` / `73` (of `144`) |

## 2. Checkpoint Trajectories

- **`mt3-q14b-grpo-old-none`**: it0:14/60 -> it1:15/60 -> it2:17/60 -> it3:18/60 -> it4:19/60 -> it5:19/60 -> it6:22/60 -> it7:20/60 -> it8:22/60
- **`mt3-q14b-grpo-old-hn`**: it0:19/60 -> it1:18/60 -> it2:20/60 -> it3:22/60 -> it4:24/60 -> it5:24/60 -> it6:25/60 -> it7:25/60 -> it8:27/60
- **`mt3-q14b-grpo-new-facts`**: it0:29/60 -> it1:34/60 -> it2:37/60 -> it3:37/60 -> it4:45/60 -> it5:43/60 -> it6:44/60 -> it7:47/60 -> it8:47/60

## 3. Exact Paired McNemar & Task Sign-Flip Tests

| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it0_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-none` | Iter 0 | `29/60` | `14/60` | 14 | 15 | 0 | 31 | `6.104e-05` | -- | `3/0/0` | `2.500e-01` |
| `refpeak_it8_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-none` | Matched Peak (it8) | `47/60` | `22/60` | 22 | 25 | 0 | 13 | `5.960e-08` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-q14b-grpo-new-facts_it8_vs_mt3-q14b-grpo-old-none_it8` | Peak vs Peak | `47/60` | `22/60` | 22 | 25 | 0 | 13 | `5.960e-08` | -- | `2/0/1` | `5.000e-01` |
| `final_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-none` | Final | `47/60` | `22/60` | 22 | 25 | 0 | 13 | `5.960e-08` | `1.192e-07` | `2/0/1` | `5.000e-01` |
| `it0_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-hn` | Iter 0 | `29/60` | `19/60` | 19 | 10 | 0 | 31 | `1.953e-03` | -- | `3/0/0` | `2.500e-01` |
| `refpeak_it8_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-hn` | Matched Peak (it8) | `47/60` | `27/60` | 25 | 22 | 2 | 11 | `3.588e-05` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-q14b-grpo-new-facts_it8_vs_mt3-q14b-grpo-old-hn_it8` | Peak vs Peak | `47/60` | `27/60` | 25 | 22 | 2 | 11 | `3.588e-05` | -- | `2/0/1` | `5.000e-01` |
| `final_mt3-q14b-grpo-new-facts_vs_mt3-q14b-grpo-old-hn` | Final | `47/60` | `27/60` | 25 | 22 | 2 | 11 | `3.588e-05` | `3.588e-05` | `2/0/1` | `5.000e-01` |
| `within_mt3-q14b-grpo-old-none_peak_vs_it0` | Within-Arm Peak | `22/60` | `14/60` | 14 | 8 | 0 | 38 | `7.813e-03` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q14b-grpo-old-none_final_vs_it0` | Within-Arm Final | `22/60` | `14/60` | 14 | 8 | 0 | 38 | `7.813e-03` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q14b-grpo-old-hn_peak_vs_it0` | Within-Arm Peak | `27/60` | `19/60` | 19 | 8 | 0 | 33 | `7.813e-03` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q14b-grpo-old-hn_final_vs_it0` | Within-Arm Final | `27/60` | `19/60` | 19 | 8 | 0 | 33 | `7.813e-03` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q14b-grpo-new-facts_peak_vs_it0` | Within-Arm Peak | `47/60` | `29/60` | 28 | 19 | 1 | 12 | `4.005e-05` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-q14b-grpo-new-facts_final_vs_it0` | Within-Arm Final | `47/60` | `29/60` | 28 | 19 | 1 | 12 | `4.005e-05` | -- | `2/0/1` | `5.000e-01` |
