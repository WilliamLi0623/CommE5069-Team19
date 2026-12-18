# RL Wave MT3 (Qwen3.5-9B)

Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `/u701/x366li/llf/team-learned-feedback/runs_rl` (`audit_mismatch_count = 0`).

## 1. Overall Arm Summary

| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mt3-q9b-grpo-old-none` | `none` / `shaped` | `16/60` (`26.7%`) | `it3: 41/60` (`68.3%`) | `it8: 20/60` (`33.3%`) | `+4` (`+6.7 pp`) | `52.9%` | `63` | `68.91M` | `48` / `37` / `59` (of `144`) |
| `mt3-q9b-grpo-old-hn` | `hn` / `shaped` | `18/60` (`30.0%`) | `it8: 60/60` (`100.0%`) | `it8: 60/60` (`100.0%`) | `+42` (`+70.0 pp`) | `75.2%` | `31` | `62.63M` | `20` / `58` / `66` (of `144`) |
| `mt3-q9b-grpo-new-facts` | `facts` / `shaped` | `48/60` (`80.0%`) | `it7: 60/60` (`100.0%`) | `it8: 60/60` (`100.0%`) | `+12` (`+20.0 pp`) | `98.5%` | `1` | `21.30M` | `1` / `38` / `105` (of `144`) |

## 2. Checkpoint Trajectories

- **`mt3-q9b-grpo-old-none`**: it0:16/60 -> it1:26/60 -> it2:28/60 -> it3:41/60 -> it4:39/60 -> it5:40/60 -> it6:40/60 -> it7:20/60 -> it8:20/60
- **`mt3-q9b-grpo-old-hn`**: it0:18/60 -> it1:22/60 -> it2:28/60 -> it3:37/60 -> it4:40/60 -> it5:58/60 -> it6:57/60 -> it7:59/60 -> it8:60/60
- **`mt3-q9b-grpo-new-facts`**: it0:48/60 -> it1:58/60 -> it2:58/60 -> it3:60/60 -> it4:59/60 -> it5:59/60 -> it6:59/60 -> it7:60/60 -> it8:60/60

## 3. Exact Paired McNemar & Task Sign-Flip Tests

| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it0_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-none` | Iter 0 | `48/60` | `16/60` | 16 | 32 | 0 | 12 | `4.657e-10` | -- | `3/0/0` | `2.500e-01` |
| `refpeak_it7_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-none` | Matched Peak (it7) | `60/60` | `20/60` | 20 | 40 | 0 | 0 | `1.819e-12` | -- | `2/0/1` | `5.000e-01` |
| `peak_mt3-q9b-grpo-new-facts_it7_vs_mt3-q9b-grpo-old-none_it3` | Peak vs Peak | `60/60` | `41/60` | 41 | 19 | 0 | 0 | `3.815e-06` | -- | `2/0/1` | `5.000e-01` |
| `final_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-none` | Final | `60/60` | `20/60` | 20 | 40 | 0 | 0 | `1.819e-12` | `3.638e-12` | `2/0/1` | `5.000e-01` |
| `it0_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-hn` | Iter 0 | `48/60` | `18/60` | 17 | 31 | 1 | 11 | `1.537e-08` | -- | `3/0/0` | `2.500e-01` |
| `refpeak_it7_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-hn` | Matched Peak (it7) | `60/60` | `59/60` | 59 | 1 | 0 | 0 | `1.000e+00` | -- | `1/0/2` | `1.000e+00` |
| `peak_mt3-q9b-grpo-new-facts_it7_vs_mt3-q9b-grpo-old-hn_it8` | Peak vs Peak | `60/60` | `60/60` | 60 | 0 | 0 | 0 | `1.000e+00` | -- | `0/0/3` | `1.000e+00` |
| `final_mt3-q9b-grpo-new-facts_vs_mt3-q9b-grpo-old-hn` | Final | `60/60` | `60/60` | 60 | 0 | 0 | 0 | `1.000e+00` | `1.000e+00` | `0/0/3` | `1.000e+00` |
| `within_mt3-q9b-grpo-old-none_peak_vs_it0` | Within-Arm Peak | `41/60` | `16/60` | 16 | 25 | 0 | 19 | `5.960e-08` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q9b-grpo-old-none_final_vs_it0` | Within-Arm Final | `20/60` | `16/60` | 16 | 4 | 0 | 40 | `1.250e-01` | -- | `1/0/2` | `1.000e+00` |
| `within_mt3-q9b-grpo-old-hn_peak_vs_it0` | Within-Arm Peak | `60/60` | `18/60` | 18 | 42 | 0 | 0 | `4.547e-13` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q9b-grpo-old-hn_final_vs_it0` | Within-Arm Final | `60/60` | `18/60` | 18 | 42 | 0 | 0 | `4.547e-13` | -- | `3/0/0` | `2.500e-01` |
| `within_mt3-q9b-grpo-new-facts_peak_vs_it0` | Within-Arm Peak | `60/60` | `48/60` | 48 | 12 | 0 | 0 | `4.883e-04` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-q9b-grpo-new-facts_final_vs_it0` | Within-Arm Final | `60/60` | `48/60` | 48 | 12 | 0 | 0 | `4.883e-04` | -- | `2/0/1` | `5.000e-01` |
