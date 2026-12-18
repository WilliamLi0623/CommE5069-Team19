# RL Wave custom

Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `c:\Users\William Li\Desktop\LLF-Feedback-Project\cluster-runs\colab2_mt3_binrew\runs_rl` (`audit_mismatch_count = 0`).

## 1. Overall Arm Summary

| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mt3-e4b-grpo-new-facts-binrew` | `facts` / `binary` | `33/60` (`55.0%`) | `it7: 60/60` (`100.0%`) | `it8: 58/60` (`96.7%`) | `+25` (`+41.7 pp`) | `88.5%` | `0` | `48.42M` | `0` / `55` / `82` (of `144`) |

## 2. Checkpoint Trajectories

- **`mt3-e4b-grpo-new-facts-binrew`**: it0:33/60 -> it1:38/60 -> it2:47/60 -> it3:53/60 -> it4:54/60 -> it5:59/60 -> it6:56/60 -> it7:60/60 -> it8:58/60

## 3. Exact Paired McNemar & Task Sign-Flip Tests

| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `within_mt3-e4b-grpo-new-facts-binrew_peak_vs_it0` | Within-Arm Peak | `60/60` | `33/60` | 33 | 27 | 0 | 0 | `1.490e-08` | -- | `2/0/1` | `5.000e-01` |
| `within_mt3-e4b-grpo-new-facts-binrew_final_vs_it0` | Within-Arm Final | `58/60` | `33/60` | 32 | 26 | 1 | 1 | `4.172e-07` | -- | `2/0/1` | `5.000e-01` |
