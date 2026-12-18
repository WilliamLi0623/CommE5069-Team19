# Clean LLF-8 Online Episodic GRPO (Old Env vs. New Env facts)

Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `runs_rl` (`audit_mismatch_count = 0`).

## 1. Overall Arm Summary

| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llf8-e4b-grpo-old-none` | `none` / `shaped` | `39/160` (`24.4%`) | `it6: 48/160` (`30.0%`) | `it8: 44/160` (`27.5%`) | `+5` (`+3.1 pp`) | `27.1%` | `0` | `179.22M` | `140` / `39` / `53` (of `256`) |
| `llf8-e4b-grpo-old-hn` | `hn` / `shaped` | `45/160` (`28.1%`) | `it3: 52/160` (`32.5%`) | `it8: 51/160` (`31.9%`) | `+6` (`+3.8 pp`) | `31.3%` | `0` | `209.86M` | `120` / `37` / `69` (of `256`) |
| `llf8-e4b-grpo-new-facts` | `facts` / `shaped` | `45/160` (`28.1%`) | `it7: 116/160` (`72.5%`) | `it8: 112/160` (`70.0%`) | `+67` (`+41.9 pp`) | `55.9%` | `0` | `224.86M` | `80` / `108` / `68` (of `256`) |
| `llf8-e4b-grpo-sft2rl-none` | `none` / `shaped` | `105/160` (`65.6%`) | `it7: 129/160` (`80.6%`) | `it8: 123/160` (`76.9%`) | `+18` (`+11.2 pp`) | `74.9%` | `0` | `83.76M` | `63` / `111` / `210` (of `384`) |

## 2. Checkpoint Trajectories

- **`llf8-e4b-grpo-old-none`**: it0:39/160 -> it1:41/160 -> it2:39/160 -> it3:40/160 -> it4:45/160 -> it5:45/160 -> it6:48/160 -> it7:45/160 -> it8:44/160
- **`llf8-e4b-grpo-old-hn`**: it0:45/160 -> it1:47/160 -> it2:50/160 -> it3:52/160 -> it4:46/160 -> it5:51/160 -> it6:52/160 -> it7:52/160 -> it8:51/160
- **`llf8-e4b-grpo-new-facts`**: it0:45/160 -> it1:57/160 -> it2:64/160 -> it3:69/160 -> it4:84/160 -> it5:101/160 -> it6:113/160 -> it7:116/160 -> it8:112/160
- **`llf8-e4b-grpo-sft2rl-none`**: it0:105/160 -> it1:104/160 -> it2:110/160 -> it3:115/160 -> it4:126/160 -> it5:126/160 -> it6:126/160 -> it7:129/160 -> it8:123/160

## 3. Exact Paired McNemar & Task Sign-Flip Tests

| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it0_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-none` | Iter 0 | `45/160` | `39/160` | 26 | 19 | 13 | 102 | `3.771e-01` | -- | `2/1/5` | `7.500e-01` |
| `refpeak_it7_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-none` | Matched Peak (it7) | `116/160` | `45/160` | 45 | 71 | 0 | 44 | `8.470e-22` | -- | `5/0/3` | `6.250e-02` |
| `peak_llf8-e4b-grpo-new-facts_it7_vs_llf8-e4b-grpo-old-none_it6` | Peak vs Peak | `116/160` | `48/160` | 48 | 68 | 0 | 44 | `6.776e-21` | -- | `5/0/3` | `6.250e-02` |
| `final_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-none` | Final | `112/160` | `44/160` | 41 | 71 | 3 | 45 | `7.157e-18` | `2.147e-17` | `5/0/3` | `6.250e-02` |
| `it0_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-hn` | Iter 0 | `45/160` | `45/160` | 26 | 19 | 19 | 96 | `1.000e+00` | -- | `1/3/4` | `1.000e+00` |
| `refpeak_it7_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-hn` | Matched Peak (it7) | `116/160` | `52/160` | 51 | 65 | 1 | 43 | `1.816e-18` | -- | `5/0/3` | `6.250e-02` |
| `peak_llf8-e4b-grpo-new-facts_it7_vs_llf8-e4b-grpo-old-hn_it3` | Peak vs Peak | `116/160` | `52/160` | 52 | 64 | 0 | 44 | `1.084e-19` | -- | `5/0/3` | `6.250e-02` |
| `final_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-old-hn` | Final | `112/160` | `51/160` | 50 | 62 | 1 | 47 | `1.388e-17` | `2.776e-17` | `5/0/3` | `6.250e-02` |
| `it0_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-sft2rl-none` | Iter 0 | `45/160` | `105/160` | 40 | 5 | 65 | 50 | `2.215e-14` | -- | `0/6/2` | `3.125e-02` |
| `refpeak_it7_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-sft2rl-none` | Matched Peak (it7) | `116/160` | `129/160` | 114 | 2 | 15 | 29 | `2.350e-03` | -- | `1/3/4` | `3.750e-01` |
| `peak_llf8-e4b-grpo-new-facts_it7_vs_llf8-e4b-grpo-sft2rl-none_it7` | Peak vs Peak | `116/160` | `129/160` | 114 | 2 | 15 | 29 | `2.350e-03` | -- | `1/3/4` | `3.750e-01` |
| `final_llf8-e4b-grpo-new-facts_vs_llf8-e4b-grpo-sft2rl-none` | Final | `112/160` | `123/160` | 107 | 5 | 16 | 32 | `2.660e-02` | `2.660e-02` | `1/3/4` | `5.000e-01` |
| `within_llf8-e4b-grpo-old-none_peak_vs_it0` | Within-Arm Peak | `48/160` | `39/160` | 36 | 12 | 3 | 109 | `3.516e-02` | -- | `2/0/6` | `5.000e-01` |
| `within_llf8-e4b-grpo-old-none_final_vs_it0` | Within-Arm Final | `44/160` | `39/160` | 32 | 12 | 7 | 109 | `3.593e-01` | -- | `2/1/5` | `7.500e-01` |
| `within_llf8-e4b-grpo-old-hn_peak_vs_it0` | Within-Arm Peak | `52/160` | `45/160` | 43 | 9 | 2 | 106 | `6.543e-02` | -- | `2/0/6` | `5.000e-01` |
| `within_llf8-e4b-grpo-old-hn_final_vs_it0` | Within-Arm Final | `51/160` | `45/160` | 40 | 11 | 5 | 104 | `2.101e-01` | -- | `3/0/5` | `2.500e-01` |
| `within_llf8-e4b-grpo-new-facts_peak_vs_it0` | Within-Arm Peak | `116/160` | `45/160` | 42 | 74 | 3 | 41 | `1.008e-18` | -- | `5/0/3` | `6.250e-02` |
| `within_llf8-e4b-grpo-new-facts_final_vs_it0` | Within-Arm Final | `112/160` | `45/160` | 44 | 68 | 1 | 47 | `2.372e-19` | -- | `5/0/3` | `6.250e-02` |
| `within_llf8-e4b-grpo-sft2rl-none_peak_vs_it0` | Within-Arm Peak | `129/160` | `105/160` | 104 | 25 | 1 | 30 | `8.047e-07` | -- | `4/0/4` | `1.250e-01` |
| `within_llf8-e4b-grpo-sft2rl-none_final_vs_it0` | Within-Arm Final | `123/160` | `105/160` | 100 | 23 | 5 | 32 | `9.122e-04` | -- | `4/1/3` | `2.500e-01` |
