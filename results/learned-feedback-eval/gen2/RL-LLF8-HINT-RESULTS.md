# Clean LLF-8 `hint`-Only Online GRPO Ablation (SLURM Job `9484`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-8-vm`, L40S), `04:07:58` (`4.13` GPU-hours), `COMPLETED 0:0` (`2026-12-19T09:43:04Z` -> `13:51:01Z`)
- **Run directory:** `runs_rl/llf8-e4b-grpo-new-hint/` (`env_mode=hint`, `reward_mode=shaped`, `feedback_program_sha=5356fb6a3d51`, matching `llf8-e4b-grpo-new-facts`)
- **Audit integrity:** `0` summary mismatches across `iter_00..08` (`eval_episodes.jsonl` vs `eval_summary.json`), `0` invalid replies across `1,440` eval episodes and `1,536` train rollout episodes
- **Optimization health:** `255` optimizer steps, `kl_mean=0.01546`, `kl_max=0.37414`, `gnorm_max=4.424`; `168–192/192` active episodes per iteration (`active_groups` across `256` train groups: `156` all-`0/6`, `46` mixed, `54` all-`6/6`)

## 1. Checkpoint Trajectory (`it0..8`, greedy, `160` eval episodes/iter)

| Arm | `it0..8` (`/160`) | `it0` | Peak / `it8` | AUC (`it1..8`) | Steps (`0 -> 8`) | Tokens |
|---|---|---:|---:|---:|---:|---:|
| `none` (sh.) | `39 -> 41 -> 39 -> 40 -> 45 -> 45 -> 48 -> 45 -> 44` | `39 (24.4%)` | `48 (it6) / 44 (27.5%)` | `27.1%` | `23.9 -> 22.9` | `179.2M` |
| **`hint` (sh.)** | **`44 -> 43 -> 45 -> 44 -> 44 -> 45 -> 44 -> 45 -> 44`** | **`44 (27.5%)`** | **`45 (it2) / 44 (27.5%)`** | **`27.7%`** | **`23.3 -> 23.1`** | **`200.8M`** |
| `hn` (sh.) | `45 -> 47 -> 50 -> 52 -> 46 -> 51 -> 52 -> 52 -> 51` | `45 (28.1%)` | `52 (it3) / 51 (31.9%)` | `31.3%` | `23.1 -> 22.4` | `209.9M` |
| `facts` (sh.) | `45 -> 57 -> 64 -> 69 -> 84 -> 101 -> 113 -> 116 -> 112` | `45 (28.1%)` | `116 (it7) / 112 (70.0%)` | `55.9%` | `23.6 -> 13.0` | `224.9M` |
| `SFT->RL` (`none`) | `105 -> 104 -> 110 -> 115 -> 126 -> 126 -> 126 -> 129 -> 123` | `105 (65.6%)` | `129 (it7) / 123 (76.9%)` | `74.9%` | `14.6 -> 11.2` | `83.8M` |

Per-task `hint` (`it0 -> it8`, `/20`): `reach 20->20`, `push 8->5`, `pick-place 0->0`, `button-press-wall 7->9`, `bin-picking 0->0`, `hand-insert 1->1`, `faucet-open 8->9`, `assembly 0->0`.

## 2. Paired Exact Contrasts

| Contrast | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Exact McNemar `p` | Cohen's `h` |
|---|---:|---:|---:|---:|---:|
| `hint it0` vs `facts it0` (`n=160`) | `44` vs `45` | `-0.6 [-7.4, +6.2]` | `15/16` | `1.0` | `-0.014` |
| `hint it0` vs `hn it0` (`n=160`) | `44` vs `45` | `-0.6 [-6.5, +5.3]` | `11/12` | `1.0` | `-0.014` |
| `hint it0` vs `none it0` (`n=160`) | `44` vs `39` | `+3.1 [-2.2, +8.5]` | `12/7` | `0.3593` | `+0.071` |
| `hint it8` vs `hint it0` (`n=160`) | `44` vs `44` | `+0.0 [-3.6, +3.6]` | `4/4` | `1.0` | `0.000` |
| `facts it8` vs `hint it8` (`n=160`) | `112` vs `44` | `+42.5 [+34.2, +49.7]` | `69/1` | `1.203e-19` | `+0.878` |
| `hint it8` vs `hn it8` (`n=160`) | `44` vs `51` | `-4.4 [-8.5, -0.3]` | `2/9` | `0.0654` | `-0.096` |
| `hint it8` vs `none it8` (`n=160`) | `44` vs `44` | `+0.0 [-4.3, +4.3]` | `6/6` | `1.0` | `0.000` |
| `sft2rl it8` vs `hint it8` (`n=160`) | `123` vs `44` | `+49.4` | `81/2` | `7.211e-22` | N/A |
| `hint it8` vs `it0` (disjoint `n=72`) | `19` vs `18` | `+1.4 [-3.8, +6.6]` | `2/1` | `1.0` | `+0.032` |
| `facts it8` vs `hint it8` (disjoint `n=72`) | `53` vs `19` | `+47.2 [+34.6, +57.2]` | `34/0` | `1.164e-10` | `+0.984` |

Holm `m=3` on `Clean LLF-8` `facts it8` vs `{hint, none, hn}`: `3.61e-19` (`hint`), `1.43e-17` (`none`), `1.43e-17` (`hn`).

## 3. Takeaway

A static task hint (without per-step `facts`) ties both `facts` and `hn` at `it0` (`44` vs `45/160`) and stays completely flat across 8 GRPO iterations (`44 -> 44/160`, disjoint `18 -> 19/72`), confirming that per-step dynamic `facts`, not the static task hint, drive the `Clean LLF-8` online RL gain (`112` vs `44/160`, `69/1`, `p=1.20e-19`).
