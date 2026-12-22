# `Clean LLF-8` Information-Matched GRPO Control `B1` (`hn_prog`, SLURM Job `9528`)

- **Cluster / GPU / Wall time:** `watgpu` (`gpu-1-vm`, L40S), `04:54:39` (**`4.91` GPU-hours**), `COMPLETED 0:0` (`2026-12-22T10:08:49Z`)
- **Design:** Seed `42` matched to `Clean LLF-8` GRPO (`Gemma-4-E4B-it`, LoRA `r=16, alpha=32, lr=3e-5, kl=0.02, clip=0.2, 8 iters, G=6, 4 train seeds/task = 192 ep/iter`, `feedback_program_sha=5356fb6a3d51`). Appends the program's static `t=0` instruction, stage plan, and algebraic contact waypoint formula (`push`/`button-press-wall`/`faucet-open`) to per-step LLF-Bench hindsight critiques `('r', 'hp', 'hn')`, with ZERO per-step program `facts` and runtime `assert_no_action_leak` verification.
- **Audit integrity:** `TOTAL_SUMMARY_MISMATCHES: 0`, `0/0` invalid replies across `1,440` eval + `1,536` rollout episodes; exact `n=72` layout-disjoint match (`== facts_disj: True`).

## 1. Seed-42 2x2 Causal Factorization (`it0..8`, greedy, `160` eval episodes/iter)

| Arm | `it0..8` (`/160`) | Peak / `it8` | AUC (`it1..8`) | Steps (`0 -> 8`) | Tokens | Disjoint (`n=72`) | GPU-h |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` (sh.) | `39 -> 41 -> 39 -> 40 -> 45 -> 45 -> 48 -> 45 -> 44` | `48 (it6) / 44` | `27.1%` | `23.9 -> 22.9` | `179.2M` | `17 -> 20 (27.8%)` | `4.77` |
| `hint` (sh.) | `44 -> 43 -> 45 -> 44 -> 44 -> 45 -> 44 -> 45 -> 44` | `45 (it2) / 44` | `27.7%` | `23.3 -> 23.1` | `200.8M` | `18 -> 19 (26.4%)` | `4.13` |
| `hn` (sh.) | `45 -> 47 -> 50 -> 52 -> 46 -> 51 -> 52 -> 52 -> 51` | `52 (it3) / 51` | `31.3%` | `23.1 -> 22.4` | `209.9M` | `21 -> 22 (30.6%)` | `5.30` |
| **`hn_prog` (`B1`)** | **`52 -> 43 -> 58 -> 77 -> 88 -> 105 -> 97 -> 99 -> 99`** | **`105 (it5) / 99`** | **`52.0%`** | **`22.7 -> 15.5`** | **`180.0M`** | **`26 -> 45 (62.5%)`** | **`4.91`** |
| `facts` (sh.) | `45 -> 57 -> 64 -> 69 -> 84 -> 101 -> 113 -> 116 -> 112` | `116 (it7) / 112` | `55.9%` | `23.6 -> 13.0` | `224.9M` | `18 -> 53 (73.6%)` | `5.65` |
| `SFT->RL` (`none`) | `105 -> 104 -> 110 -> 115 -> 126 -> 126 -> 126 -> 129 -> 123` | `129 (it7) / 123` | `74.9%` | `14.6 -> 11.2` | `83.8M` | `26 -> 31/40 (77.5%)` | `3.38` |

## 2. Exact Paired McNemar Contrasts

| Contrast | Subset | Solved (`A` vs `B`) | Diff (pp, Newcombe 95% CI) | Disc. (`+/-`) | Exact `p` | Cohen's `h` |
|---|---|---:|---:|---:|---:|---:|
| `hn_prog it8 vs it0` | All `160` | `99` vs `52` | `+47` (`+29.4 [+20.8,+37.1]`) | `53/6` | `1.75e-10` | `+0.597` |
| `hn_prog vs hn` | All `160` | `99` vs `51` | `+48` (`+30.0 [+21.8,+37.4]`) | `52/4` | `1.10e-11` | `+0.611` |
| `hn_prog vs hint` | All `160` | `99` vs `44` | `+55` (`+34.4 [+26.5,+41.5]`) | `56/1` | `8.05e-16` | `+0.707` |
| `hn_prog vs none` | All `160` | `99` vs `44` | `+55` (`+34.4 [+26.1,+41.8]`) | `58/3` | `3.29e-14` | `+0.707` |
| **`facts vs hn_prog`** | **All `160`** | **`112` vs `99`** | **`+13` (`+8.1 [+1.9,+14.3]`)** | **`20/7`** | **`0.01916`** | **`+0.172`** |
| `sft2rl vs hn_prog` | All `160` | `123` vs `99` | `+24` (`+15.0 [+8.2,+21.7]`) | `29/5` | `3.86e-5` | `+0.328` |
| `hn_prog it8 vs it0` | Disjoint `72` | `45` vs `26` | `+19` (`+26.4 [+13.2,+38.1]`) | `23/4` | `3.11e-4` | `+0.534` |
| `hn_prog vs hn` | Disjoint `72` | `45` vs `22` | `+23` (`+31.9 [+19.9,+42.3]`) | `24/1` | `1.55e-6` | `+0.652` |
| `hn_prog vs hint` | Disjoint `72` | `45` vs `19` | `+26` (`+36.1 [+24.3,+46.1]`) | `26/0` | `2.98e-8` | `+0.744` |
| **`facts vs hn_prog`** | **Disjoint `72`** | **`53` vs `45`** | **`+8` (`+11.1 [+2.9,+19.3]`)** | **`9/1`** | **`0.02148`** | **`+0.239`** |

## 3. Per-Task Breakdown (`it0 -> it8`, `/20`)

| Task | `facts` | **`hn_prog` (`B1`)** | `hn` | `hint` |
|---|---:|---:|---:|---:|
| `reach` | `20 -> 20` | `20 -> 20` | `20 -> 20` | `20 -> 20` |
| `push` | `4 -> 19` | `7 -> 19` | `6 -> 8` | `8 -> 5` |
| `pick-place` | `7 -> 17` | `7 -> 19` | `0 -> 0` | `0 -> 0` |
| `button-press-wall` | `4 -> 20` | `8 -> 20` | `8 -> 8` | `7 -> 9` |
| `faucet-open` | `7 -> 16` | `5 -> 20` | `7 -> 10` | `8 -> 9` |
| **`hand-insert`** | **`3 -> 20`** | **`5 -> 1`** | `4 -> 5` | `1 -> 1` |
| `bin-picking` | `0 -> 0` | `0 -> 0` | `0 -> 0` | `0 -> 0` |
| `assembly` | `0 -> 0` | `0 -> 0` | `0 -> 0` | `0 -> 0` |

## 4. Takeaway

Neither static program instructions alone (`hint`: `44 -> 44/160`) nor native hindsight critiques alone (`hn`: `45 -> 51/160`) learn within eight GRPO iterations. Pairing static program structure with per-step hindsight critiques (`hn_prog`, `B1`) captures **`+48/61` (`79%`)** of the Seed-42 `facts - hn` margin (`52 -> 99/160`, peak `105`, `p=1.10e-11`, `180.0M` vs `224.9M` tokens). Per-step dynamic `facts` add a genuine but narrower **`+13/160` (`p=0.0192`, disjoint `53 vs 45/72`, `p=0.0215`)**, concentrated on the multi-stage insertion task `hand-insert` (`20 vs 1/20`), while `hn_prog` matches or exceeds `facts` on the other five solvable tasks (`98/100` vs `92/100`).
