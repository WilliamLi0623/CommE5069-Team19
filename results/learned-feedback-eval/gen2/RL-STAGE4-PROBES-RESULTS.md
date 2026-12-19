# Stage-4 RL Evaluation Probes (`watgpu` Job `9481`)

Blind-audited directly from raw `eval_episodes.jsonl` and `eval_summary.json` files on `watgpu` (`/u701/x366li/llf/team-learned-feedback/runs_rl/stage4_eval_probes/`): **`0` summary mismatches** across all `7` probes (`finished_normally = true`, exact match on `n_episodes`, `success_count`, `total_invalid_replies`, `total_prompt_tokens`, `total_completion_tokens`, `mean_steps`, `mean_episode_return`, and every `pair_outcomes` entry). SLURM elapsed: **`00:46:35` (`0.78` L40S GPU-hours)** on `gpu-8-vm`.

## 1. Per-Probe Audited Totals

| Probe | Suite | `env_mode` | `prog_sha` | Solved | Rate | Invalid | Total Tokens | Wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `llf8-e4b-facts_textremoved` | `Clean LLF-8` | `none` | `null` | `40/160` | `25.0%` | `0` | `9,599,338` | `360.18` |
| `mt3-e4b-facts_textremoved` | `MT3` | `none` | `null` | `25/60` | `41.7%` | `0` | `4,101,979` | `136.12` |
| `mt3-e4b-facts-binrew_textremoved` | `MT3` | `none` | `null` | `28/60` | `46.7%` | `0` | `3,826,321` | `127.96` |
| `mt3-q9b-facts_textremoved` | `MT3` | `none` | `null` | `21/60` | `35.0%` | `101` | `4,445,720` | `168.05` |
| `llf8-e4b-facts_rep1` | `Clean LLF-8` | `facts` | `5356fb6a3d51` | `113/160` | `70.6%` | `0` | `7,737,661` | `211.16` |
| `llf8-e4b-facts_rep2` | `Clean LLF-8` | `facts` | `5356fb6a3d51` | `112/160` | `70.0%` | `0` | `7,937,583` | `223.63` |
| `llf8-e4b-sft2rl_rep1` | `Clean LLF-8` | `none` | `null` | `122/160` | `76.3%` | `0` | `3,141,588` | `184.35` |

## 2. Text-Removed Probes (`facts`-Trained `it8` Checkpoint Evaluated Under `--env-mode none`)

| Comparison | `n` | With `facts` | Text Removed | `diff` | `only_facts / only_tr` | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `llf8-e4b-facts` (all) | `160` | `112` | `40` | `+72` | `72 / 0` | `4.235e-22` |
| `llf8-e4b-facts` (layout-disjoint) | `72` | `53` | `18` | `+35` | `35 / 0` | `5.821e-11` |
| `mt3-e4b-facts` (all) | `60` | `53` | `25` | `+28` | `28 / 0` | `7.451e-09` |
| `mt3-e4b-facts` (layout-disjoint) | `15` | `13` | `8` | `+5` | `5 / 0` | `0.0625` |
| `mt3-e4b-facts-binrew` (all) | `60` | `60` | `28` | `+32` | `32 / 0` | `4.657e-10` |
| `mt3-e4b-facts-binrew` (layout-disjoint) | `15` | `15` | `7` | `+8` | `8 / 0` | `7.812e-03` |
| `mt3-q9b-facts` (all, `101` inv. in TR) | `60` | `60` | `21` | `+39` | `39 / 0` | `3.638e-12` |
| `mt3-q9b-facts` (layout-disjoint) | `15` | `15` | `5` | `+10` | `10 / 0` | `1.953e-03` |

Against the `none`-trained `it8` RL baselines: `llf8-e4b` text-removed `40` vs `44` (`6/10`, `p = 0.4545`); `mt3-e4b` `25` vs `26` (`2/3`, `p = 1.000`); `mt3-q9b` `21` vs `20` (`1/0`, `p = 1.000`). On every arm, `only_tr = 0`: stripping step-wise `facts` text drops solve rates back to the `none` baseline (`pick-place` drops `17->0`, `14->1`, `20->1`, `20->0`; `push` drops `19->3`, `19->4`, `20->8`, `20->1`; `hand-insert` `20->4`; `faucet-open` `16->4`; `button-press-wall` `20->9`). `reach` stays at ceiling (`20/20`, `19/20` binrew).

## 3. `Clean LLF-8` Repeat Greedy Evaluation Noise Floor

`eval_episodes.jsonl` omits per-turn strings (`turns=[]`), so repeat agreement is measured on `(success, steps, episode_return)`.

| Pair | `n` | Arm A | Arm B | `diff` | Discordant (`A/B`) | Exact McNemar `p` | `(succ, steps)` Match | `|Δret| < 1e-4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `facts` `orig` vs `rep1` | `160` | `112` | `113` | `-1` | `3` (`1/2`) | `1.000` | `148/160` | `126/160` |
| `facts` `orig` vs `rep2` | `160` | `112` | `112` | `0` | `2` (`1/1`) | `1.000` | `149/160` | `128/160` |
| `facts` `rep1` vs `rep2` | `160` | `113` | `112` | `+1` | `1` (`1/0`) | `1.000` | `150/160` | `131/160` |
| `sft2rl` `orig` vs `rep1` | `160` | `123` | `122` | `+1` | `3` (`2/1`) | `1.000` | `144/160` | `110/160` |
| `sft2rl` `orig` vs `facts` `orig` | `160` | `123` | `112` | `+11` | `21` (`16/5`) | `0.0266` | `63/160` | `1/160` |
| `sft2rl` `rep1` vs `facts` `rep1` | `160` | `122` | `113` | `+9` | `19` (`14/5`) | `0.0636` | `62/160` | `1/160` |
| `sft2rl` `rep1` vs `facts` `rep2` | `160` | `122` | `112` | `+10` | `20` (`15/5`) | `0.0414` | `62/160` | `1/160` |

Note: Maximum within-checkpoint pairwise discordance on `Clean LLF-8` is `3/160` (`|Δ| <= 1/160`), ~`20x` smaller than the `facts vs hn` RL gap (`+61/160`).
