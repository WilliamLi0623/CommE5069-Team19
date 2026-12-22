# Gen-0 vs Gen-1 Independent Replication on 20 Fresh Layouts (Jobs 9531 & 9532)

Independent replication of the 27-task Use 1 comparison on the disjoint `Gen-4` 20-layout pool (`seeds = [1, 2, 6, 8, 9, 11, 12, 14, 16, 18, 19, 20, 21, 25, 26, 28, 29, 30, 31, 32]`; 540 paired episodes/model, `facts` level, `temp=0.0`, `enable_thinking=False`, `max_tokens=256`). All `2,160` raw `summary.json` files verified `finished_normally=True` with **`0` TSV mismatches**.

## Compute Accounting

- Job `9531` (`tlf-mt-gen0-fresh-9b`, `gpu-1-vm`): `COMPLETED`, `01:33:25` (`1.56` GPU-h), `rc=0`, `540/540` episodes, `0` TSV mismatches.
- Job `9532` (`tlf-mt-gen0-fresh-27b`, `gpu-1-vm`): finished 27/27 tasks `rc=0` before epilog `TIMEOUT` at `02:30:08` (`2.50` GPU-h), `540/540` episodes, `0` TSV mismatches.
- Total new GPU-hours: **`4.06` GPU-h**.
- Paired against existing `Gen-1` runs on the exact same 27 tasks and 20 seeds: `runs_followups/qwen3.5-9b-gen1-fresh` (`0` TSV mismatches) and `runs_gen4_large/qwen3.8-27b-gen1-fresh` (`0` TSV mismatches).

## Summary Table (540 Paired Episodes/Model)

| Model | `Gen-0` | `Gen-1` | Diff (pp) | Newcombe 95% CI | Cluster Boot CI | Cohen's `h` | Disc. (G1/G0) | Tasks (+/-/=) | T1 (Holm `m=2`) | T2 (Holm `m=2`) | T3 | Task Rule | Layout Rule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Qwen3.5-9B` | 197 | 218 | +21 (+3.89) | [-0.80, +8.55] | [-8.89, +15.93] | +0.0800 | 94/73 | 16/11/0 | 0.58043 (0.58043) | 0.008423 (0.008423) | 0.1214 | **Not established** | **No difference shown** |
| `Qwen3.8-27B-FP8` | 232 | 325 | +93 (+17.22) | [+12.44, +21.87] | [+6.67, +27.59] | +0.3463 | 139/46 | 18/5/4 | 0.004605 (0.00921) | 1.907e-06 (3.815e-06) | 4.702e-12 | **Established** | **Established** |

## Efficiency, Invalid Replies, and Sibling-Drop Sensitivity

| Model | Invalid (G0/G1) | Total Tok (G0/G1) | Mean Steps (G0/G1) | Drop 5 Stem Sibs (22 tasks) | Drop All 7 Sibs (20 tasks) |
|---|---:|---:|---:|---|---|
| `Qwen3.5-9B` | 0/0 | 50.29M / 52.08M | 21.89 / 20.83 | 159 -> 161 (+2, T1=0.97654, T2=0.9064, T3=0.9307) | 135 -> 136 (+1, T1=1, T2=1, T3=1) |
| `Qwen3.8-27B-FP8` | 0/4 | 47.71M / 35.66M | 21.08 / 16.48 | 169 -> 244 (+75, T1=0.010307, T2=3.815e-06, T3=7.706e-10) | 141 -> 205 (+64, T1=0.025818, T2=1.526e-05, T3=6.019e-08) |

Key findings:
- **`Qwen3.8-27B-FP8` independently replicates** its sole task-level Use 1 claim on 20 completely fresh layouts (`232 -> 325/540`, `+93`, T1 `0.00460`, Holm `0.00921`, T2 `1.91e-6`, Holm `3.81e-6`, T3 `4.70e-12`), cutting tokens by `25.3%` (`47.71M -> 35.66M`). Dropping the 5 stem siblings (`+75`, T1 `0.0103`) or all 7 siblings (`+64`, T1 `0.0258`) preserves `T1, T2, T3 < 0.05`.
- **`Qwen3.5-9B` fails to establish a difference** under both the task-level rule (T1 `0.580`) and the layout-level rule (T3 `0.121`), with essentially zero gain outside siblings (`159 -> 161` on 22 tasks, `135 -> 136` on 20 tasks). The `window-close` reversal reproduces identically (`19 -> 0`, `-19`).

## Per-Task Breakdown (27 Tasks, Solved of 20)

| Task | Sibling | `9B` G0 -> G1 (diff) | `27B` G0 -> G1 (diff) |
|---|---|---:|---:|
| `bin-picking` | - | 1 -> 0 (-1) | 13 -> 13 (+0) |
| `button-press` | sib7 | 12 -> 11 (-1) | 13 -> 19 (+6) |
| `button-press-topdown-wall` | stem5 | 1 -> 9 (+8) | 16 -> 20 (+4) |
| `button-press-wall` | sib7 | 12 -> 14 (+2) | 15 -> 20 (+5) |
| `coffee-button` | - | 15 -> 17 (+2) | 16 -> 15 (-1) |
| `coffee-push` | - | 7 -> 6 (-1) | 2 -> 10 (+8) |
| `door-close` | stem5 | 10 -> 18 (+8) | 5 -> 19 (+14) |
| `door-lock` | stem5 | 10 -> 7 (-3) | 2 -> 7 (+5) |
| `faucet-close` | - | 2 -> 0 (-2) | 0 -> 7 (+7) |
| `faucet-open` | - | 6 -> 7 (+1) | 9 -> 11 (+2) |
| `handle-press` | - | 4 -> 7 (+3) | 6 -> 17 (+11) |
| `handle-press-side` | - | 3 -> 9 (+6) | 16 -> 20 (+4) |
| `handle-pull` | - | 2 -> 1 (-1) | 0 -> 12 (+12) |
| `handle-pull-side` | - | 2 -> 3 (+1) | 3 -> 1 (-2) |
| `peg-insert-side` | - | 11 -> 4 (-7) | 0 -> 0 (+0) |
| `pick-out-of-hole` | - | 2 -> 6 (+4) | 0 -> 0 (+0) |
| `plate-slide` | - | 19 -> 5 (-14) | 9 -> 10 (+1) |
| `plate-slide-back` | - | 8 -> 9 (+1) | 0 -> 12 (+12) |
| `plate-slide-back-side` | - | 0 -> 14 (+14) | 9 -> 0 (-9) |
| `plate-slide-side` | - | 7 -> 16 (+9) | 16 -> 20 (+4) |
| `push-back` | stem5 | 0 -> 7 (+7) | 20 -> 15 (-5) |
| `reach-wall` | stem5 | 17 -> 16 (-1) | 20 -> 20 (+0) |
| `shelf-place` | - | 4 -> 6 (+2) | 11 -> 6 (-5) |
| `sweep` | - | 10 -> 11 (+1) | 9 -> 11 (+2) |
| `sweep-into` | - | 11 -> 7 (-4) | 15 -> 17 (+2) |
| `window-close` | - | 19 -> 0 (-19) | 0 -> 4 (+4) |
| `window-open` | - | 2 -> 8 (+6) | 7 -> 19 (+12) |
