# `MT3` Greedy Evaluation Determinism Probe (`watgpu` Job `9483`)

Blind-audited from raw `eval_episodes.jsonl` and `eval_summary.json` files on `watgpu` (`runs_rl/stage4_eval_probes/mt3_det_*`): **`0` summary mismatches** across all `4` runs. Base `Gemma-4-E4B-it` (`4ecc2ba63bca`), `MT3` (`60` ep), `env_mode = facts`, `temp = 0.0`, `enable_thinking = false`, `vLLM 0.34.0`, SLURM elapsed **`00:19:09` (`0.32` L40S GPU-hours)** on `gpu-8-vm`.

## 1. Per-Run Totals

| Run | vLLM `--seed` | `workers` | Solved (`/60`) | `reach / push / pick-place` | Mean Steps | Mean Return | Wall (s) |
|---|---|---:|---:|---|---:|---:|---:|
| `mt3_det_seq_1` | `0` | `1` | `35` (`58.3%`) | `20 / 5 / 10` | `16.00` | `0.7384` | `308.3` |
| `mt3_det_seq_2` | `0` | `1` | `35` (`58.3%`) | `20 / 5 / 10` | `16.12` | `0.7368` | `305.8` |
| `mt3_det_conc_1` | none | `18` | `36` (`60.0%`) | `20 / 5 / 11` | `15.73` | `0.7571` | `113.0` |
| `mt3_det_conc_2` | none | `18` | `35` (`58.3%`) | `20 / 5 / 10` | `16.13` | `0.7367` | `104.9` |

## 2. Pairwise Episode-Level Agreement (`n = 60`)

| Pair | Discordant Success (`A/B`) | `(succ, steps)` Match | `|Δret| < 1e-4` | Differing Episodes |
|---|---:|---:|---:|---|
| `seq_1` vs `seq_2` (`workers=1`, `--seed 0`) | **`2` (`1/1`)** | `57/60` | `52/60` | `pick-place` `413, 421`; `push` `404` |
| `conc_1` vs `conc_2` (`workers=18`, no seed) | **`1` (`1/0`)** | `57/60` | `50/60` | `pick-place` `406, 413`; `push` `404` |
| `seq_1` vs `conc_1` | `3` (`1/2`) | `56/60` | `49/60` | `pick-place` `406, 415, 416, 421` |
| `seq_1` vs `conc_2` | `4` (`2/2`) | `55/60` | `50/60` | `pick-place` `413, 415, 416, 421`; `push` `404` |

## 3. Diagnostic Verdict

Concurrent batching is **not** the sole source of greedy RL eval non-determinism: even with `workers=1` and `--seed 0`, `2/60` binary outcomes (`pick-place` seeds `413` and `421`) and `8/60` episode returns still vary between back-to-back runs on the same vLLM instance (`vLLM 0.34.0`, `Gemma-4-E4B-it`), comparable to the `1/60` binary (`10/60` return) drift under `workers=18`. All flips concentrate on borderline `pick-place` and `push` episodes (`reach` is `20/20` identically). Residual drift therefore reflects low-level inference or physics-step sensitivity rather than concurrent request batching alone; multi-repeat evaluation (`M1`/`9481`) bounds it at `<= 2/60` (`<= 3/160` on `Clean LLF-8`) per back-to-back pair, vs. `12/60` across separate RL launches (`shaped` vs. `binary` `it0`).
