# Gen-4 Large-Model Evaluation Results (`Qwen3.8-27B-FP8` & `Qwen4-35B-A3B-FP8`)

Pre-registered in [`GEN4-LARGE-MODELS.md`](GEN4-LARGE-MODELS.md) (`CODE_COMMIT = 05b889f59e5ef2b7b16429d2a7b60b90e29c2f92`).

---

## Part 1: Pre-Read Checks (Committed Before Reading Outcomes)

All pre-read checks completed on 2026-12-16 UTC **without** inspecting any evaluated `success` flag or per-task score in `runs_gen4_large/*`.

### 1.1 Slurm Job Accounting (`sacct`)

| Job | Slurm ID | Name | Node | State | ExitCode | Elapsed |
|---|---|---|---|---|---|---:|
| `L1` | `8798` | `tlf-g4l-27b-g1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:46:53` |
| `L2` | `8799` | `tlf-g4l-27b-g4` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:46:23` |
| `Q1a` | `8800` | `tlf-g4l-q4-g1-r1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:39:55` |
| `Q4a` | `8801` | `tlf-g4l-q4-g4-r1` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:38:13` |
| `Q1b` | `8802` | `tlf-g4l-q4-g1-r2` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:37:38` |
| `Q4b` | `8803` | `tlf-g4l-q4-g4-r2` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:38:43` |
| `Q1c` | `8804` | `tlf-g4l-q4-g1-r3` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:39:39` |
| `Q4c` | `8805` | `tlf-g4l-q4-g4-r3` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:37:35` |

All `8` jobs ran as registered on `gpu-8-vm` (`COMPLETED 0:0`), totaling **`13:27:19` (`13.46` GPU-hours `<= 16.00` approved cap)**.

### 1.2 Post-Run Frozen File Hashes (`sha256` first 12)

| File | Expected | Observed post-run | Status |
|---|---|---|---|
| `run_vllm_meta.py` | `098bf0e319d6` | `098bf0e319d6` | Match |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` | `ba2e4daae4c8` | Match |
| `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` | `0d4ce0543efb` | Match |
| `feedback_mw_gen1.py` | `5356fb6a3d51` | `5356fb6a3d51` | Match |
| `feedback_mw_gen4_e4b.py` | `8d003cfdb967` | `8d003cfdb967` | Match |
| `feedback_mw_gen4_q4.py` | `7bac159ab3a6` | `7bac159ab3a6` | Match |
| `mw_env.py` | `f7477fd3bf02` | `f7477fd3bf02` | Match |
| `fresh_layout_seeds.py` | `79f4e4216518` | `79f4e4216518` | Match |
| `mw_feedback/*.py` + `knowledge_mw/*.json` tree | `248deefa5ea5` | `248deefa5ea5` | Match |

### 1.3 Blind Evaluation Precheck (`summarize_gen4_large.py --precheck`)

Passed with exit code `0` (`expect_commit = 05b889f59e5ef2b7b16429d2a7b60b90e29c2f92`, `eval_style = team`, `feedback_level = facts`, `enable_thinking = False`, `0` `<think>` replies, `0.34.0` on `Qwen3.8-27B-FP8`, `0.35.0rc1.dev290` on all `6` `Qwen4-35B-A3B-FP8` arms, max invalid rate `88 / 9,184 = 0.96% <= 5%`):

```text
## Gen-4 large-model pre-read check passed (qwen3.8-27b, qwen4-35b)

- qwen3.8-27b gen1: 540 eps, 8899 steps, 4 invalid, 0 <think>, 35655979 tok
- qwen3.8-27b gen4: 540 eps, 8912 steps, 4 invalid, 0 <think>, 35570019 tok
- qwen4-35b gen1_r1: 540 eps, 9260 steps, 80 invalid, 0 <think>, 38201551 tok
- qwen4-35b gen1_r2: 540 eps, 9184 steps, 88 invalid, 0 <think>, 38139157 tok
- qwen4-35b gen1_r3: 540 eps, 9379 steps, 75 invalid, 0 <think>, 39299543 tok
- qwen4-35b gen4_r1: 540 eps, 9203 steps, 68 invalid, 0 <think>, 38471865 tok
- qwen4-35b gen4_r2: 540 eps, 9337 steps, 84 invalid, 0 <think>, 38939898 tok
- qwen4-35b gen4_r3: 540 eps, 9246 steps, 61 invalid, 0 <think>, 38383708 tok
```

All pre-read gates passed; proceeding to Part 2 unblinding and confirmatory analysis.
