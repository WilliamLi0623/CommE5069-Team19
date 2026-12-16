# Opus 5.5 Program-Free Teacher Distillation Results (Small-Model Family)

Pre-registered in [`FOLLOWUP-OPUS-TEACHER.md`](FOLLOWUP-OPUS-TEACHER.md) (`CODE_COMMIT = 08965bba54063b6d93d03878176a0650e78b7278`).

---

## Part 1: Pre-Read Checks (Committed Before Reading Outcomes)

All pre-read checks completed on 2026-12-16 UTC **without** inspecting any evaluated `success` flag or per-task outcome in `runs_opus_teacher/*-opus55-stay27`.

### 1.1 Slurm Job Accounting (`sacct`)

| Job | Slurm ID | Name | Node | State | ExitCode | Elapsed | Note |
|---|---|---|---|---|---|---:|---|
| `OD1` | `8794` | `tlf-ot-sft-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:06:34` | Scheduled on `gpu-8-vm` (plan targeted `gpu-1-vm`, same GPU/env/hash) |
| `OE1` | `8795` | `tlf-ot-eval-e4b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `00:48:39` | Scheduled on `gpu-8-vm` (plan targeted `gpu-1-vm`, same GPU/env/hash) |
| `OD2` | `8796` | `tlf-ot-sft-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `02:11:32` | As registered |
| `OE2` | `8797` | `tlf-ot-eval-q9b` | `gpu-8-vm` | `COMPLETED` | `0:0` | `01:02:37` | As registered |

Total observed GPU wall time: `05:09:22` (`5.16` GPU-hours, within the `6.92` GPU-hour reserved sum and `7.00` GPU-hour approved cap).

### 1.2 Post-Run Frozen Artifact Verification (`sha256` first 12)

| File | Expected | Observed post-run | Status |
|---|---|---|---|
| `run_vllm_meta.py` | `098bf0e319d6` | `098bf0e319d6` | Match |
| `distill_lora.py` | `6df90c22f550` | `6df90c22f550` | Match |
| `run_lora_train.sbatch` | `2deed15c9861` | `2deed15c9861` | Match |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` | `ba2e4daae4c8` | Match |
| `sft_matched/sft_matched_32tasks.jsonl` | `bb458a8de268` | `bb458a8de268` | Match |
| `sft_opus55/sft_opus55_32tasks.jsonl` | `470bb58f20b6` | `470bb58f20b6` | Match |

### 1.3 LoRA Training Pre-Read Verification (`sft_info.json`)

Both checkpoints trained on `sft_opus55/sft_opus55_32tasks.jsonl` (`544` train / `60` val conversations; `4,071` train / `477` val examples; `dropped_too_long = 0`; `enable_thinking = false`; `r = 16`, `alpha = 32`, `epochs = 2.0`, `lr = 1e-4`, `batch_size = 1`, `grad_accum = 16`, `optimizer_steps = 510`):

| Model | Checkpoint | LoRA modules | Trainable / Total params | `val_loss_before` | `val_loss_after` | `final_train_loss` | Train wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` | `ckpt/gemma-4-e4b-opus55-lora` | `258` | `34,881,536 / 7,975,982,368` | `0.581199` | `0.106664` | `0.021018` | `3,793.06` |
| `Qwen3.5-9B` | `ckpt/qwen3.5-9b-opus55-lora` | `176` | `36,962,304 / 9,446,776,048` | `0.352360` | `0.097799` | `0.016254` | `7,649.09` |

Both checkpoints strictly satisfy `val_loss_after < val_loss_before` with `0` training anomalies.

### 1.4 Blind Evaluation Precheck (`summarize_opus_teacher.py --family small --precheck`)

Passed with exit code `0` (`expect_commit = 08965bba54063b6d93d03878176a0650e78b7278`, `eval_style = multiturn_sft`, `feedback_level = none`, `feedback_program_sha = null`, `vLLM 0.34.0`, `enable_thinking = False`, `0` `<think>` replies):

```text
## Opus-teacher pre-read check passed (small; gemma-4-e4b, qwen3.5-9b; ob1, ob2, ob3)

- gemma-4-e4b ob1_old: 540 eps, 6921 steps, 0 invalid, 0 <think>, 9806598 tok
- gemma-4-e4b ob2_old: 540 eps, 10558 steps, 0 invalid, 0 <think>, 19436146 tok
- gemma-4-e4b ob3_old: 540 eps, 12691 steps, 0 invalid, 0 <think>, 27657684 tok
- gemma-4-e4b ob_new: 540 eps, 7504 steps, 0 invalid, 0 <think>, 10985470 tok
- qwen3.5-9b ob1_old: 540 eps, 6079 steps, 0 invalid, 0 <think>, 7820522 tok
- qwen3.5-9b ob2_old: 540 eps, 10383 steps, 0 invalid, 0 <think>, 19698284 tok
- qwen3.5-9b ob3_old: 540 eps, 12895 steps, 0 invalid, 0 <think>, 28231461 tok
- qwen3.5-9b ob_new: 540 eps, 7446 steps, 0 invalid, 0 <think>, 11003365 tok
```

All pre-read gates passed; proceeding to Part 2 unblinding and confirmatory analysis.
