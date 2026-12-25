# One Feedback Program, Three Uses: Action-Withholding Guidance, Distillation, and RL in Meta-World

Audits default LLF-Bench Meta-World feedback, isolates action-withholding guidance across three transfer channels, and separates static task structure from per-step text.

Final project repository for **CommE5069 Reinforcement Learning** (National Taiwan University, Fall 2026). Default [LLF-Bench](https://github.com/microsoft/LLF-Bench) Meta-World feedback states the target action vector on more than 99% of 26,405 audited steps (and 92.45% of 2,000 audited Gridworld steps). Holding one play-calibrated closed-loop controller (`feedback_mw.py`, reading no scripted expert at runtime) fixed across in-context guidance, distillation, and online RL, we find that most in-context and online RL gains trace to static stage and waypoint structure rather than per-step phrasing.

## Key results

All headline numbers match the finalized report (`report/main.tex`, `272.05` itemized GPU-hours, `0` mismatches in raw-log recomputation audits).

| Study | Setting | Key outcome |
| :--- | :--- | :--- |
| Leakage audit | Meta-World (`26,405` steps) / Gridworld (`2,000` steps) | Default feedback exposes target actions on `>99%` of Meta-World steps and directions on `92.45%` of Gridworld steps |
| Controller ablations | 50 tasks x 20 layouts (`14,000` ep, clean / noisy) | `CL_Full` `925/775` (`Gate-27` `537/428`, `NonGate-23` `388/347`) vs. `IterCode_4x` `895/553`, `OneShot_Universal` `744/492`, `OL_InternalSim` `790/514`, `CL_NoRecovery` `864/757` |
| Use 1: In-context `Gen-1` vs. `Gen-0` | 27 tasks outside revision (`540` pairs/model) | Task-level T1--T3 established only on `Qwen3.8-27B-FP8` (`236 -> 350`, T1 `p = 0.0011`; new `Gen-0` 20-layout replication `232 -> 325`, T1 `p = 0.0046`, `+64` w/o 7 siblings) |
| Use 1: Single-edit & sensitivity | `Qwen3.8-27B-FP8` / `Qwen3.5-9B` | Contact-point formula add-on alone reaches `324/540` (`+88`); reversing one sentence (`Gen-3`) flips `window-close` `19 -> 0 -> 19` on `9B`; `Gen-4` lifts `9B` `218 -> 252` (T2 Holm `p = 4.9e-4`) |
| Use 2: API-free distillation | 32 tasks / 640 demos, no test-time text | `Gemma-4-E4B-it` `399/540`, `Qwen3.5-9B` `433/540`, `Qwen3.8-27B-FP8` `464/540` at `0.16x`--`0.17x` eval tokens of untrained `Gen-1` readers; `0/60` on excluded `Excl-3` |
| Use 3: Online GRPO (`Clean LLF-8`) | `Gemma-4-E4B-it`, 3 seeds `{42, 102, 202}` (`/160`) | *facts* `107.3 +/- 6.4` (`67.1%`) vs. `hn_prog` `97.7 +/- 1.2` (`61.0%`, closes `81.8%` of gap) vs. *hn* `54.3 +/- 4.9` (`34.0%`) vs. *none* `49.7 +/- 5.1` (`31.0%`); seed-42 `static_only` `94/160`, `hint` `44/160`, `SFT -> RL` `123/160` |
| Use 3: Online GRPO (`MT3`) | Seed 42 (`/60`), `27,540` total RL eval ep | `E4B-it` `53/60` shaped / `60/60` binary; `Qwen3.5-9B` `60/60` (*facts* and *hn*); `Qwen3-14B` `47/60` (*facts*) |
| Second domain: Gridworld | `llf-gridworld-v0` (100 ep, separate program) | Revised *facts* reach `68/100` (`E4B-it`) and `74/100` (`Qwen3.5-9B`) vs. `46/100` and `53/100` for `Gen-0` |

- **Noisy margin caveat:** Outside `Gate-27`, `CL_Full` and `IterCode_4x` tie cleanly (`388` vs. `385/460`, T1 `p = 0.98`); `CL_Full` leads under noise (`+154` outside `Gate-27`, `+222` all-50), but self-play rollout noise (`sigma = 0.02`) matches the noisy test level whereas `IterCode_4x` calibrated on clean seeds `101--105`.
- **Distillation baselines:** Program students show no established task-level lead over `Claude Opus 5.5` students (`363, 366, 403/540`) or the 32-task scripted-expert baseline (`357, 390/540`), and adding unseen `Gen-1` *facts* at test time hurts (`399 -> 243`, `433 -> 336`).
- **RL text dependence:** Removing *facts* at test time returns every GRPO checkpoint to *none* (`0` gained episodes across all four tested arms).

Detailed archives and pre-specified pilots live in:

- **Main experimental wave archives:** [results/learned-feedback-eval/gen2/README.md](results/learned-feedback-eval/gen2/README.md) (includes `CPU-AUDITS-UNIFIED-RESULTS.md`, `GEN0-FRESH20-REPLICATION-RESULTS.md`, `RL-LLF8-HNPROG-MULTISEED-STATIC-RESULTS.md`, `GRIDWORLD-AUDIT-RESULTS.md`, and `OPRO-E2E-RESULTS.md`)
- **Cross-model sweep & pilots:** [results/learned-feedback-eval/README.md](results/learned-feedback-eval/README.md), [results/g1-batch/README.md](results/g1-batch/README.md), [results/g2-batch/README.md](results/g2-batch/README.md), [results/mt-distill/README.md](results/mt-distill/README.md)

## Pretrained LoRA adapters

34 standard PEFT LoRA adapters (`2,666.7 MB` total) are published on Hugging Face, separated by base-model license:

| Repository | Base model(s) | License | Adapters | Size |
| :--- | :--- | :--- | :---: | :---: |
| [williamli0623/llf-metaworld-gemma4-e4b-loras](https://huggingface.co/williamli0623/llf-metaworld-gemma4-e4b-loras) | `google/gemma-4-E4B-it` | `gemma` | 24 (4 SFT + 20 RL) | `1,745.9 MB` |
| [williamli0623/llf-metaworld-qwen-loras](https://huggingface.co/williamli0623/llf-metaworld-qwen-loras) | `Qwen3.5-9B`, `Qwen3-14B`, `Qwen3.8-27B-FP8` | `apache-2.0` | 10 (6 SFT + 4 RL) | `920.7 MB` |

Base-initialized GRPO checkpoints were exported directly from `lora_state.pt` to BF16 PEFT format; merged SFT checkpoints were recovered via rank-16 SVD (`max_abs <= 9.77e-04`, bit-identical non-target tensors `nz = 0`, including 128x128 blockwise FP8 dequantization on `Qwen3.8-27B-FP8`); `sft2rl` is stored as an exact rank-32 composition. Teacher-distilled checkpoints from `Claude Opus 5.5` and cancelled `Qwen3-4B-Instruct-2507` probes are excluded for provider-terms compliance.

## Report quickstart

The final report (`report/main.tex`) uses 100% inline TikZ/`pgfplots` (no external figure files) and builds cleanly with zero warnings under both `pdflatex` and `lualatex`:

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Output is `9` pages of main text (`20` pages total including `35` references and Appendices A--H). See [report/README.md](report/README.md) for the double-blind build (`make_blind_submission.py`, `27` pages with checklist and zero-leak check) and Overleaf sync instructions.

## Repository layout

```text
envs/        environment wrappers (LLF-Bench, ALFWorld)
feedback/    feedback generators, one module per version
agents/      agent policies and prompting
scripts/     evaluation, distillation, RL (scripts/rl-rloo), and blind-audit scripts
configs/     experiment configs (one file per run family)
results/     summary tables, plots, and Markdown experiment archives
report/      NeurIPS 2026 LaTeX source, bibliography, checklist, and Overleaf sync
```

## Team

| Name | GitHub | Branch prefix |
| :--- | :--- | :--- |
| 陳靖晏 | [@jinyan1454-bot](https://github.com/jinyan1454-bot) | `jinyan1454-bot/` |
| 翁瑋廷 | [@waitingweng](https://github.com/waitingweng) | `waitingweng/` |
| 李軒名 | [@WilliamLi0623](https://github.com/WilliamLi0623) | `williamli0623/` |
| 郭彥均 | [@EzekielKuo](https://github.com/EzekielKuo) | `ezekielkuo/` |

Contributor workflow rules live in [CONTRIBUTING.md](CONTRIBUTING.md); instructions for AI coding agents live in [AGENTS.md](AGENTS.md).

## License

Repository code and documentation are released under [MIT](LICENSE). Pretrained base models and derived LoRA adapters follow their upstream licenses (`gemma` Terms of Use for Gemma derivatives, `apache-2.0` for Qwen derivatives).
