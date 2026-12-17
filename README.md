# CommE5069 Team 19 — RL Final Project

Final project for **CommE5069 Reinforcement Learning** (NTU, Fall 2026).

> **Status:** Assembly environment checks and paired feedback probes are available for development. Finished experiments include the G1 batch ([results/g1-batch](results/g1-batch/README.md)), the G2 batch ([results/g2-batch](results/g2-batch/README.md)), the multi-task distillation baseline ([results/mt-distill](results/mt-distill/README.md)), the cross-model learned-feedback vs. LoRA distillation sweep ([results/learned-feedback-eval](results/learned-feedback-eval/README.md)), and the Gen-1/Gen-2 fresh-layout retest ([results/learned-feedback-eval/gen2](results/learned-feedback-eval/gen2/README.md)).

Working direction (11/16 discussion): improve the text feedback that the
[LLF-Bench](https://github.com/microsoft/LLF-Bench) environments give to an LLM agent, so that a
small open-source model can solve the tasks. A stronger LLM reads agent trajectories and writes
code that generates better feedback; we iterate on that code and measure the small agent.

## Team

| Name | GitHub | Branch prefix |
|---|---|---|
| 陳靖晏 | [@jinyan1454-bot](https://github.com/jinyan1454-bot) | `jinyan1454-bot/` |
| 翁瑋廷 | [@waitingweng](https://github.com/waitingweng) | `waitingweng/` |
| 李軒名 | [@WilliamLi0623](https://github.com/WilliamLi0623) | `williamli0623/` |
| 郭彥均 | [@EzekielKuo](https://github.com/EzekielKuo) | `ezekielkuo/` |

The branch prefix is your GitHub username in lowercase.

## Key dates

| Date | Deliverable |
|---|---|
| 11/19 (Thu) | Proposal, 5-minute talk |
| 12/24 (Thu) | Final presentation, 5 minutes |
| 12/30 (Wed) 23:59 | Report: English, at most 9 pages excluding references, NeurIPS 2026 template |

## Assembly experiments

The [Assembly runbook](scripts/assembly/RUN.md) covers setup, environment checks, matched feedback
rollouts and the Gemini synthesis probes. The experiment definitions are in
[configs/assembly](configs/assembly).

## G1 batch results

A finished, pre-registered experiment on a hint and a factual per-step feedback program (G1) for
Qwen3.8-27B-FP8 and Qwen3-1.7B on MetaWorld Pick-place and Push. On 27B Pick-place (n = 50 instances per
condition, this hint and this G1 version) success rose from 20/50 to 50/50 with hint + G1; the hint alone reached
49/50, so the experiment cannot show whether the per-step sentences add anything (ceiling). Qwen3-1.7B was 0/50 in
every cell, so nothing can be said about it. G1 is a hand-designed factual program, not an LLM-synthesised one;
nothing here compares it with distillation or applies to other tasks or models. See [results/g1-batch/README.md](results/g1-batch/README.md); the program
is in [feedback/g1](feedback/g1) and the summary script in [scripts/g1-batch](scripts/g1-batch).

## G2 batch results

A finished, pre-registered experiment on whether G2 (the G1 program plus one new sentence) adds anything to a short
"simulator facts" hint, for Qwen3.8-27B-FP8 on MetaWorld Push (100 instances, each run once under every condition,
with the hint in every condition). No improvement of the hint plus G2 over the hint alone was detected: 53/100
against 54/100, difference -0.010 with a 95% interval of [-0.096, +0.076]. The interval is wide, so this is not
evidence that G2 has no effect. It applies only to this model, this hint, this task and this G2 version. See
[results/g2-batch/README.md](results/g2-batch/README.md); the program is in [feedback/g2](feedback/g2) and the summary
script in [scripts/g2-batch](scripts/g2-batch).

## Multi-task distillation baseline

A finished, pre-registered experiment on a Qwen3-1.7B student fine-tuned on demonstrations of a scripted expert
(8 training tasks, 283 training conversations), compared with the untrained Qwen3-1.7B on 10 held-out MetaWorld tasks
(30 instances each, 300 pairs). On these tasks the distilled student was worse than the untrained model: 61/300
against 83/300 successes, exact McNemar p = 0.0092. The task-level sign test did not pass (3 tasks ahead, 3 ties,
4 behind, p = 1). The registered conclusion row is "student worse". It covers these 10 held-out tasks, one
student, one training seed and this evaluation only; the records show fewer successes, not a mechanism, and
one-line replies and a privileged scripted expert are further limits. No
feedback-program arm was run, so nothing is concluded about a program compared with distillation. See
[results/mt-distill/README.md](results/mt-distill/README.md) and the summary script in
[scripts/mt-distill](scripts/mt-distill).

## Learned-feedback evaluation & LoRA distillation

A finished cross-model evaluation (Slurm jobs `8367–8372`, `8377–8384`, 20.77 GPU-hours total) comparing the
generic MetaWorld feedback program (`feedback_mw.py` from `waitingweng/initial`, feedback modes `none`, `original`,
`facts`, `direction`, and `action`) against matched-size scripted-expert distillation (`distill/none`, trained on
`sft_expert_mt.jsonl`) on seeds `101–130` (`max_steps=30`, `enable_thinking=False`, 240 episodes per 8-task suite).
Across matched model sizes on Original 8 / Cleaned 8:

- `Qwen3-1.7B` (full SFT): `none` `6.7% / 9.2%` vs. `distill/none` `26.2% / 40.0%` vs. `facts` `7.9% / 15.8%`, `direction` `1.7% / 5.4%`, `action` `53.3% / 60.8%`.
- `Gemma-4-E4B-it` (LoRA SFT): `none` `17.1% / 32.1%` vs. `distill/none` `42.1% / 44.2%` vs. `original` `65.8% / 82.5%`, `facts` `24.2% / 31.7%`, `direction` `43.8% / 55.4%`, `action` `84.6% / 86.2%`.
- `Qwen3.5-9B` (LoRA SFT): `none` `15.4% / 32.5%` vs. `distill/none` `33.8% / 45.0%` vs. `original` `52.5% / 68.3%`, `facts` `39.2% / 49.2%`, `direction` `64.6% / 67.9%`, `action` `100.0% / 88.3%`.
- `Qwen3-14B` (ICL only): `none` `11.2% / 18.3%`, `original` `69.6% / 78.3%`, `facts` `18.8% / 38.3%`, `direction` `53.8% / 56.2%`, `action` `91.7% / 84.2%`.

See [results/learned-feedback-eval/README.md](results/learned-feedback-eval/README.md) and the evaluation/SFT scripts in [scripts/learned-feedback-eval](scripts/learned-feedback-eval).

## Gen-1 and Gen-2 feedback evaluation on fresh layouts

A finished pre-registered evaluation ([results/learned-feedback-eval/gen2/README.md](results/learned-feedback-eval/gen2/README.md), [protocol](results/learned-feedback-eval/gen2/PROTOCOL.md), [decision](results/learned-feedback-eval/gen2/DECISION.md)) comparing Gen-0 (`feedback_mw.py`) against Gen-1 (`feedback_mw_gen1.py`, designed from seeds `101–130` trajectories) at `facts` level on 32 fresh start layouts (`288` paired episodes across 9 tasks per model, temperature `0`, `enable_thinking=False`, one run per program):

- `Qwen3.5-9B`: Gen-1 solved `133/288` episodes vs. `112/288` for Gen-0 (`33` Gen-1 only, `12` Gen-0 only; exact McNemar `p = 0.0025`, layout sign-flip `p = 0.012`).
- `Gemma-4-E4B-it`: `82/288` under Gen-1 vs. `72/288` under Gen-0 (`39` Gen-1 only, `29` Gen-0 only; exact McNemar `p = 0.27`, layout sign-flip `p = 0.13`; no difference shown, combining `+23` on `button-press-topdown` and `-10` on `push`).
- **Gen-2 sign-direction candidates:** Neither `gen2a` nor `gen2b` passed the development-seed gate on seeds `101–130` (`stick-push` dropped to `0/30` in all four candidate cells), so Gen-2 was not run on the fresh layouts.

## Online episodic GRPO on MT3 (`Old Env` vs. `New Env`)

A finished 8-iteration online LoRA GRPO experiment ([results/learned-feedback-eval/gen2/RL-MT3-RESULTS.md](results/learned-feedback-eval/gen2/RL-MT3-RESULTS.md), pipeline in [scripts/rl-rloo](scripts/rl-rloo/README.md)) on `Gemma-4-E4B-it` across Meta-World `MT3` (`reach`, `push`, `pick-place`; `108` disjoint training rollouts/iteration on `TRAIN_LAYOUTS=1000`, `60` paired greedy evaluation layouts/iteration on `EVAL_LAYOUTS=0`, Slurm jobs `9321`, `9366`, `9367`, `9371`, `9.66` GPU-hours total):

- `Old Env (none)`: `21/60 (35.0%)` at `Iter 0` -> peak `29/60 (48.3%)` at `Iter 4` -> `26/60 (43.3%)` at `Iter 8` (`43.5%` post-RL mean; `0–1/20` on `pick-place`).
- `Old Env (hn, non-oracle ['r','hp','hn'])`: `24/60 (40.0%)` at `Iter 0` -> peak `32/60 (53.3%)` at `Iter 5` -> `31/60 (51.7%)` at `Iter 8` (`48.8%` post-RL mean; `0/20` on `pick-place`).
- `New Env (Gen-1 facts)`: `35/60 (58.3%)` at `Iter 0` -> `48/60 (80.0%)` at `Iter 1` -> **`60/60 (100.0%)` at `Iter 3`** (`20/20` on all three tasks, `5.28` mean steps) -> `53/60 (88.3%)` at `Iter 8` (`90.8%` post-RL mean; final `Iter 8` paired McNemar `p = 4.77e-7` vs. `Old-hn` and `p = 1.49e-8` vs. `Old-none`).

## Repository layout

```
envs/        environment wrappers (LLF-Bench, ALFWorld, ...)
feedback/    feedback generators, one module per version
agents/      agent policies and prompting
scripts/     experiment entry points, including the Assembly pilot
configs/     experiment configs (one file per run family)
results/     small summary tables and plots only; raw logs stay out of git
report/      NeurIPS 2026 final report LaTeX source and Overleaf CLI sync (`report/README.md`)
```

## How we work

Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first push. In short:

- `main` is protected. Every change goes through a pull request; you can merge your own PR.
- Branches are named `<your-prefix>/<topic>`, for example `alice/llf-alfworld-wrapper`.
- Use `git worktree` to work on several branches at once; worktrees live in `.worktrees/`.
- All commits must be signed. Set up commit signing before your first push.

AI coding agents (Claude Code, Codex, Cursor, Copilot, ...) follow [AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE)
