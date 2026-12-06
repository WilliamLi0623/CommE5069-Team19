# CommE5069 Team 19 — RL Final Project

Final project for **CommE5069 Reinforcement Learning** (NTU, Fall 2026).

> **Status:** Assembly environment checks and paired feedback probes are available for development. The G1 batch (LLF-Bench MetaWorld Pick-place and Push) is finished and written up in [results/g1-batch](results/g1-batch/README.md). So are the G2 batch (Push, [results/g2-batch](results/g2-batch/README.md)) and the multi-task distillation baseline ([results/mt-distill](results/mt-distill/README.md)).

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

## Repository layout

```
envs/        environment wrappers (LLF-Bench, ALFWorld, ...)
feedback/    feedback generators, one module per version
agents/      agent policies and prompting
scripts/     experiment entry points, including the Assembly pilot
configs/     experiment configs (one file per run family)
results/     small summary tables and plots only; raw logs stay out of git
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
