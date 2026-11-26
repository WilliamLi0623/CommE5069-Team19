# CommE5069 Team 19 — RL Final Project

Final project for **CommE5069 Reinforcement Learning** (NTU, Fall 2026).

> **Status:** Assembly environment checks and paired feedback probes are available for development.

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
