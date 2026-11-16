# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, Copilot, Gemini CLI, and others)
working in this repository. Humans should read [CONTRIBUTING.md](CONTRIBUTING.md); the rules
there apply to agents too.

## Project

Final project for the NTU CommE5069 Reinforcement Learning course, Fall 2026. Four students
share this repository. The project studies text feedback for LLM agents on LLF-Bench
environments. The direction is still being settled, so ask before making architectural
decisions that are not covered by an issue or by the person you are working for.

## Git rules

- Never commit or push to `main`. Never force-push to a branch you did not create.
- Work only on a branch named `<prefix>/<topic>`, where `<prefix>` belongs to the person you
  are working for (see the team table in the README). If you do not know the prefix, ask.
- Work in a worktree under `.worktrees/<topic>`, not in the main checkout, when the person is
  using the main checkout for something else:
  `git worktree add .worktrees/<topic> -b <prefix>/<topic> origin/main`.
- Do not modify, rebase, or delete other people's branches or worktrees.
- Commit only when asked. Keep commits small, with an imperative subject line.
- All branches require signed commits. Never pass `--no-gpg-sign` or `-c commit.gpgsign=false`.
  If signing fails, stop and tell the person instead of committing unsigned.
- Never commit secrets, `.env` files, model weights, datasets, or large logs.

## Code

- Python 3.11 or newer. Follow the existing style of the file you edit.
- Each experiment is driven by a config file plus a seed. Log the config, the seed, and the git
  commit hash with every result.
- Read API keys from environment variables. Never hard-code them or print them.
- Do not start long or paid jobs (GPU training, large API sweeps) without explicit approval.
  State the expected cost or run time first.

## Before you finish

- Run the tests or a smoke run that exercises your change, and report the command and result.
- Say plainly what you did not verify.
- Update the README or CONTRIBUTING.md if you changed how to run something.

## Writing

The final report is in English (NeurIPS 2026 template, at most 9 pages). Team discussion
happens in Traditional Chinese on Slack and Notion. Write code comments, commit messages, and
PR descriptions in English.
