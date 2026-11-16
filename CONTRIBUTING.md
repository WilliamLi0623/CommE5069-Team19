# Contributing

Four people share this repository. These rules keep `main` working and make it obvious who is
doing what.

## Branches

- `main` always runs. Never commit to it directly; merge through pull requests only.
- Name every branch `<prefix>/<topic>`:
  - `<prefix>` is your own lowercase ASCII prefix from the team table in the README
    (normally your GitHub username).
  - `<topic>` is short kebab-case describing the change: `llf-alfworld-wrapper`,
    `feedback-v2`, `fix-seed-logging`.
  - Examples: `alice/llf-alfworld-wrapper`, `bob/feedback-v2`.
- Only push to branches that start with your own prefix. To help on someone else's branch,
  ask them first or open a PR into their branch.
- One branch per change. Keep it short-lived: open the PR within a few days and delete the
  branch after merging.
- If several people need a long-running shared branch, use `shared/<topic>` and agree on it
  in Slack first.

## Commits

- Write the subject line in the imperative, at most 72 characters: `Add LLF-Bench gridworld wrapper`.
- Keep each commit to one logical change. Do not commit generated outputs, model weights,
  datasets, or secrets.
- Never commit API keys. Put them in `.env` (git-ignored) and read them from the environment.

## Signed commits

Every branch, including your own, only accepts signed commits. GitHub rejects a push that
contains an unsigned commit. Set up signing once per machine before your first push.

SSH signing is the simplest if you already push over SSH:

```bash
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
git config --global tag.gpgsign true
```

Then add the same public key on GitHub under **Settings → SSH and GPG keys → New SSH key**,
with **Key type: Signing Key**. A GPG key works too; see GitHub's guide
"Managing commit signature verification".

The email in `git config user.email` must be a verified email on your GitHub account (the
`@users.noreply.github.com` address works). Check a commit with `git log --show-signature -1`;
on GitHub it should show **Verified**.

If a push is rejected because of an unsigned commit, re-sign the commits on your branch and
push again:

```bash
git rebase --exec 'git commit --amend --no-edit -S' origin/main
git push --force-with-lease
```

## Pull requests

1. Rebase on the latest `main` before opening the PR: `git fetch origin && git rebase origin/main`.
2. Fill in the PR template: what changed, how you tested it, and what results it affects.
3. Approval is not required, so you can merge your own PR. Ask a teammate to look first if
   the change touches shared code or experiment results.
4. Merge with **Squash and merge**. The branch is deleted automatically after merging.

## Worktrees

`git worktree` lets you check out several branches at once without stashing or cloning again.
Use it whenever you work on two things in parallel, or when an AI agent works on a branch
while you work on another.

All worktrees go in `.worktrees/` at the repository root. That folder is git-ignored.

```bash
# start a new branch from the latest main in its own worktree
git fetch origin
git worktree add .worktrees/feedback-v2 -b alice/feedback-v2 origin/main

# work there
cd .worktrees/feedback-v2

# check out an existing remote branch into a worktree
git worktree add .worktrees/review-bob bob/llf-alfworld-wrapper

# list worktrees
git worktree list

# after the branch is merged
git worktree remove .worktrees/feedback-v2
git branch -d alice/feedback-v2
git worktree prune
```

Rules:

- Name the worktree folder after the branch topic (the part after `/`).
- A branch can be checked out in only one worktree at a time. Git enforces this.
- Each worktree needs its own Python environment if dependencies differ. Create it inside the
  worktree (`.venv/`, also git-ignored).
- Remove worktrees once their branch is merged so `.worktrees/` does not fill up.

## Experiments

- Every run takes a config file and a seed. Log the config, the seed, and the git commit hash.
- Keep raw logs and checkpoints out of git. Commit only small summary tables and plots under
  `results/`.
- Report every number with the number of seeds it comes from.
