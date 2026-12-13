# Extension 3 results: Gen-0 against Gen-1 for two models under a corrected action parser (sensitivity analysis)

Registration: [EXTENSION-PARSER.md](EXTENSION-PARSER.md), added by commit `3a6d5591e0d2a347c80a59c6e1ad027acb319383`,
which is the `CODE_COMMIT` of the four jobs. This is a post-hoc sensitivity analysis; the registered results of
`README.md` and `EXTENSION-MODELS-RESULTS.md` stand whatever it shows.

This file has two parts. The first part (the determinism step with k, the jobs, the checks and the hashes) was
written on 2026-12-12 21:43 UTC (after the determinism step ended at 21:42:41 and before the full run started at
21:44:19), before the full analysis was run and before any success count of this extension was read.
The results are added after it. After the full run, three things were added to the first part and nothing in it
was changed otherwise: the table of modification times, the notes on where four shell readings come from, and the
total wall time in the table of checks. k, the jobs and the checks are as first written.

## Determinism step (k, written before the full run)

`python summarize_parser_sensitivity.py --determinism-only --stored-gemma runs_fresh32 --stored-qwen4 runs_models32
--rerun runs_fresh32_parsefix --models gemma-4-e4b,qwen4-35b --expect-evaluator 72965e530af4 --expect-parser
26b04168ef41 --expect-commit 3a6d5591e0d2a347c80a59c6e1ad027acb319383 --out parsefix_out/det_only`
(`aa41c020cfec`), run in the cluster working directory on 2026-12-12 21:42 UTC on a compute node without a GPU
(Slurm job `8482`). Exit status 0 and no PROBLEMS: analysis step 1 (completeness, the `meta.json` fields and the
replay of every step) passed for both models. The episodes compared are those in which no stored reply changes
under the corrected parser.

| Model | Arm | Episodes without a changed stored reply | Same executed actions | Other executed actions |
|---|---|---:|---:|---:|
| Gemma-4-E4B-it | Gen-0 | 288 of 288 | 288 | 0 |
| Gemma-4-E4B-it | Gen-1 | 276 of 288 | 276 | 0 |
| Qwen4-35B-A3B-FP8 | Gen-0 | 95 of 288 | 71 | 24 |
| Qwen4-35B-A3B-FP8 | Gen-1 | 139 of 288 | 113 | 26 |

- **Gemma-4-E4B-it: k = 0 of 564.**
- **Qwen4-35B-A3B-FP8: k = 50 of 234.**

The first differing step of each of the 50 episodes is in `parser_sensitivity_determinism.csv`; it lies between
step 5 and step 17.

## Jobs

Times are UTC on 2026-12-12. All four jobs ran once on gpu-1-vm, one after the other; there was no resubmission and
no void run. They were submitted through `submit_parser_jobs.sh` (sha256
`5d12970ff1653eab3f1f1ef957079d461fa7eaac844f1303a1ebd657f103ecec`, the copy in the cluster directory) after the
approval of the job list and the node.

| Job | Slurm id | Name | State | Submitted | Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|---|
| P0-g | `8438` | `tlf-parse-gemma-gen0` | COMPLETED 0:0 | 18:14:26 | 18:14:27 | 18:58:12 | 0:43:45 | gpu-1-vm |
| P1-g | `8439` | `tlf-parse-gemma-gen1` | COMPLETED 0:0 | 18:14:26 | 18:58:12 | 19:40:43 | 0:42:31 | gpu-1-vm |
| P0-q | `8440` | `tlf-parse-q4-gen0` | COMPLETED 0:0 | 18:14:26 | 19:40:43 | 20:30:11 | 0:49:28 | gpu-1-vm |
| P1-q | `8441` | `tlf-parse-q4-gen1` | COMPLETED 0:0 | 18:14:26 | 20:30:11 | 21:15:55 | 0:45:44 | gpu-1-vm |

GPU time of the four runs: 3 hours 1 minute (registered estimate: 3.5 hours).

## The shared working directory, flag checks and hashes

- 18:14:15 (read from the cluster shell): `squeue` showed no job of the account. The registered `run_vllm_meta.py`
  (`098bf0e319d6`) was copied to `backup-before-parsefix-20261213/`, and the evaluator and parser of the commit
  were put in place.
- 18:14:15, record at submission (`submit_parser_jobs.sh hashes`, read from the cluster shell):

  | File | sha256 (first 12) | Modification time (UTC) |
  |---|---|---|
  | `run_vllm_meta.py` | `72965e530af4` | 2026-12-12 18:14:15.925880714 |
  | `action_parser.py` | `26b04168ef41` | 2026-12-12 18:14:15.909880784 |
  | `mw_env.py` | `f7477fd3bf02` | 1970-01-01 00:00:00 (as stored on the cluster) |
  | `feedback_mw.py` | `88c72993b4fc` | 1970-01-01 00:00:00 (as stored on the cluster) |
  | `feedback_mw_gen1.py` | `5356fb6a3d51` | 2026-12-11 06:46:48.609463759 |
  | `run_vllm_eval.sbatch` | `ba2e4daae4c8` | 2026-12-11 08:43:12 |
  | `run_vllm_eval_ext.sbatch` | `0d4ce0543efb` | 2026-12-12 08:37:23.523848667 |

  Environment of the submitting shell (variables starting with `VLLM`, `CUDA`, `HF_`, `PYTHON` or `PARSE`): none set.
- Flag checks (`parser_precheck.py` on the run root, after the server was ready and the first `meta.json` existed):
  `8438` at 18:17:51, `8439` at 19:01:39, `8440` at 19:43:53, `8441` at 20:32:21. Each passed: `parse_corrected` true,
  `evaluator_sha` `72965e530af4`, `parser_sha` `26b04168ef41`, `code_commit` the commit above, and the line
  `parse_corrected=1 evaluator_sha=72965e530af4 parser_sha=26b04168ef41` in the job log.
- 20:32:24, record after the fourth flag check: the same seven hashes and the same seven modification times as in
  the table, and again no such variable. The registered `run_vllm_meta.py` was then put back; its hash was
  `098bf0e319d6` at 20:32:24 and at 21:18:45 (record of the watcher) and at 21:41:56 (read from the cluster shell).
  `sacct` for the account shows no job submitted between 18:14:15 and 20:32:24 other than the four above.

## Checks of the four arms

Read with `parser_precheck.py`, `sacct` and `grep` for the start, ready, `parse_corrected=1` and finish lines and the
server-log version lines, after the four jobs had ended. No success count was read for this table.

| Arm | Job | Episodes finished normally | Steps | Invalid replies (share of steps) | Steps with `parse_changed` | Replies with `<think>` or `</think>` | Total `wall_s` (mean per episode) | Program | vLLM, `enable_thinking` |
|---|---|---|---:|---|---:|---:|---|---|---|
| Gemma-4-E4B-it, Gen-0 | `8438` | 288 of 288 | 7,202 | 0 (0%) | 0 | 0 | 2,479.2 s (8.61 s) | `88c72993b4fc` | 0.34.0, False |
| Gemma-4-E4B-it, Gen-1 | `8439` | 288 of 288 | 6,846 | 0 (0%) | 12 | 0 | 2,390.0 s (8.30 s) | `5356fb6a3d51` | 0.34.0, False |
| Qwen4-35B-A3B-FP8, Gen-0 | `8440` | 288 of 288 | 4,887 | 173 (3.54%) | 460 | 0 | 2,800.5 s (9.72 s) | `88c72993b4fc` | 0.35.0rc1.dev290+gf8d351340, False |
| Qwen4-35B-A3B-FP8, Gen-1 | `8441` | 288 of 288 | 4,353 | 218 (5.01%) | 448 | 0 | 2,591.1 s (9.00 s) | `5356fb6a3d51` | 0.35.0rc1.dev290+gf8d351340, False |

Every arm holds the 32 registered seeds on each of the nine tasks. Every episode has `parse_corrected` true,
`evaluator_sha` `72965e530af4`, `parser_sha` `26b04168ef41` and `code_commit`
`3a6d5591e0d2a347c80a59c6e1ad027acb319383`; every step with a reply has a `parse_changed` field; no file was
unreadable. No arm is void under the stop rules.

## Analysis

`python summarize_parser_sensitivity.py --stored-gemma runs_fresh32 --stored-qwen4 runs_models32 --rerun
runs_fresh32_parsefix --models gemma-4-e4b,qwen4-35b --expect-evaluator 72965e530af4 --expect-parser 26b04168ef41
--expect-commit 3a6d5591e0d2a347c80a59c6e1ad027acb319383 --out parsefix_out/full` (`aa41c020cfec`), run in the
cluster working directory on 2026-12-12 21:44 UTC (Slurm job `8483`, no GPU), after the first part of this file
was written. Exit status 0, no PROBLEMS. Both models have two finished re-run arms; all four jobs ended on
2026-12-12, before the cut-off. The tables below are the output of the script; the CSV files hold the p-values with
six decimals.

The numbers were recomputed from the raw records by two programs written independently of the script (one with
dynamic programming for the sign-flip test, one by enumeration of the sign assignments); both agree with the script
on every count and p-value. A second run of the script on a local copy of the records gives identical tables. An
independent replay of the 23,288 re-run steps with a reply (the corrected parser applied to the stored reply) gives
the stored action, invalid flag and `parse_changed` in every step. On a copy of the records with the run folders
renamed the output does not change, so the episodes are paired by (task, seed).

## Results

### Sentences

Fixed in the registration ("Reading rules"), per model: the determinism sentence, then the pair sentence.

**Gemma-4-E4B-it.**

- Gemma-4-E4B-it: In all 564 episodes in which no stored reply changes under the corrected parser, the re-run executed the same actions as the stored run. This subset is selected by reply style and does not cover the changed episodes.
- Under the corrected parser Gemma-4-E4B-it solves 78 of 288 episodes under Gen-1 and 72 under Gen-0 (McNemar p = 0.5446, sign-flip p = 0.3873); registered: 82 and 72 (McNemar p = 0.2750, sign-flip p = 0.1345). Both p-values are at or above 0.05: no difference between Gen-1 and Gen-0 is shown under the corrected parser. This is a sensitivity analysis added after the results were read; the registered result stands.

**Qwen4-35B-A3B-FP8.**

- Qwen4-35B-A3B-FP8: In 50 of 234 episodes in which no stored reply changes under the corrected parser, the re-run executed other actions than the stored run. Episodes with the same executed actions up to that step can therefore differ between two runs. This can come from the server itself or from server state left by other episodes that took another path; the design cannot separate the two. No difference between the re-run and the registered counts is attributed to the parser for this model.
- Under the corrected parser Qwen4-35B-A3B-FP8 solves 186 of 288 episodes under Gen-1 and 165 under Gen-0 (McNemar p = 0.0186, sign-flip p = 0.0153); registered: 185 and 164 (McNemar p = 0.0396, sign-flip p = 0.0677). Both p-values are below 0.05 and Gen-1 solved more episodes than Gen-0; they are raw values, are not Holm-adjusted and enter no family. This is a sensitivity analysis added after the results were read; the registered result stands.

The four sentences above are the registered ones. Not a registered sentence: for Qwen4-35B-A3B-FP8 the
determinism sentence is part of the reading (k = 50 of 234). The p-values of this file are raw, enter no Holm
family, and replace no registered value.

### Step 2: determinism, with the success flags

| Model | Arm | Episodes without a changed stored reply | Other executed actions | Success flag differs |
|---|---|---:|---:|---:|
| Gemma-4-E4B-it | Gen-0 | 288 of 288 | 0 | 0 |
| Gemma-4-E4B-it | Gen-1 | 276 of 288 | 0 | 0 |
| Qwen4-35B-A3B-FP8 | Gen-0 | 95 of 288 | 24 | 0 |
| Qwen4-35B-A3B-FP8 | Gen-1 | 139 of 288 | 26 | 3 |

### Step 3: episodes with at least one changed stored reply (table, no reading)

| Arm | episodes | minus | arithmetic | list | no action | solved, stored | solved, re-run | both | only stored | only re-run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma-4-e4b-gen0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemma-4-e4b-gen1 | 12 | 0 | 12 | 0 | 0 | 6 | 2 | 1 | 5 | 1 |
| qwen4-35b-gen0 | 193 | 8 | 0 | 160 | 126 | 81 | 82 | 57 | 24 | 25 |
| qwen4-35b-gen1 | 149 | 4 | 0 | 121 | 115 | 58 | 58 | 37 | 21 | 21 |

An episode is counted under every rule that occurs in one of its replies. A re-run is not a re-scoring: after the
first reply that is read differently the episode takes another path.

### Step 4: Gen-1 against Gen-0 under the corrected parser

Gemma-4-E4B-it:

| Task | Gen-0 | Gen-1 | only Gen-1 / only Gen-0 |
|---|---:|---:|---:|
| reach | 32 | 32 | 0 / 0 |
| hand-insert | 8 | 4 | 1 / 5 |
| assembly | 0 | 0 | 0 / 0 |
| push | 15 | 5 | 0 / 10 |
| button-press-topdown | 0 | 23 | 23 / 0 |
| drawer-open | 0 | 0 | 0 / 0 |
| door-open | 1 | 0 | 0 / 1 |
| stick-push | 5 | 9 | 9 / 5 |
| drawer-close | 11 | 5 | 4 / 10 |
| **nine tasks (of 288)** | **72** | **78** | **37 / 31** |

- Re-run: 288 pairs, 37 only Gen-1 solved, 31 only Gen-0 solved, McNemar p = 0.5446; layout-level: 32 layouts, sum of differences +6, sign-flip p = 0.3873
- Registered: 82 against 72, 39 only Gen-1 solved, 29 only Gen-0 solved, McNemar p = 0.2750, sign-flip p = 0.1345

Qwen4-35B-A3B-FP8:

| Task | Gen-0 | Gen-1 | only Gen-1 / only Gen-0 |
|---|---:|---:|---:|
| reach | 32 | 32 | 0 / 0 |
| hand-insert | 24 | 26 | 6 / 4 |
| assembly | 5 | 19 | 16 / 2 |
| push | 25 | 23 | 3 / 5 |
| button-press-topdown | 14 | 32 | 18 / 0 |
| drawer-open | 8 | 5 | 2 / 5 |
| door-open | 1 | 1 | 1 / 1 |
| stick-push | 24 | 16 | 1 / 9 |
| drawer-close | 32 | 32 | 0 / 0 |
| **nine tasks (of 288)** | **165** | **186** | **47 / 26** |

- Re-run: 288 pairs, 47 only Gen-1 solved, 26 only Gen-0 solved, McNemar p = 0.0186; layout-level: 32 layouts, sum of differences +21, sign-flip p = 0.0153
- Registered: 185 against 164, 58 only Gen-1 solved, 37 only Gen-0 solved, McNemar p = 0.0396, sign-flip p = 0.0677

### Step 5: each re-run arm against its stored arm (table, no reading)

| Arm | stored | re-run | only re-run solved | only stored solved |
|---|---:|---:|---:|---:|
| gemma-4-e4b-gen0 | 72 | 72 | 0 | 0 |
| gemma-4-e4b-gen1 | 82 | 78 | 1 | 5 |
| qwen4-35b-gen0 | 164 | 165 | 25 | 24 |
| qwen4-35b-gen1 | 185 | 186 | 23 | 22 |

For Gemma-4-E4B-it Gen-0, where no stored reply changes, this compares two runs of one configuration.

### Step 6: invalid replies (share of steps)

| Arm | stored | re-run |
|---|---:|---:|
| gemma-4-e4b-gen0 | 0.00% | 0.00% |
| gemma-4-e4b-gen1 | 0.00% | 0.00% |
| qwen4-35b-gen0 | 0.30% | 3.54% |
| qwen4-35b-gen1 | 0.53% | 5.01% |

No threshold applies to these shares (the rule R0 of `EXTENSION-MODELS.md` is not used). A reply without a readable
action is invalid under the rule, the hand is held, and the next prompt says so.

### Replies of the re-runs under the rule

Flag-on counts of `check_parse_corpus.py` on the four re-run roots (its flag-off line and exit status 1 are expected
there and are not read). They are counted on the replies of the re-runs, which are other replies than the stored
ones, so they are not the counts of the registration table; and "episodes with no changed reply" here (91 and 134
for Qwen4) is counted on the re-run's own replies and is not the 95 and 139 of the determinism step, which are
counted on the stored replies.

| Arm | Replies | At the token limit | Read differently by the two parsers | minus | arithmetic | list | no action | Invalid: at the limit / not | No list ends its line: read / invalid | Two or more differing lists | Episodes with no such reply |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| Gemma-4-E4B-it, Gen-0 | 7,202 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 0 | 288 of 288 |
| Gemma-4-E4B-it, Gen-1 | 6,846 | 0 | 12 | 0 | 12 | 0 | 0 | 0 / 0 | 0 / 0 | 0 | 276 of 288 |
| Qwen4-35B-A3B-FP8, Gen-0 | 4,887 | 269 | 460 | 9 | 0 | 291 | 160 | 143 / 17 | 0 / 2 | 30 (21 read differently) | 91 of 288 |
| Qwen4-35B-A3B-FP8, Gen-1 | 4,353 | 300 | 448 | 3 | 0 | 242 | 203 | 187 / 16 | 3 / 3 | 14 (10 read differently) | 134 of 288 |

With the replies that are invalid under both parsers (fewer than four numbers), the invalid steps are 173 and 218
for Qwen4-35B-A3B-FP8 (step 6).

### Not fixed in advance

Two descriptions of the records that the registration did not ask for; they carry no reading.

- In all 50 Qwen4-35B-A3B-FP8 episodes behind k, the prompt of the first differing step is the same text in the
  stored run and in the re-run, and the reply differs. In 33 of them every earlier step has the same prompt and the
  same reply in the two runs. Of the 184 episodes with the same executed actions, 181 have the same reply at every
  step.
- For Gemma-4-E4B-it the replies of all 564 episodes without a changed stored reply are the same in the two runs
  (the stored copies hold no prompt text, so the prompts cannot be compared).

These are descriptions of the records only. They do not separate the possible causes named in the determinism
sentence.

### Limits

The items of "What will not be claimed" of the registration apply unchanged. In particular: the corrected parser is
not shown to be the right evaluator; the registered results stand; no significance level is claimed; no cause is
claimed for any difference between the re-runs and the registered runs; nothing is said about the other three
models; and replies in which the rule does not read what the model stated occur in the re-runs as they do in the
stored arms. The registration also states: "A change of side of 0.05 between the registered runs and the re-runs
can therefore come from run-to-run variation alone and is not read as an effect of the parser."

### Files

| File | Content |
|---|---|
| `parser_sensitivity_tests.csv` | per model: re-run totals, discordant pairs, the two raw p-values |
| `parser_sensitivity_per_task.csv` | per model and task: re-run successes under both programs, pairs solved under one program only |
| `parser_sensitivity_determinism.csv` | per arm: episodes without a changed stored reply, same and other executed actions, every first differing step |
| `parser_sensitivity_determinism_flags.csv` | per arm: such episodes whose success flag differs |
