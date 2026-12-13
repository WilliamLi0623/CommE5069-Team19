# Gen-3: one more text version, and its gate on the development seeds

Written on 2026-12-13 between 03:20 and 05:30 UTC, before either job below was submitted. The commit that
adds this file is the `CODE_COMMIT` recorded in both jobs. No Gen-3 run existed when this file was written. This
file does not change the text of `PROTOCOL.md`, its Amendment 1, `DECISION.md` or any extension file, but it departs
from the "No further edits" rule of `PROTOCOL.md` (see "Relation to `PROTOCOL.md`"). "A2", "A6" and "A7" below are
items of Amendment 1 of `PROTOCOL.md`. Results will go into `GEN3-GATE-RESULTS.md` in this folder.

This file registers the gate only: two jobs on seeds 101-130. It registers no run on any other seeds or tasks.

## What Gen-3 is

`scripts/learned-feedback-eval/feedback_mw_gen3.py` (sha256, first 12: `3450d61bfd17`) is Gen-1 with one state line
written the other way round: the line of the **position** stage.

- Gen-1: `The hand is -0.06 in x, -0.47 in y, and -0.15 in z from the contact point (...); ...`
- Gen-3: `The contact point (...) is +0.06 in x, +0.47 in y, and +0.15 in z from hand_pos; ...`
- In the tool plan (stick-push) the end of that clause is `from the held stick (stick_pos)`.

The three numbers are Gen-1's numbers negated and the two names have changed places; the rest of the line is the
same. This is the position line of `feedback_mw_gen2b.py` (candidate b). Every other line is Gen-1's: the reach,
approach, grasp, carry, place and final-stage (press, slide, turn, push) state lines, the stage line, the contact
point definition, the gripper text, the notes, the direction and action lines, and the planner. The notes were not
reversed: in the position stage the "stopped short" note still names the side of the hand as Gen-1 does. The file
imports the frozen Gen-1 file and refuses to run on any other (`5356fb6a3d51`).

Five of the nine tasks have a position stage: button-press-topdown, drawer-open, door-open, drawer-close and
stick-push. Reach, hand-insert, assembly and push have none; on those four the Gen-3 text is Gen-1's text at every
step ("same-text tasks" below).

On the five position tasks Gen-3 states gaps in two directions inside one episode: the new direction in the position
stage, Gen-1's direction in the stage that follows it (press, slide, turn or push) and, on stick-push, in the
approach stage before it.

What A6 says of candidate b holds for Gen-3's position line, which is the same quantity: the reversed triple is the
"Next: move the hand by" vector of the direction level on part of the steps (47% of the recorded door-open position
steps). Gen-3 is a fourth version of the facts text. "Facts" is not one fixed level across the four.

## Where the design comes from, and what was known when it was made

The design was made from the development-seed results of `DECISION.md` (seeds 101-130):

- Candidate b reversed every signed state line. On the five tasks without an approach stage it scored above Gen-1
  (layout score +12.0 for Qwen3.5-9B, +6.5 for Gemma-4-E4B-it); most of it is Qwen3.5-9B button-press-topdown (4/30
  to 24/30) and Gemma-4-E4B-it drawer-close (6/30 to 14/30). On button-press-topdown, drawer-open, door-open and
  drawer-close candidate b changed two lines, the position line and the final-stage line (press, slide or turn); on
  reach it changed the reach line only. **Those runs do not say which of the two lines the difference belongs to.
  Gen-3 changes the position line alone, a text that no run has tested.**
- Both candidates reversed the approach line, and stick-push went to 0/30 for both models. Gen-3 keeps Gen-1's
  approach line.
- Candidate a also stated gaps in two directions inside one episode (on the four approach tasks: the new direction
  in the approach stage, Gen-1's afterwards). On those four tasks it scored 23.0 against Gen-1's 31.3 for
  Qwen3.5-9B and 14.0 against 16.7 for Gemma-4-E4B-it. Of these differences (-8.3 and -2.7) stick-push is -5.3 and
  -6.5, and the other three approach tasks together are -3.0 and +3.8.

It cannot be shown that nothing else played a part. When the design ("Gen-1 with only the position line reversed,
approach line kept") was stated to the team member who owns the cluster account, on 2026-12-12 at 12:47 UTC, the
author had read the development-seed results and the fresh-layout results of all five models (`README.md`;
`EXTENSION-MODELS-RESULTS.md`, committed at 12:43 UTC that day). The Gen-0 and Gen-1 results on the 27 new tasks had
not been read (the archive of those records was made at 16:46 UTC that day) and the parser sensitivity runs had not
been made. That statement is in a working session and nowhere in this repository before this file, so a reader has
to take its time on trust. When this file and the program file were written (2026-12-13), the new-task results
(`EXTENSION-NEWTASKS-RESULTS.md`) and the parser sensitivity results (`EXTENSION-PARSER-RESULTS.md`) had been read
as well, together with the other results files and tables of this folder and of the parent `README.md`. The program
file follows from the stated design by one setting (`FLIP = "position"`).

**The gate data are the design data.** The Gen-1 episodes that the gate compares with are the episodes the design
was read from, and the position line was picked out of candidate b after its results on these seeds had been seen.

### Relation to `PROTOCOL.md`

The rule "No further edits" says: "After F-0 and F-1 start, no program is changed on the basis of fresh-seed
results. Any later version needs layouts outside both seed sets." Gen-3 is a later version, and this gate runs it on
seeds 101-130, one of the two seed sets. This file therefore departs from that rule, as `EXTENSION-PARSER.md` did,
and for that reason the gate has no confirmatory standing: it is a screen on the data the design was read from, it
decides only whether Gen-3 may be offered for a further, separately registered evaluation, and it is not an
evaluation of Gen-3. The rule still applies to every claim about Gen-3: such a claim needs layouts or tasks outside
both seed sets. Gen-3 is not run on the 32 fresh layouts.

## Checks before the jobs (no GPU, no LLM)

All in one Slurm job without a GPU (job 8506, 2026-12-13 05:21 to 05:22 UTC, on `gpu-8-vm`; no model is run, so
the node does not matter), on the cluster copies of the files, Python 3.10.22, with the final gate script
(`d61ccebf9a8c`).

1. `replay_feedback.py --reference feedback_mw_gen1.py --candidate feedback_mw_gen3.py --expect position` on the
   540 recorded Gen-1 episodes of both models (11,840 steps): the reference reproduces every recorded text, so
   the files the programs import give, on these records, the text they gave when the records were written; the
   candidate differs in the state line only; where it differs the triple is negated, the two names have changed
   places and the rest of the line is unchanged; the candidate's text matches neither pattern of `check_levels.py`
   (a coordinate pair, a fixed list of command phrases); the state line changed on all 5,460 position-stage steps
   and on no step of any other stage (approach 3,041, carry 1,180, complete 210, grasp 826, place 96, press 97,
   push 7, reach 144, slide 735, turn 44). All checks passed.
2. Stages per task in the Gen-1 records: a position stage occurs in exactly the five tasks named above.
   On stick-push 23 of 722 recorded steps of Qwen3.5-9B and 275 of 804 of Gemma-4-E4B-it are position-stage steps.
3. Smoke test in the simulator: following its own suggested action on seeds 101-130, Gen-3 runs without
   error and gives the same result as Gen-1 on each of the nine tasks (30/30 solved, the same mean number of
   steps). The planner is Gen-1's, so this says nothing about the text.
4. `summarize_gen3_gate.py --references-only` on the stored runs: Gen-0 selection score 104.533 and Gen-1
   123.000 (registered 104.5 and 123.0), raw 176 and 210 of 540, Qwen3.5-9B stick-push 12.333 and 5.333.
5. `summarize_gen3_gate.py` with stored runs in the place of the Gen-3 runs: with the
   Gen-1 runs it gives equal scores, a passed gate and 540 identical episode pairs; with the candidate-b runs it
   gives the scores of `DECISION.md` (130.5, 219 of 540, Qwen3.5-9B stick-push 0/30) and no gate, because candidate
   b's text differs from Gen-1's on the same-text tasks; with a wrong expected commit it makes no gate. For these
   runs the stand-in sets the program-hash constant of the script to the hash of the stand-in runs, and for the
   Gen-1 runs, which record no commit, it switches the commit check off. The hash and commit conditions themselves
   are covered by the third case and by the tests.
6. The knowledge-file copies stored with the Gen-0 runs (12 files per model) and with the Gen-1 and candidate-b
   runs (9 files per model) are byte-identical to the current files of `knowledge_mw/`, and the program snapshot
   stored with the Gen-1 runs is `feedback_mw_gen1.py`.
7. `tests/test_summarize_gen3_gate.py` (22 tests on made-up run trees) passes locally and on the cluster.

A first run of checks 1 to 4 (job 8499, 03:11 UTC) stopped at check 4: the script then compared the Gen-0 selection
score 104.533 with the registered one-decimal value 104.5 at a tolerance of 1e-6. The script was corrected to
compare at one decimal; nothing else differed. Earlier runs of the checks with earlier versions of the gate script
(jobs 8500 to 8503 and 8505) gave the same numbers; the stand-in run of job 8502 still printed a failed gate for
the candidate-b runs, because the same-text rule was added after it.

## Jobs

| Run | Job name | Model | Run root | Episodes |
|---|---|---|---|---:|
| D3-q | `tlf-qwen35-gen3-facts` | `Qwen/Qwen3.5-9B` | `runs/qwen3.5-9b-gen3` | 270 |
| D3-g | `tlf-gemma4-gen3-facts` | `google/gemma-4-E4B-it` | `runs/gemma-4-e4b-gen3` | 270 |

- Nine tasks (reach, hand-insert, assembly, push, button-press-topdown, drawer-open, door-open, stick-push,
  drawer-close), seeds 101-130, facts level, at most 30 steps, temperature 0, `max_tokens` 256, thinking off through
  `TEMPLATE_KWARGS='{"enable_thinking":false}'`, one run, one GPU per job, time limit two hours (as for the Gen-1
  jobs). All nine tasks are run; no score of Gen-3 is taken from an earlier run.
- **Evaluator.** `run_vllm_eval.sbatch` (`ba2e4daae4c8`) and the registered evaluator `run_vllm_meta.py`
  (`098bf0e319d6`): the copy on the cluster, which ran the Gen-0, Gen-1 and candidate jobs and is the file of commit
  `6909491`. It holds its action parser inside the file and reads no environment variable. The copy of
  `run_vllm_meta.py` in the commit that adds this file is the later `72965e530af4` (commit `3a6d559`, the parser
  flag of `EXTENSION-PARSER.md`); **that copy is not the one that runs**, and `action_parser.py` is not used by
  these jobs.
- **Files the programs import.** `feedback_mw.py` (`88c72993b4fc`), `mw_env.py` (`f7477fd3bf02`), and
  `mw_feedback/*.py` (9 files) with `knowledge_mw/*.json` (50 files), whose names and contents hash together to
  `248deefa5ea5` (the `tree` command of the submit script). These files are on the cluster and at commit `f3e39d1`,
  not on `main`.
- **Submit script.** It refuses to submit if any hash above, the Gen-3 hash or the Gen-1 hash differs; if a variable
  that the job script, Python, vLLM, torch or the loader reads is set in the submitting shell; if a job of the same
  name is queued or running; or if the run root exists. The last refusal is lifted only by `RESUME=1`, for a job
  that stopped early (see "Outcomes"), and then only if the run root holds no program snapshot other than Gen-3's.
  The script checks only the form of `CODE_COMMIT`; before it is set, the commit is checked by hand to hold this
  file and the Gen-3, Gen-1 and job-script files with the hashes of the table below. The submit script and the
  check scripts are kept outside the repository, as for the earlier extensions; their sha256 values and the printed
  hashes at submission go into the results file.
- **Node: `gpu-1-vm`.** The runs that the gate compares with ran on `gpu-1-vm` with vLLM 0.34.0: Gen-1 in jobs 8385
  and 8386; Gen-0 in jobs 8367 and 8368 (eight tasks) and 8369 and 8370 (drawer-close). Node from the Slurm
  accounting and version from the server logs, read on 2026-12-13. `EXTENSION-NEWTASKS.md` fixed that no comparison
  is made between runs on different nodes; the same holds for this gate.
- Expected run time: about 1.4 GPU hours in total (the Gen-1 jobs took 44 and 37 minutes by the Slurm accounting).
- Every job needs a yes from the team member who owns the cluster account, for this job list and this node.

## The gate

Scores are counted by layout as in A2: a task scores the sum over its 18 layouts of the share of that layout's seeds
that were solved; the selection score is the sum over the nine tasks and both models (0 to 324).

Gen-3 passes if both hold:

- **G1.** Its selection score is at least Gen-1's, 123.0 (as computed from the stored runs; equal passes).
- **G2.** Its Qwen3.5-9B stick-push layout score is at least Gen-1's, 16/3 = 5.33 of 18 (equal passes).

The raw-count version (at least 210 of 540 episodes, and Qwen3.5-9B stick-push at least 8/30; equal passes) is
evaluated as well. If the two versions disagree, both are reported and the layout version decides. The gate is a
screening rule, not a test. G2 is a no-harm condition on the task that the two Gen-2 candidates lost; it does not
ask Gen-3 to repair the Gen-0 to Gen-1 drop on that task, which Gen-3 does not address.

What a reader should know about this rule. A tie passes, so a Gen-3 that behaved exactly like Gen-1 would pass. The
reference values are one stored run of each program. Seven of the eighteen model-task cells are at the floor or
the ceiling under both Gen-0 and Gen-1 (reach, assembly and door-open for both models, and Gemma-4-E4B-it
drawer-open), so the outcome is mostly decided by eleven cells; four of them (hand-insert and push) have Gen-1's
text and can differ only through run-to-run variation.
Under candidate b one cell, Qwen3.5-9B button-press-topdown, gained 11.0; a gain of that size would meet G1 whatever
most other cells do. For Qwen3.5-9B stick-push the Gen-3 text differs from Gen-1's only in the position stage, which
23 of 722 recorded Gen-1 steps had, so G2 is close to a comparison of Gen-1 with a second run of itself. A pass is
weak evidence; it is the entry condition for a further evaluation and nothing more.

## Outcomes

There are three outcomes of the gate, **passed**, **failed** and **not made**, and one reading that overrides a
computed gate, **not interpretable**. Only "passed" makes Gen-3 eligible for anything further.

The gate is **not made** if any of these holds:

- a run root does not hold the 270 expected episodes (seeds 101-130 once per task), each finished normally, each
  written by the Gen-3 program (`3450d61bfd17`) and each recording the `CODE_COMMIT` of this file;
- a job that contributed episodes ran on a node other than `gpu-1-vm`, or its server log shows a vLLM version other
  than 0.34.0 or thinking not switched off;
- a raw reply of either run contains `<think>` or `</think>`;
- an episode has no readable `steps.jsonl`, or no step with a prompt;
- a pair of episodes of a same-text task differs first in the prompt (then the run was not made with the text
  registered here);
- the knowledge-file copies in a Gen-3 run root are not those of the Gen-1 run roots;
- the independent recomputation (below) still disagrees with the script after one correction;
- the two jobs have not both finished by the cut-off, 2026-12-17 00:00 Taipei (the end of 2026-12-16).

If more than 5% of the steps of either run are invalid replies (the limit of `EXTENSION-MODELS.md` and
`EXTENSION-NEWTASKS.md`), G1 and G2 are still computed and reported for the record, the result is called **not
interpretable**, and it is treated as failed: the script writes the outcome "not interpretable (treated as failed)"
and never "passed" for such runs.

A job that stops early (non-zero exit, time limit, node failure) or that exits at its start because the GPU is in
use is resubmitted with the same job name, node and run root (A7; `RESUME=1`) after a new yes of the account owner;
finished episodes are kept, and the results file lists every job that contributed episodes. No job is run again
because of a score, and no stored Gen-0 or Gen-1 job is repeated as part of this file. A run that is void for
another reason above is not repeated.

## Reported next to the gate (descriptive, fixed now)

All of it is printed by `summarize_gen3_gate.py`:

- Per model and task: successes and layout scores of Gen-0, Gen-1 and Gen-3, and Gen-3 minus Gen-1.
- The same difference summed over the five position tasks and over the four same-text tasks, per model.
- Gen-3 minus Gen-1 per model and over both models, with and without the one cell that has the largest absolute
  difference.
- The number of model-task cells in which Gen-3 is above, equal to and below Gen-1 (layout scores), for the ten
  position cells and the eight same-text cells.
- Gemma-4-E4B-it stick-push under Gen-3 and Gen-1. It is not a gate condition; it is the task and model where the
  tool wording of the new line is seen most often (275 recorded position-stage steps).
- For each of the 540 pairs (Gen-3 episode, stored Gen-1 episode on the same task and seed), what differs first: the
  prompt, or the reply to an identical prompt; and per task the number of seeds solved under one program only.
- The share of invalid replies of each Gen-3 run.
- The reading of two cells that is fixed below.

Anything else computed from the Gen-3 episode files is labelled post hoc in the results file and cannot change the
outcome. This includes any re-reading of the replies under another parser.

## Recorded before the runs

- **Run-to-run variation exists for at least one model, and its size here is not known.** The stored candidate-a
  and candidate-b runs (both on `gpu-1-vm`) have the same text on the four approach tasks up to the first step of a
  later stage. Their first prompt is identical in 120 of 120 pairs for each model, and a pair can show a difference
  between two runs only up to its first prompt difference. First difference by pair (Slurm job 8506):
  Qwen3.5-9B identical throughout 21, prompt 99, reply to an identical prompt 0; Gemma-4-E4B-it identical 29, prompt
  52, reply to an identical prompt 39, of which 8 are at the first reply. So for Gemma-4-E4B-it two runs of one
  input did not always agree, 39 is a lower bound, and the source is not known; for Qwen3.5-9B no such difference
  was seen. On the four same-text tasks Gen-3 minus Gen-1 therefore includes any run-to-run variation, and it
  enters G1. This is accepted now: the gate is not changed after the result is seen, whichever way it falls.
- **Reading of two cells, fixed now** (raw counts out of 30; no test; written into the results file whatever the
  outcome; not a gate condition). The counts halfway between Gen-1 and candidate b are 14 for Qwen3.5-9B
  button-press-topdown (4 and 24) and 10 for Gemma-4-E4B-it drawer-close (6 and 14). If Gen-3 has at least 14 on
  the first and at least 10 on the second: "the position line alone reproduces at least half of candidate b's gain
  on both cells (design seeds)". If it has fewer on both: "the position line alone does not reproduce half of
  candidate b's gain on either cell; the final-stage line, the two lines together, or run-to-run variation is not
  excluded". Otherwise: "mixed", with both counts.
- **Stick-push.** The first prompt is Gen-1's. For Qwen3.5-9B the text can differ only in episodes that reach the
  position stage, which under Gen-1 was rare (23 of 722 steps), so its score is expected at or near Gen-1's 8/30
  (the same value passes). G2 can fail through those episodes, or through run-to-run variation if Qwen3.5-9B has
  any.

## What follows

- **Passed:** Gen-3 becomes eligible for one evaluation on tasks outside the nine (the 27 tasks of
  `EXTENSION-NEWTASKS.md`). That run needs its own registration, committed before it starts, and its own yes; it is
  not decided here. Its registration has to use all 27 tasks, with no subset chosen from the known counts, and the
  nodes of the Gen-0 and Gen-1 runs on those tasks (Qwen3.5-9B on `gpu-8-vm`, Gemma-4-E4B-it on `gpu-1-vm`).
  `EXTENSION-NEWTASKS.md` allowed a further program version only through an amendment committed before its success
  counts were read; they have been read. A Gen-3 run on those tasks is therefore not part of that extension: it
  would be a new comparison, registered with the Gen-0 and Gen-1 results on those tasks already known, and
  described as such.
- **Failed, not interpretable or not made:** Gen-3 is not run anywhere else.
- Either way, Gen-3 is the only candidate. No other program version is run on seeds 101-130 after these two jobs,
  and the Gen-0 against Gen-1 results and their readings do not change.

## What will not be claimed

- A passed gate does not show that Gen-3 is better than Gen-1. Seeds 101-130 are the seeds on which the position
  line was picked out of candidate b, the scores hold run-to-run variation, there are 18 layouts per task, and no
  test is made. No count is read as 30 independent observations.
- A passed gate does not show that the position line explains candidate b's gain, and a failed or not-made gate does
  not show that the position line is harmful.
- The same-text tasks are not evidence for or against the new line; they are in G1 because the rule counts them.
- Nothing is said about which part of the line matters: the signs and the order of the two names change together.
- Nothing is said about other models, other tasks or other layouts.
- In a report or on a slide a number of this gate is described as a screen on the design seeds 101-130 without a
  test, and a pass as "passed the screen on its design seeds".

## Order of reading

1. While the jobs run: Slurm state, the number of episode folders, the hash and commit fields of the first
   `meta.json`, and error lines of the logs. No success field is read; the episode lines of the job logs,
   `aggregate.json` and `summary_*.tsv` are not opened.
2. After both jobs have finished, before any score: state and node of every job from the Slurm accounting; the vLLM
   version and the non-default arguments line of the server logs (compared with the logs of jobs 8385 and 8386);
   and from the episode files without a success field: 270 episodes per job, all finished normally, program hash,
   `code_commit`, the settings in `meta.json`, the number of invalid replies, the number of replies that contain
   `<think>` or `</think>`, and the names of the knowledge-file copies. After a resubmission the same lines are
   read for every job that contributed episodes. If this step shows a condition listed under "Outcomes", the
   outcome is "not made", step 3 is not run, and no success count of these runs is read or reported. Apart from
   the port and the served model name, the non-default argument lines are expected to equal those of jobs 8385 and
   8386, because the job script is the same; any other difference is listed in the results file and put to the
   account owner before step 3.
3. `summarize_gen3_gate.py --runs runs --expect-commit <CODE_COMMIT> --out gen3_out` on the cluster, once for the
   pair of complete runs; it is run again only under step 4, and then the first output is kept next to the second.
   Its printed output and `gen3_out/gen3_gate.json`, `gen3_dev.csv` and `gen3_vs_gen1_episodes.csv` are the result.
   The script computes everything before it prints or writes anything about the gate, and makes no gate where it
   finds a condition of "Outcomes" that it can see (completeness, program hash, commit, steps files, the same-text
   prompt difference). Exit code 1 means "not made"; 0 means passed, failed or not interpretable.
4. The scores, the gate and the episode comparison are recomputed independently from the episode files before the
   results file is written, by code written for that purpose that imports neither the gate script nor
   `summarize_gen2.py`. If the two disagree, both are reported, the one that is wrong is corrected, both are run
   again on the same files, and the outcome is read from the corrected pair.

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw.py` (Gen-0; cluster and commit `f3e39d1`, not on `main`) | `88c72993b4fc` |
| `mw_feedback/*.py` and `knowledge_mw/*.json` (cluster; names and contents hashed together) | `248deefa5ea5` |
| `run_vllm_meta.py`, the copy that runs (cluster; the file of commit `6909491`) | `098bf0e319d6` |
| `run_vllm_meta.py` in the commit that adds this file (not run) | `72965e530af4` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `mw_env.py` (cluster) | `f7477fd3bf02` |
| `summarize_gen2.py` (imported by the gate script) | `02238a9749c8` |
| `fresh_layout_seeds.py` (the layout of a seed; imported by `summarize_gen2.py`) | `79f4e4216518` |
| `replay_feedback.py` (with `--expect position`) | `36b633da288a` |
| `summarize_gen3_gate.py` | `d61ccebf9a8c` |
