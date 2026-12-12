# Gen-2 and the fresh-layout retest: protocol

Written on 2026-12-11 before any of the runs below started. Results go in `README.md` in this folder.

## What is being tested

1. **Gen-2.** Gen-1 states each signed gap as `<mover> is <mover - reference> from <reference>`
   ("The hand is +0.07 in x ... from stick_pos"). The sign is the opposite of the way the mover has to go.
   On stick-push (facts, seeds 101-130) Qwen3.5-9B went from 19/30 under Gen-0 to 8/30 under Gen-1, and its
   first move reached the stick in 4/30 episodes instead of 18/30. Gen-2 states the same gap from the mover's
   side, `<reference> is <reference - mover> from <mover>` ("stick_pos is -0.07 in x ... from hand_pos").
   Nothing else in the text changes, and the planner is untouched.
2. **Gen-0 vs Gen-1 vs Gen-2 on layouts none of them was developed on.** The Gen-1 redesign was derived from
   failures on seeds 101-130 and was then evaluated on the same seeds.

## Why "new seeds" is not enough

`reset(seed)` picks one of 50 fixed layouts per task, and the pick depends on the seed alone
(`fresh_layout_seeds.py`). Seeds 101-130 cover 18 distinct layouts. Of seeds 201-230, 15 select a layout that
seeds 101-130 already used. The retest therefore uses the 32 seeds from 201 upward that each select a different
one of the 32 layouts never used by seeds 101-130:

`201 202 204 205 206 209 218 219 222 223 233 235 237 238 239 247 248 251 253 256 257 258 267 270 282 283 300 307 311 326 355 360`

## Programs

| Name | File | sha256 (first 12) |
|---|---|---|
| Gen-0 | `feedback_mw.py` (branch `waitingweng/initial`, as on the cluster) | `88c72993b4fc` |
| Gen-1 | `feedback_mw_gen1.py` | `5356fb6a3d51` |
| Gen-2 candidate a | `feedback_mw_gen2a.py`: new direction on the approach line only | `1b41d418ffac` |
| Gen-2 candidate b | `feedback_mw_gen2b.py`: new direction on every signed state line | `9e05274aabc2` |

`replay_feedback.py` replays the 540 recorded Gen-1 episodes (11,840 steps) through each candidate: the text differs
from Gen-1 on the state line only, and the signed triple is Gen-1's negated. Candidate a is byte-identical to Gen-1
on the five tasks that have no approach stage.

## Checks done before the GPU runs (no GPU; Slurm job 8388)

- `replay_feedback.py --expect approach|all`: both candidates pass on the 540 recorded Gen-1 episodes.
- `fresh_layout_seeds.py --verify` on the nine tasks: development seeds with the same predicted layout start
  identically, and no fresh seed shares a start observation with a development seed. Seven tasks show 32 distinct
  start observations for the 32 fresh seeds; drawer-open and drawer-close show 30.
- Following its own suggested action (no LLM), each of the four programs solves 32/32 fresh seeds on each task.

## Runs

All runs: facts level, `enable_thinking=false`, temperature 0, 30 steps, `run_vllm_eval.sbatch`, one GPU each.
Models: `Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it`. Tasks (the nine Gen-1 was run on): reach, hand-insert,
assembly, push, button-press-topdown, drawer-open, door-open, stick-push, drawer-close.

**Development seeds 101-130** (choose the Gen-2 candidate; these seeds stay development data)

| Run | Program | Tasks | Episodes per model |
|---|---|---|---|
| D-b | candidate b | all nine | 270 |
| D-a | candidate a | hand-insert, assembly, push, stick-push (the tasks with an approach stage) | 120 |

**Fresh-layout seeds** (the retest; 32 episodes per task, 288 per model and program)

| Run | Program |
|---|---|
| F-0 | Gen-0 |
| F-1 | Gen-1 |
| F-2 | Gen-2, the candidate chosen below; submitted only if it passes the gate |

## Rules fixed in advance

- **Choosing Gen-2.** Score each candidate by its successes on the development seeds over the nine tasks and both
  models (540 episodes). For candidate a, the five tasks without an approach stage take Gen-1's recorded counts,
  because its text there is identical. The higher score is Gen-2. If the scores differ by 5 episodes or fewer,
  candidate b is Gen-2, because it uses one direction on every line.
- **Gate for the fresh seeds.** Gen-2 is run on the fresh seeds only if, on the development seeds, Qwen3.5-9B
  stick-push is at least 15/30 (Gen-0 19, Gen-1 8) and the 540-episode score is at least Gen-1's 210. If the gate
  fails, F-2 is not run and Gen-0 vs Gen-1 is reported alone.
- **No further edits.** After F-0 and F-1 start, no program is changed on the basis of fresh-seed results. Any
  later version needs layouts outside both seed sets.
- **Analysis.** Per model, the 288 episodes are paired by task and seed. Reported: successes per program and task,
  and an exact two-sided McNemar test for Gen-1 vs Gen-0, Gen-2 vs Gen-1 and Gen-2 vs Gen-0, with no correction
  for the number of tests. The two models are not pooled.
- **Reading the result.** The fresh-seed numbers answer whether the Gen-1 and Gen-2 text changes help on unseen
  layouts of the same nine tasks. They say nothing about unseen tasks: every task here has its own learned
  knowledge file.

---

## Amendment 1 (2026-12-11, about 09:35 UTC)

Written after an independent review of this protocol, while job 8389 (D-b, Qwen3.5-9B) was running. The only
results seen at this point were the first four reach episodes of that job (all solved, in 4 to 5 steps). No other
D-a, D-b or fresh-seed result had been read. Where this amendment and the text above differ, the amendment applies.

**A1. What the Gen-1 data show, and what Gen-2 tests.** On stick-push with Qwen3.5-9B, the first commanded x, y was
within 0.02 of `stick_pos` in 18/30 episodes under Gen-0 and 4/30 under Gen-1; it stayed within 0.02 of the hand's
own x, y in 11/30 and 25/30. That is all the data show: under the Gen-1 line the model stopped going to the stick.
They do not show that the model read the sign as a direction. The other tasks with an approach stage did not show
the drop (first move to the object under Gen-1: hand-insert 26/30, assembly 30/30). "The sign direction is the
cause" is the hypothesis Gen-2 tests. Predictions, recorded before the results:

- If the sign direction is the cause, both candidates bring the first move back to the stick (toward 18/30) and
  stick-push success recovers.
- If the cause is something else in the signed line (for example, any signed triple stops the model from copying
  `stick_pos`), both candidates stay near Gen-1 (first move 4/30, success 8/30) and the gate fails.
- The two candidates have the same approach line, so their stick-push first moves should agree up to rerun noise.
- Gemma-4-E4B already went to the stick in 30/30 first moves under Gen-1, so Gen-2 cannot help it through the
  first move. Any Gemma change under candidate b comes from the later lines.

**A2. Development seeds are counted by layout.** Seeds 101-130 are 18 layouts per task (one layout has 5 seeds, two
have 3, four have 2), and seeds on the same layout are near-copies: under the same program and model their outcomes
agreed in 176 to 178 of 180 pairs. The score of a program on a task is therefore the sum over the 18 layouts of
(successes on that layout / seeds on that layout), from 0 to 18; a model's score is the sum over the nine tasks
(0 to 162), and the selection score is the sum over both models (0 to 324). Reference values: Gen-0 104.5, Gen-1
123.0; Qwen3.5-9B stick-push Gen-0 12.3, Gen-1 5.3. The rules become:

- *Choosing Gen-2:* the candidate with the higher selection score; if the two differ by 3.0 or less, candidate b.
- *Gate:* Qwen3.5-9B stick-push at least 9.0 of 18, and selection score at least 123.0 (equal passes).
- The rules are applied only when all runs of both candidates have finished (candidate a: 240 episodes run, 300
  taken from Gen-1's record). The original raw-count rules (540 episodes, band of 5, stick-push 15/30, total 210)
  are evaluated as well and any disagreement between the two versions is reported.
- The gate is a screening rule, not a test. If the two models move in opposite directions, that is reported; it
  does not change the gate.
- Candidate a's five tasks without an approach stage are Gen-1's earlier runs, not reruns, so the a-versus-b
  difference on those tasks includes rerun noise. Candidate b minus Gen-1 is reported separately for those five
  tasks and for the four approach tasks.
- Candidate a states gaps in both directions inside one episode on the four approach tasks (new direction in the
  approach stage, Gen-1's direction afterwards). Candidate b uses one direction throughout.

**A3. Order.** The choice of candidate and the gate result are committed to this branch before any F-0 or F-1
result is read.

**A4. Analysis of the fresh-layout runs.** Kept: the exact two-sided McNemar test per model on the paired
(task, seed) episodes. Added:

- Primary comparisons are Gen-1 vs Gen-0 and Gen-2 vs Gen-1, per model: four tests. Holm-adjusted p-values are
  reported next to the raw ones. Gen-2 vs Gen-0 is descriptive.
- A layout is the independent unit (one seed per layout, the same layout index on all nine tasks). For each model
  and comparison, the number of tasks solved per layout (0 to 9) is compared with an exact two-sided sign-flip test
  over the 32 layouts. Where this test and McNemar disagree at 0.05, the difference is described as not established.
- Per task: successes, the two discordant counts and the number of pairs. Opposite effects on different tasks are
  shown, not pooled away.
- Every table states how many episodes it covers; a run root with missing or unexpected seeds, or with a program
  hash other than the one in the Programs table, is reported and not used.
- Drawer-open and drawer-close show 30 distinct start observations for the 32 fresh layouts (17 for the 18
  development layouts): at the three decimals shown, two layouts coincide.

**A5. What "fresh" means.** The 32 layouts are not used by seeds 101-130, the seeds on which the Gen-1 text was
designed and on which the Gen-2 candidate is chosen. They are not new to the program: seeds 1-100, which the
program's own no-LLM benchmark used while the planner was developed, select 28 of the 32 (only seeds 205, 219, 282
and 300 select a layout that no seed from 1 to 130 uses). All three programs share that planner, the knowledge files
and the instruction text, so this bears on the absolute success rates of all three alike and not on the comparison
between their texts. The phrase "layouts none of them was developed on" in the first section is withdrawn; the
retest is on layouts not used for the text design. Results do not extend to other layout pools or to other tasks.

**A6. What the "facts" level is in each program.** Gen-0 gives an unsigned horizontal distance and a signed height
difference. Gen-1 and Gen-2 give a signed gap on each axis, which the observation would also let the model compute.
Measured on the recorded Gen-1 states, the candidate-b triple equals the direction level's "Next: move the hand by"
vector on 100% of reach steps, 78% of place steps and 47% of door-open position steps, and on 0% of approach and
carry steps; Gen-1's triple is the same vector negated. So Gen-0 vs Gen-1 is a change in what is stated (signs per
axis), and Gen-1 vs Gen-2 is the same numbers stated in the other direction. The write-up will name the three as
three versions of the facts text and will not treat "facts" as one fixed level across them. One note template that
is a command ("carry it at z ... or higher"; 0.3% of recorded steps) is the same in Gen-1 and Gen-2.

**A7. Failed jobs.** A job that stops early is resubmitted with the same run root, program and seeds; finished
episodes are kept and the evaluator refuses a run root whose finished episodes hold other seeds.
