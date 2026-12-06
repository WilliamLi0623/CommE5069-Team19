# Multi-task distillation baseline: results

A finished, pre-registered experiment: does a Qwen3-1.7B student fine-tuned on demonstrations of a scripted
expert (8 training tasks) do better than the same Qwen3-1.7B without training on 10 LLF-Bench MetaWorld
tasks it never saw? It does not: on the registered primary analysis the student is worse.

Contents: [1 Result](#1-result) | [2 Experiment](#2-what-the-experiment-was) |
[3 Descriptive results](#3-descriptive-results) | [4 Episodes](#4-what-happened-in-the-episodes) |
[5 Limits](#5-how-to-read-these-results) | [6 Checks](#6-checks-that-passed) | [7 Reproduce](#7-reproduce)

Words used: the **student** is the fine-tuned Qwen3-1.7B (arm folder `expert-mt-q17`); **untrained** is the
original Qwen3-1.7B (`base-q17`); the **scripted expert** is a hand-written program that reads simulator
internals (so it knows more than any model sees); an **instance** is one episode seed (object and goal
positions); a **pair** is one instance run once by each arm; an episode has at most 30 steps and stops at the
first success; the **verified write-up** (also "verified analysis") is an unpublished internal write-up of the
experiment, with the success-count recounts of three independent verifiers and separate behaviour analyses; it is not in this repository and is available from
the author; an **invalid action** is a step where no usable `Action:` line was found even after one retry
(the system then executes a random action, the "random fallback"). Statements marked "verified analysis, not
recomputed here" come from that write-up and could not be checked from the files in this repository.

## 1. Result

**Registered primary outcome (10 held-out tasks, 30 instances each, 300 pairs):** the student succeeded in
61/300 episodes and the untrained model in 83/300. The two arms differed on 66 pairs: 22 only the student
succeeded, 44 only the untrained model succeeded; exact two-sided McNemar p = 0.0092, so the registered test
passes and the direction is that the student is worse. The task-level sign test (each task is one unit; only
tasks with a winner count) gave 3 tasks where the student has more successes, 3 ties and 4 tasks where it has
fewer; with 7 non-tied tasks the test is valid (at least 6 are required) and gives p = 1, so it does not pass.
Source: [tables/paired_tests.csv](tables/paired_tests.csv) rows `registered-primary`.

| Item | Student | Untrained | Only student | Only untrained | Both | Neither | p (exact, two-sided) | Wilson 95% interval of each rate |
|---|---|---|---|---|---|---|---|---|
| Held-out, 300 pairs | 61/300 | 83/300 | 22 | 44 | 39 | 195 | 0.00921 | student [0.162, 0.253]; untrained [0.229, 0.330] |
| Task-level sign test, 10 tasks | 3 tasks ahead | 4 tasks ahead | 3 ties | | | | 1 | 7 non-tied tasks, so the test is valid |

Difference in success rate (student minus untrained): -0.073, Newcombe-style 95% interval [-0.126, -0.020].
This interval treats the 300 pairs as independent, which they are not (30 instances per task), so it is too
narrow; read it together with the task-level test (limit 6 in [section 5](#5-how-to-read-these-results)).

**Pre-registered conclusion row: "student worse".** The sentence the pre-registration allows for this row,
translated from the Chinese original of the pre-registration (an unpublished internal document, not in this
repository): *On tasks it has not seen, this student is worse than the untrained 1.7B (fine-tuning damaged
the original ability).* The row also asks that the format-failure rate and the share of random-fallback steps
be reported next to it, to see whether the output format broke; they are in [section 4](#4-what-happened-in-the-episodes).
The pre-registration forbids explaining the gap by "the tasks were too hard", and forbids, for every row, any
sentence of the form "the feedback program is better or worse than distillation".

| Can say | Cannot say |
|---|---|
| On the 10 held-out tasks, this student succeeded less often than the untrained 1.7B (61/300 against 83/300; the registered exact McNemar test gives p = 0.0092). The registered sentence is: on unseen tasks this student is worse than the untrained 1.7B (fine-tuning damaged the original ability). | More than the registered sentence says. This README's own reading of limit 6: the task-level sign test did not pass (3 ahead, 3 ties, 4 behind, p = 1), so read the registered sentence as covering these 10 tasks, not tasks in general. |
| | A mechanism. The parenthesis "fine-tuning damaged the original ability" is the registered wording; the records only show fewer successes on these 300 pairs and the behaviour described in section 4. No test isolates a mechanism. |
| | That the gap is caused by task difficulty (forbidden), or by the untrained model's format failures (see section 4: its invalid actions do not occur in the tasks where it had more successes than the student). Whether the student's one-line replies, which differ from what the prompt asks, contribute to the gap was not separated and not tested (limit 3 in section 5). |
| | Anything about a feedback program compared with distillation. No program arm was run in this batch; nothing is concluded about the program side. |
| | That distillation does not work in general, or with more or different data. One student, 283 training conversations, 8 tasks, one-line replies (section 5). |

**Applies to every row:** the conclusion is limited to this model, these demonstrations, this evaluation
(condition `none`, temperature 0, at most 30 steps) and these tasks.

### Counts per held-out task (30 pairs each)

Source: [tables/cells.csv](tables/cells.csv), [tables/paired_tests.csv](tables/paired_tests.csv). A task is a
"win" when the student has more successes than the untrained model on it. The p value per task is
descriptive (exact two-sided McNemar on that task's 30 pairs; the 30 instances of one task are not independent).

| Task | Group | Student | Untrained | Only student | Only untrained | Task result | p (descriptive) |
|---|---|---|---|---|---|---|---|
| push | near | 0/30 | 0/30 | 0 | 0 | tie | 1 |
| faucet-close | near | 0/30 | 8/30 | 0 | 8 | loss | 0.0078 |
| window-close | near | 28/30 | 29/30 | 1 | 2 | loss | 1 |
| door-unlock | near | 17/30 | 14/30 | 10 | 7 | win | 0.6291 |
| button-press | near | 1/30 | 15/30 | 1 | 15 | loss | 0.0005 |
| pick-place | far | 0/30 | 0/30 | 0 | 0 | tie | 1 |
| box-close | far | 0/30 | 0/30 | 0 | 0 | tie | 1 |
| dial-turn | far | 9/30 | 3/30 | 7 | 1 | win | 0.0703 |
| peg-unplug-side | far | 1/30 | 0/30 | 1 | 0 | win | 1 |
| drawer-close | far | 5/30 | 14/30 | 2 | 11 | loss | 0.0225 |
| **All 10** | | **61/300** | **83/300** | **22** | **44** | 3 wins, 3 ties, 4 losses | 0.00921 |

![Held-out tasks: success rate per task for the untrained model and the student, 30 instances each, with exact 95% intervals. The student is behind on faucet-close, button-press and drawer-close and ahead on dial-turn and door-unlock; four tasks are at or near zero for both.](figures/heldout_by_task.svg)

![Held-out tasks: instances where only the untrained model or only the student succeeded, per task and pooled (44 against 22 over 300 pairs).](figures/paired_discordance.svg)

The loss is concentrated in a few tasks: button-press (-14 successes), drawer-close (-9), faucet-close (-8),
window-close (-1); the gains are dial-turn (+6), door-unlock (+3), peg-unplug-side (+1). This is a description
of the counts, not a cause.

## 2. What the experiment was

**Student and data.** Qwen3-1.7B (revision `70d244cc...`, see [configs/mt-distill](../../configs/mt-distill)) was
fully fine-tuned on 315 conversations (1,813 assistant turns) of a scripted expert on 8 training tasks (reach,
button-press-topdown, faucet-open, window-open, door-lock, plate-slide, coffee-push, basketball): 40 demonstrations
per task, 35 kept for plate-slide (5 identical transcripts were kept once). Of the 315, 283 conversations (1,617
examples) were used for training and 32 (196 examples) for validation. Every training reply is one line
`Action: [x, y, z, g]` with no reasoning. 2 epochs, 204 optimizer steps, learning rate 1e-5, batch 4 with
gradient accumulation 4; validation loss 1.8129 before and 0.0267 after. One training run, one seed (job 8310).
Everything is in [configs/mt-distill/README.md](../../configs/mt-distill/README.md).

**Arms.** The student (job 8311) and the untrained Qwen3-1.7B (job 8312) were evaluated with the same prompt
(per task, identical for both arms), condition `none` (no hint, no feedback), temperature 0, at most 30 steps,
at most 512 reply tokens, thinking disabled. The prompt asks for at most two sentences of reasoning and then an
`Action:` line; the student, trained on one-line replies, writes only the line.

**Roles.**

| Role | Tasks | Instances | Make seed | Registered use |
|---|---|---|---|---|
| heldout | near: push, faucet-close, window-close, door-unlock, button-press; far: pick-place, box-close, dial-turn, peg-unplug-side, drawer-close | 30 per task, 300 pairs | 66200 + task index | primary analysis, near/far split |
| intask | the 8 training tasks | 10 per task (plate-slide 8 in the analysis), 78 pairs | 66300 + task index | descriptive: shows that training worked |
| stage2 | pick-place, push | 50 per task, 100 pairs | 44040 | descriptive, no test and no conclusion |

The held-out tasks were never used in training or in model selection. "Near" tasks are held-out tasks whose
objects and layout are close to those of a training task; "far" tasks are not (the split was fixed before the run).
The stage-2 instances are the ones used by stage 2 of the G1 batch ([../g1-batch/README.md](../g1-batch/README.md));
their make seed differs from the held-out one, so the two roles must not be pooled. Two intask episodes
(plate-slide, seeds 66309 and 66315) are left out of every analysis because their first observation equals a
training one; this is the inclusion rule of the registered analysis script.

**Pairing.** Every instance (episode seed) was run once by each arm. The first observation and the system prompt
are identical in all 480 pairs (478 after the two dropped episodes). All tests are paired on the instance.

**Registered tests and decision rules** (the pre-registration, an unpublished internal document, not in this
repository; stated as in the verified write-up). The primary analysis has two parts on the 300 held-out pairs: (1) an
exact two-sided McNemar test per episode, passing when p < 0.05; (2) a task-level sign test over the 10 tasks,
exact two-sided, passing when p < 0.05, valid only with at least 6 non-tied tasks. A decision table maps the
outcomes to one row each (clear gain; gain only on near tasks; per-episode pass without task-level pass in the
good direction; task-level pass without per-episode pass; no gain; both pass in opposite directions; student worse).
The row "student worse" applies when McNemar passes with the student worse, or the sign test passes with the student
worse, and the other test is not "passes with the student better". Here McNemar passed with the student worse and
the sign test did not pass, and no other row's condition holds (for example the near-task McNemar is also in the
bad direction: 12 : 32, p = 0.00366). Intask, stage2 and everything else except the registered near/far split are descriptive.

**Code.** Code manifest sha256 `b132b727ae6a0508c74c293036ee89cf27a7b2151572dbd879f808a2b2997c02` (105 files); all
three jobs ran this tree. The training script, the data builder and the registered analysis script are not copied into
this repository (they import modules of the experiment tree and need torch); their sha256 lines are in
[configs/mt-distill](../../configs/mt-distill).

## 3. Descriptive results

All of this section is descriptive. Source: [tables/cells.csv](tables/cells.csv),
[tables/paired_tests.csv](tables/paired_tests.csv).

**Near and far held-out tasks** (pre-registered split; per-group McNemar descriptive here).

| Group | Pairs | Student | Untrained | Only student : only untrained | p (exact) | Tasks ahead / ties / behind |
|---|---|---|---|---|---|---|
| near | 150 | 46 | 66 | 12 : 32 | 0.003658 | 1 / 1 / 3 |
| far | 150 | 15 | 17 | 10 : 12 | 0.8318 | 2 / 2 / 1 |

Difference near -0.133 [-0.216, -0.048], far -0.013 [-0.078, +0.051] (Newcombe-style, same caveat as above). No
difference was detected on the far tasks.

**Same tasks, new instances (intask).** The student succeeded in 74/78 episodes and the untrained model in 17/78
(only student 57, only untrained 0, p = 1.388e-17; task level 8 wins, 0 ties, 0 losses, sign test p = 0.0078;
difference +0.731 [+0.607, +0.812]).

| Task | Student | Untrained | n |
|---|---|---|---|
| reach | 10 | 6 | 10 |
| button-press-topdown | 9 | 0 | 10 |
| faucet-open | 10 | 3 | 10 |
| window-open | 10 | 5 | 10 |
| door-lock | 10 | 3 | 10 |
| plate-slide | 8 | 0 | 8 |
| coffee-push | 7 | 0 | 10 |
| basketball | 10 | 0 | 10 |
| **All 8** | **74** | **17** | **78** |

This shows that training worked on the training tasks. It does not show generalisation. (The scripted expert
solved these 78 instances 78/78: verified analysis, not recomputed here.)

**Stage 2 (Pick-place and Push, 50 instances each).** Both arms succeeded in 0/100 episodes (0/50 in each of the
two tasks), so every pair is a tie; no test and no conclusion, as registered. For orientation only, the G1 batch
([../g1-batch/README.md](../g1-batch/README.md)) had the 27B model at 20/50 with nothing added (A), 49/50 with the hint alone (B) and 50/50 with the hint plus G1 (C) on Pick-place, and
at 9/50 (A), 30/50 (B) and 34/50 (C) on Push, and the 1.7B arm of that batch at 0/50 in every cell; those numbers are taken from
that README and are not recomputed here. They are not a comparison of two approaches, for four reasons: (a) model size
differs (27B against 1.7B); (b) the hint and G1 were tuned on stage-1 instances of these two tasks, while the student
never saw these tasks, so the sides are not symmetric; (c) the 27B with the hint is at the ceiling on Pick-place and
cannot separate its own conditions; (d) the untrained 1.7B is at the floor on both tasks (0/50), so this cell carries
no information about the arms. Re-running the untrained model on these 100 instances again gave 0/50 and 0/50,
as in job 8295 of the G1 batch (verified analysis, not recomputed here: the first-step prompts were word for word the
same, and replies differed somewhere in 17 Pick-place and 2 Push episodes at temperature 0).

**Sensitivity to the success definition.** In 3 student episodes of peg-unplug-side (seeds 66209, 66211, 66249) the
environment's internal success flag was true at some step while the recorded `success` field is false, and the
episode ran all 30 steps (the untrained arm has no such episode). Counting the internal flag instead of the registered
field gives the student 64/300 (only student 25, only untrained 44), exact p = 0.02949 (same direction), and the same
task-level result (3 / 3 / 4, p = 1) ([tables/paired_tests.csv](tables/paired_tests.csv), status
`descriptive-sensitivity`). The registered field is used everywhere else.

![Success rate per role for the untrained model and the student: held-out 83/300 and 61/300; training tasks on new instances 17/78 and 74/78; stage 2 0/100 for both.](figures/success_by_role.svg)

## 4. What happened in the episodes

All of this section is descriptive. Counts come from [tables/behaviour.csv](tables/behaviour.csv) and
[tables/cells.csv](tables/cells.csv) (definitions in [scripts/mt-distill/README.md](../../scripts/mt-distill/README.md))
unless marked "(verified analysis, not recomputed here)". Sentences marked "interpretation" are readings of the counts that
were not tested.

**Format failures are not in the tasks where the untrained model had more successes** (this is the format-failure report the registered row asks for; a reading of the counts, not tested).

| | Untrained | Student |
|---|---|---|
| Invalid steps, held-out | 233 of 7,024 steps (3.3%); far tasks 223 of 4,092 (5.4%), near tasks 10 of 2,932 (0.3%) | 0 of 7,707 |
| Invalid steps, intask / stage2 | 60 of 1,986 / 180 of 3,000 | 0 of 543 / 0 of 3,000 |
| Held-out episodes in which all 30 steps were random fallback | 7 of 300 (pick-place 4, box-close 3) | 0 |
| Successful episodes that contain an invalid step | 0 of 83 held-out, 0 of 17 intask | 0 of 61, 0 of 74 |

The 233 held-out invalid steps are of two kinds. 143 steps (pick-place 123, door-unlock 10, peg-unplug-side 10): the reply
contains `Action: [...]` in the middle of a sentence, not at the start of a line. 90 steps (all in box-close, 3 episodes
of 30 steps): `Action:` is at the start of a line but the bracket holds three numbers with no commas. The format was
retried once before each of them. These are format problems, not movement failures (interpretation). The untrained model
had more successes than the student in faucet-close, button-press, drawer-close and window-close (on window-close only
29 against 28), and it has 0 invalid steps in each of those four tasks. Its invalid steps are in pick-place and box-close (where both arms have 0 successes), door-unlock (where the
student is ahead, 17 against 14) and peg-unplug-side. So the untrained model's 83/300 does not come from random
actions, and its format failures do not account for the student's deficit (a reading of the counts; no test).

**Reply form.** The student's replies are one line `Action: [x, y, z, g]` in 7,707 of 7,707 held-out replies; none of the
untrained model's 7,260 held-out replies is only an action line (it writes reasoning first). The same system prompt asks for
at most two sentences of reasoning, so the student's output differs from what the prompt asks (the training replies had no
reasoning; limit 3 in section 5). Gripper value g of valid held-out steps: the untrained model uses only 0 (888 of 6,791)
and 1 (5,903); the student uses g < 0 in 1,818 of 7,707 steps (23.6%), 0 in 1,920, a value between 0 and 1 in 983 and
1 or more in 2,986. The training demonstrations themselves contain g outside [0, 1] in 714 of their 1,813 turns (the pre-registration, an unpublished internal document, which recomputed it from the training file before the run; not recomputed here). Interpretation, not tested: the student's negative g may come from the demonstrations. How the environment treats g < 0 was not checked (unverified).

**The student's first valid action matches the first-step pattern of a training task** (descriptive; the reading that the student applies that task's rule was not tested). Counts below are first valid actions
of the 30 held-out episodes of a task, relative to positions in the first observation (probe definitions in the scripts
README, tolerance 0.02). Which training task a pattern comes from, and the demonstration counts, are from the verified analysis.

| Held-out task (student / untrained successes) | First valid action of the student (this table, recomputed) | Matching training pattern (verified analysis, not recomputed here) |
|---|---|---|
| faucet-close (0/30 / 8/30) | z offset +0.13 above the faucet in 30/30, g > 0 in 30/30, x offset below -0.02 in 26/30; untrained 0/30 on the offset | the training task faucet-open: its 40 demonstrations start at (-0.04, 0, +0.13) from the faucet; the faucet-close expert starts at (+0.04, 0, +0.13) |
| door-unlock (17/30 / 14/30) | hand position + (0, -0.1, +0.1) with g < 0 in 29/30; untrained 0/30 | the first step of door-lock demonstrations (40/40); the door-unlock expert starts with g = +1 and z lower |
| button-press (1/30 / 15/30) | button position + (0, 0, +0.1) with g > 0 in 30/30; untrained 0/30 | the first step of button-press-topdown demonstrations (40/40) |
| window-close (28/30 / 29/30) | window position + (0, 0, +0.1) in 27/30; untrained 0/30 | the button-press-topdown template, not the window-open one (0/30 match window-open) |

Interpretation, not tested: on faucet-close the student applies the faucet-open rule, and it then mostly repeats
the previous action: all 30 student episodes ran 30 steps (the untrained model: 22 of 30) and 751 of 870 consecutive valid pairs repeat
the previous action (86.3%); the last unchanged action lasts a median of 25 steps, range 21 to 28 (verified analysis, not recomputed here); in 27 of 30 episodes the faucet ended moved in the direction opposite to closing (verified analysis, not recomputed
here). On button-press the student approaches a side button as if it were a top-down button (this covers the first step only: steps 1 to 3 do not match the top-down demonstrations in timing; verified analysis, not recomputed here); 29 of 30 episodes ran 30 steps
(untrained: 15). On door-unlock the student's first step copies door-lock, but only the first step: the first three targets match the door-lock demonstrations in 0 of 30 episodes, so the whole sequence is not copied (verified analysis, not recomputed here); it still unlocks 17 of 30 doors, needing a
median of 10 steps to succeed against 3 for the untrained model (median first-success step, cells.csv; different subsets of
episodes, so not a general statement); why it succeeds is not explained by these records (unverified).

**Push and Pick-place: the student sends the hand to the goal with the gripper open.** The student's first valid action
equals the displayed `goal_pos` in 29 of 30 held-out Push episodes and 30 of 30 held-out Pick-place episodes, and in 48 of 50
and 49 of 50 stage-2 episodes, with g = 0 in every one of the 3,000 stage-2 steps. In stage 2, 88 of 100 student
episodes use a single action vector for all 30 steps, against 43 of 100 for the untrained model. The untrained
model also goes to the goal position on its first step in a part of the episodes (within 0.01 of `goal_pos` on each coordinate, inclusive:
held-out push 12 of 30, stage-2 push 21 of 50, stage-2 pick-place 19 of 44 episodes with a valid first action; the untrained
counts depend on this tolerance, and the stage-2 push count of 21 of 50 sits on the boundary: it is 20 of 50 with a strict bound; the student's `goal_pos` counts above are the same with a strict bound) and does not succeed either; what is specific to the student
is the consistency (interpretation: the training demonstrations of reach are the likely source, since reach demonstrations
send the hand to the goal; this was not tested, and the record cannot separate the observation format from other cues).
In box-close (0/30 for both arms) the hand never came closer than 0.10 m to the lid in either arm (verified analysis,
not recomputed here; that the lid is the object to move is an assumption about the task, unverified).

**Step counts.** In the held-out role 239 of 300 student episodes and 217 of 300 untrained episodes ran all 30 steps; no
held-out episode that ran 30 steps was a success (success stops the episode). Median first-success step per cell
(cells.csv): door-unlock 10 (student) against 3, window-close 7 against 5, dial-turn 5 against 6. These are medians over
different subsets of episodes.

**Intask failures.** The student failed 4 intask episodes: button-press-topdown seed 66307 and coffee-push seeds 66308,
66309 and 66311 (instances.csv). Each ran 30 steps while the expert solved the same instance in 4 or 5 steps; in 66307 the
student repeated one action with the wrong x (verified analysis, not recomputed here). In total only 4 of the 78 student
intask episodes reach 30 steps.

## 5. How to read these results

Each limit is stated once.

| # | Limit | What it means |
|---|---|---|
| 1 | One student, one training seed | Training was not repeated, so it is unknown whether "student worse" holds for another seed. |
| 2 | 283 training conversations from 8 tasks | 315 conversations were kept (283 for training, 32 for validation); plate-slide has 35, the others 40. More or different data was not tried. |
| 3 | One-line replies | The student was trained to write only an action line; the untrained model writes reasoning first and the prompt asks for it. The comparison is between the whole procedures, not between learned motor skills alone. Training with reasoning, or a prompt without the reasoning request, was not tried. |
| 4 | The expert is privileged | The scripted expert reads simulator internals that the student cannot see; the student learns the surface form of the expert's actions. |
| 5 | The held-out set includes near tasks | Near tasks have objects and layouts close to training tasks. The registered split reports them apart (section 3); the pooled held-out number mixes both groups. |
| 6 | Instances of one task are not independent | The per-episode McNemar test and the Newcombe-style interval are too optimistic. The task-level test is conservative and has little power with 10 tasks (7 of them non-tied): 3 wins to 4 losses is close to even, which is why it did not pass while the per-episode test did. |
| 7 | The gap sits in a few tasks | Button-press, drawer-close and faucet-close carry most of the loss (section 1); this describes counts, not a cause. |
| 8 | Format failures exist in one arm only | The untrained model has 233 invalid held-out steps and the student none, so the arms differ in more than task ability; but the counts show these failures are not in the tasks where the untrained model had more successes (section 4). Not tested. |
| 9 | Stage 2 is at the floor | Both arms are at 0/100: no information about the arms, and no comparison with the program side. |
| 10 | The server is not strictly deterministic at temperature 0 | Replies differed between two runs of the untrained model on identical prompts (section 3), so per-instance trajectory comparisons show association, not causation. |
| 11 | Scope | This model, these demonstrations, condition `none`, temperature 0, at most 30 steps, these tasks. Nothing is concluded about the program side, about distillation with other data, or about generalisation beyond the held-out tasks. |

Unverified in the source write-up: the content hash of `model.safetensors` (only its size, 3,441,185,608 bytes, is
known); the comparison of the hash lists of the local and the cluster copies of the records (the verified write-up reports
that the 150-line lists are identical but lists it for re-checking before a paper is written; the lists are not in this
repository); the Newcombe-style formula (written from the
formula, not checked against the published tables); the environment's handling of g < 0; that the lid is the object that must move in box-close (an assumption about the task).

## 6. Checks that passed

- Three independent verifiers, each with their own script, recounted from the raw rows and agree with the report of
  the registered script on every success count and paired table, and on the primary and near/far p values (verified write-up); the per-task p values were not recomputed by them and are recomputed by `summarize.py`. This repository's
  `summarize.py` is a fourth implementation.
- `summarize.py` recomputes from the raw records and compares with the registered report: all 105 compared values match
  ([tables/report_comparison.csv](tables/report_comparison.csv)): per-cell success, n, Wilson interval, mean steps, invalid
  steps and shares; per-task and pooled pair counts and p values; pooled rows; sign-test lines; the primary block
  (61 against 83, 22 : 44, p 0.0092, difference -0.073 [-0.126, -0.020], 3 / 3 / 4, p 1); the pairing check (478 pairs, 0
  mismatches); and 20 behaviour counts stated by the verified analysis.
- The sha256 of the 80 raw files read (40 cell files and 40 summaries) equal the hashes printed in the registered report
  (a one-off comparison by the author, outside the script; the verified write-up lists the report's hash table as not
  recomputed) and `sha256sum -c tables/raw_files.sha256` passes inside the runs root.
- All 40 cells were accepted (complete, expected seeds, no infrastructure error); the script re-applies this rule and
  recomputes the expected seeds. No model-side error episode.
- Pairing: the first observation and the system prompt are identical in all 480 pairs.
- The checkpoint that the student job evaluated has `sft_info.json` sha256 `5d29cdb2...a23d01`, equal to the local copy.
- The code tree passed the manifest check at the start of all three jobs; `sft.py`, `build_demo_sft.py`,
  `mt_distill_report.py` and the split file equalled their manifest lines when they were compared (only the split file is
  in this repository).
- The stage-2 first observations of both arms (50 per task) equal the stage-2 records of the G1 batch (check inside the evaluation job).
- Output is byte-identical on rerun, and `--check` passes.

## 7. Reproduce

Python 3.11+, standard library only. The raw per-episode records are **not in git** (about 28 MB); they are available
from the author. [tables/raw_files.sha256](tables/raw_files.sha256) lists the sha256 of the 80 files the tables are
computed from (paths relative to the runs root, which holds `base-q17` and `expert-mt-q17`).

```bash
# recompute tables and figures from the raw records
python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill
# check the committed files against the raw records
python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill --check
# verify the raw files themselves
(cd <dir with base-q17 and expert-mt-q17> && sha256sum -c <path to>/results/mt-distill/tables/raw_files.sha256)
# unit tests (no raw records needed)
python -m unittest discover -s scripts/mt-distill/tests -v
```

| Item | Where |
|---|---|
| Script, column definitions, tests | [scripts/mt-distill](../../scripts/mt-distill) |
| Training recipe, evaluation settings, split file, code manifest (the training and analysis code itself is not in this repository) | [configs/mt-distill](../../configs/mt-distill) |
| Tables | [cells.csv](tables/cells.csv), [instances.csv](tables/instances.csv), [paired_tests.csv](tables/paired_tests.csv), [behaviour.csv](tables/behaviour.csv), [report_comparison.csv](tables/report_comparison.csv) |
| The earlier G1 batch (stage-2 instances) | [../g1-batch/README.md](../g1-batch/README.md) |
