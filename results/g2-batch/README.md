# G2 batch: results

A finished, pre-registered experiment on whether a factual text-feedback program ("G2", the G1 program plus one
new sentence) helps an LLM agent on the LLF-Bench MetaWorld Push task, when every condition already has the same
short "simulator facts" hint in the system prompt.

Contents: [1 Result](#1-result) | [2 Experiment](#2-what-the-experiment-was) |
[3 Descriptive comparisons](#3-descriptive-comparisons) | [4 Episodes](#4-what-happened-in-the-episodes) |
[5 Limits](#5-how-to-read-these-results) | [6 Pilot](#6-pilot) | [7 Checks](#7-checks-that-passed) |
[8 Reproduce](#8-reproduce)

## 1. Result

**Registered conclusion (formal stage, Qwen3.8-27B-FP8, Push, 100 instances, each run once under every
condition): no improvement of G2 over the hint alone was detected.** With the hint in every condition, hint plus
G2 (C2) succeeded on 53/100 instances and the hint alone (B) on 54/100. Of the 19 instances on which the two
differed, 9 were won only by C2 and 10 only by B (exact two-sided McNemar test, p = 1). The difference in
success rate (C2 minus B) is -0.010, 95% interval [-0.096, +0.076]. The interval is wide: it is compatible with
a small gain and with a small loss, and the experiment cannot say which. This does **not** show that G2 has no
effect. Nothing here compares G2 with distillation, and nothing applies to other tasks or other models.

### Success counts (formal stage, 27B, Push; exact 95% Clopper-Pearson intervals)

Each cell: successes / n instances (any step succeeding counts; thinking off, temperature 0, at most 30 steps).
Source: [tables/cells.csv](tables/cells.csv).

| Condition | Both jobs pooled (n = 100) | Make seed 64040 (n = 50) | Make seed 74040 (n = 50) | Mean steps (pooled) |
|---|---|---|---|---|
| B: hint | 54/100 = 0.54 [0.437, 0.640] | 31/50 | 23/50 | 16.56 |
| R: hint + fixed reminder | 52/100 = 0.52 [0.418, 0.621] | 28/50 | 24/50 | 16.98 |
| C1: hint + G1 | 47/100 = 0.47 [0.369, 0.572] | 27/50 | 20/50 | 18.98 |
| C2: hint + G2 | 53/100 = 0.53 [0.428, 0.631] | 29/50 | 24/50 | 17.79 |

There were no errored episodes. The only random-action step in the formal stage is one step of one C1
episode (make seed 74040, a failed episode); B, R and C2 have none.

![Formal stage, 27B, Push: success rate per condition with exact 95% intervals, pooled and for each make seed. Pooled: B 54/100, R 52/100, C1 47/100, C2 53/100.](figures/success_by_condition.svg)

### Registered primary sequence (pooled 100 pairs, fixed order)

Two-sided exact McNemar test on the discordant pairs at 0.05; "passes" means p < 0.05 and C2 wins more
discordant pairs; step 2 is tested only if step 1 passed. C1 is descriptive only. Source:
[tables/paired_tests.csv](tables/paired_tests.csv), rows `primary-1` and `primary-2` of scope `formal-pooled`.

| Step | Comparison | Both succeed | Only C2 | Only other | Neither | p (exact, two-sided) | Difference [95% interval] | Result |
|---|---|---|---|---|---|---|---|---|
| 1 | C2 vs B | 44 | 9 | 10 | 37 | 1 | -0.010 [-0.096, +0.076] | does not pass; sequence stops |
| 2 | C2 vs R | 42 | 11 | 10 | 37 | not tested | +0.010 [-0.080, +0.100] | description only (step 1 did not pass) |

The interval is the paired Newcombe interval (method 10). The registered comparison "C2 significantly below B"
did not occur (an adverse finding would have been reported as such).

**Pre-registered conclusion row: step 1 did not pass.**

| Can say | Cannot say |
|---|---|
| No improvement of G2 over the hint alone was detected, together with the interval of the success-rate difference, [-0.096, +0.076] (Push, 27B, this hint, 100 instances). | That G2 has no effect. |

**Applies to every row:** nothing here is a comparison with distillation (better or worse); nothing here shows
that the program works for all tasks, other models or other hints; the new rule's own contribution (C2 vs C1)
and "state-dependent wording versus fixed text" (C2 vs R) are not registered conclusions, see
[section 3](#3-descriptive-comparisons).

![Formal stage, pooled 100 pairs: difference in success rate for each pair of conditions with the paired Newcombe 95% interval, discordant counts and exact McNemar p where tested.](figures/paired_difference.svg)

## 2. What the experiment was

**Conditions.** All conditions use the same agent prompt from LLF-Bench and the same hint in the system prompt
([hint_v1.txt](../../feedback/g1/texts/hint_v1.txt), unchanged from the G1 batch); they differ only in what is
added after each step.

| Label | Added to the agent after every step |
|---|---|
| B | nothing (hint only) |
| R | the same fixed reminder sentence ([reminder_g2_45.txt](../../feedback/g2/texts/reminder_g2_45.txt)) |
| C1 | the sentences of the G1 program, unchanged from the G1 batch (called C there) |
| C2 | the sentences of G2: G1 plus one new sentence |

**The new rule, in one paragraph.** When the hand is at least 0.040 further toward the goal than the object,
measured along the straight line from the object to the goal in the horizontal plane (unless the object is
already closer than 0.010 to the goal; and only when the observation has no gripper reading, which is the
case for Push), G2 adds the sentence
"Measured along the straight line from the object to the goal in (x, y), the hand is <d> beyond the object, on
the goal's side." with the measured distance d. It is computed only from the agent's own text observation, it
states a number and nothing else, and it is shown at every step at which the condition holds. Exact rule and
limits: [feedback/g2/README.md](../../feedback/g2/README.md) and [G2-SPEC.md](../../feedback/g2/G2-SPEC.md). The 0.040 threshold was set looking at failures of
the earlier G1-batch instances (make seeds 14040 and 44040, see [section 5](#5-how-to-read-these-results)).

**Model and settings.** Qwen3.8-27B-FP8; task LLF-Bench MetaWorld Push (text observations, 4-dimensional action);
thinking disabled, temperature 0, at most 30 steps, at most 512 reply tokens. Episodes stop at the first success.

**Stages.**

| Stage | Role | Make seed | Instances | Conditions | Job |
|---|---|---|---|---|---|
| pilot | selects the reminder length, checks five pass conditions; **not a result** | 54040 | 30 | B, C2 | 8317 |
| formal 1 | registered analysis | 64040 | 50 | B, R, C1, C2 | 8322 |
| formal 2 | registered analysis | 74040 | 50 | B, R, C1, C2 | 8326 |

Each formal job also began with 3 check episodes per condition on make seed 4040 (crash and format check only;
never analysed). The formal jobs were submitted after a code freeze; f2 was submitted after f1 had finished. f1's own job report
printed success counts per condition before f2 was submitted; the decision to submit f2 was registered as
independent of them (f2 was submitted once f1 had ended normally).

**Pairing.** Every instance was run once under every condition of its job, from the identical start state (the
start observation is the same across conditions). All tests are paired on the instance; the 100 pairs are the 50
instances of each formal job, keyed by (make seed, instance), never by episode seed alone.

**Fixed test sequence.** Stated before any G2 data in the design document (an unpublished internal document,
not in this repository; the batch's design id in [order.json](../../configs/g2-batch/order.json) and in the
registered analysis report is `g2-batch-2026-12-05-v1`): step 1 C2 vs B, then step 2 C2 vs R only if step 1 passed, each an exact two-sided McNemar test at 0.05 on the
pooled 100 pairs; the per-job counts reported but never tested; the interval of the success-rate difference by
the paired Newcombe method; a table of what each outcome allows one to say. At least 80 comparison pairs and
both formal jobs were required. C1 is descriptive only. Registered exploratory comparisons: C2 vs C1, C1 vs B,
R vs B (always computed) and a look at the next action after the new sentence; with the two primary tests that
is six uncorrected comparisons, a nominal 26% chance of at least one false positive.

**Frozen and hash-checked.** The program, thresholds, wording, hint, analysis script, job scripts and order file
were frozen at code commit `13d5ed537aa5e6c447d343438963f9bb6fc60ef7`; between the pilot and the freeze only
the reminder name, the deviation notes and the hash manifest changed. Each job checked the hashes of the code
tree at start, both formal jobs recorded the same code manifest, the config hashes equal the registered ones
([configs/g2-batch](../../configs/g2-batch)), and the manifests were checked again before and after the
registered analysis was run (verified analysis, not recomputed here).

**Order balancing.** Instances were split into 4 groups (13, 13, 12, 12 instances) per formal job; inside a
group the conditions ran one after another, and the condition order per group follows a Williams design, so
each condition runs first in one group ([order.json](../../configs/g2-batch/order.json)). This balances
which condition runs first in a group, so that run order and time effects are spread over the conditions; it
cannot remove them. The pilot used 2 groups with the two
orders reversed.

**Reminder selection.** Five reminder lengths were written before the pilot (measure 28, 38, 49, 60, 79 by
G1's token measure; real tokens 24, 32, 40, 49, 65), restating only facts already in the hint. After the pilot a
script picked the one closest to C2's mean feedback length per step (silent steps count 0): 46.09, so
`g2_45` (measure 49, ratio 1.063). In the formal stage R's mean was 49.0 against 48.70 for C2, ratio 1.006,
inside the registered acceptable range 0.75 to 1.33 (verified analysis, not recomputed here; it needs the
token measure of the G1 program). Counting the last step of each episode gives 0.997, and averaging per episode
gives 1.061 (one verifier's computation, not repeated by the others); all three are inside the range.

## 3. Descriptive comparisons

**Everything in this section is descriptive, uncorrected for multiple comparisons, and cannot change the
conclusion row.** Counts are "only first : only second" discordant pairs. Source:
[tables/paired_tests.csv](tables/paired_tests.csv).

Pooled (n = 100):

| Comparison | Both / neither | Only first : only second | p (exact, two-sided) | Difference [95% interval] |
|---|---|---|---|---|
| C2 vs R (registered step 2, not tested) | 42 / 37 | 11 : 10 | not tested | +0.010 [-0.080, +0.100] |
| R vs B | 46 / 40 | 6 : 8 | 0.7905 | -0.020 [-0.094, +0.055] |
| C2 vs C1 | 43 / 43 | 10 : 4 | 0.1796 | +0.060 [-0.014, +0.133] |
| C1 vs B | 43 / 42 | 4 : 11 | 0.1185 | -0.070 [-0.145, +0.007] |
| C1 vs R (added by this script; not in the registered list) | 41 / 42 | 6 : 11 | 0.3323 | -0.050 [-0.130, +0.032] |

- R vs B is not significant, so R is not shown to differ from the hint alone.
- C2 vs C1 is the comparison closest to isolating the new rule. It is not significant; the registered note for
  this outcome is "no contribution of the new rule beyond G1 was seen". With 100 pairs an advantage of only 7
  points over G1 would be detected with about 20% to 40% probability, so this is not evidence of no
  contribution. Also, 7 of the 10 C2-only wins already had different model replies from C1 under
  byte-identical prompts (verified analysis, not recomputed here), so this 10 : 4 cannot be attributed to the
  sentence; and because the cap can push a later G1 sentence out, C2's later sentences can differ from C1's
  ([feedback/g2/README.md](../../feedback/g2/README.md)).
- C1 vs B and C2 vs C1 are two comparisons on the same 100 pairs and are not independent.
- C2 vs R cannot separate what is said from when it is said: the new sentence is shown on 7.0% of the read steps
  of successful episodes and 43.5% of the read steps of failed episodes (section 4), while R speaks at every
  step.

Per make seed (counts only, never tested; "C2 vs B" is only C2 : only B):

| Comparison | Make seed 64040 (n = 50) | Make seed 74040 (n = 50) |
|---|---|---|
| C2 vs B | 3 : 5 | 6 : 5 |
| C2 vs R | 6 : 5 | 5 : 5 |
| R vs B | 1 : 4 | 5 : 4 |
| C2 vs C1 | 5 : 3 | 5 : 1 |
| C1 vs B | 2 : 6 | 2 : 5 |
| C1 vs R (not in the registered list) | 4 : 5 | 2 : 6 |

For C2 vs B and R vs B the two jobs point in different directions; the conclusion follows the pooled result,
as registered. B succeeded more often in the first job than in the second (31/50 against 23/50), as did every
condition; section 5 lists what cannot be separated.

Relation to the G1 batch (descriptive only). C1 uses the same G1 program file and hint as the C of the
[G1 batch](../g1-batch/README.md) (same sha256 for six of the eight evaluation-code files compared, among them `g1.py`, the program runner and
`hint_v1.txt`; `conditions.py` and `__init__.py` differ, and the deviation notes list `errors.py` (the G2 error
class and its pattern) as changed too; these additions for G2 were not diffed line by line), where Push C vs B was 34/50 against 30/50 (7 : 3, p = 0.3438, make seed
44040). Here C1 vs B is 47/100 against 54/100 (4 : 11). The instances, node and date differ and no pooled test was
registered, so the sign change is reported, not interpreted. The registered report also prints a combined
150-pair table for C1 vs B (81 against 84, 11 : 14, p = 0.69; verified analysis, not recomputed here).

## 4. What happened in the episodes

Counts are from [tables/behaviour.csv](tables/behaviour.csv) and [tables/cells.csv](tables/cells.csv) unless
marked "(verified analysis, not recomputed here)". All of this section is descriptive. "Read steps" are steps 1
to T-1 of an episode (the feedback of the last step is never read); definitions are in
[scripts/g2-batch/README.md](../../scripts/g2-batch/README.md).

**How often the new sentence was seen (C2, pooled).** The sentence was shown on 615 of 1,679 read steps
(36.6%): on 22 of 316 read steps (7.0%) of successful episodes and on 593 of 1,363 (43.5%) of failed episodes.
54 of the 100 C2 episodes saw it at least once on a read step: all 47 failed episodes and 7 of the 53 successful
ones. The mean first read step showing it was 3.94 (213 over 54 episodes; median 3, verified analysis, not
recomputed here). The sentence shown agrees with the geometric condition at every one of the 1,679 read steps
(0 differences). B, R and C1 never show it. The contrast 7.0% against 43.5% mixes exposure and outcome: failed
episodes stay far from the goal longer, so the hand is more often beyond the object; it does not show that the
sentence causes failure.

**Where the condition held, with and without the sentence** (read steps at which the hand is at least 0.040
beyond the object toward the goal; for B, R and C1 this is a counterfactual, they show nothing):

| Condition | Read steps with the condition | Share |
|---|---|---|
| B | 825 / 1,556 | 53.0% |
| R | 922 / 1,598 | 57.7% |
| C1 | 834 / 1,798 | 46.4% |
| C2 | 615 / 1,679 | 36.6% |

C2 is lowest; this may reflect the sentence or episode length (C2 and C1 successes come later, below) and cannot
be read as cause. C1 already has fewer than B without the sentence.

**Successes come later with G1 and G2 (descriptive, post hoc, not in the registered sequence).**

| Condition | Successes | Within 5 steps | After step 10 | Mean steps to success |
|---|---|---|---|---|
| B | 54 | 42 | 2 | 5.11 (276/54) |
| R | 52 | 41 | 2 | 4.96 (258/52) |
| C1 | 47 | 23 | 3 | 6.55 (308/47) |
| C2 | 53 | 24 | 8 | 6.96 (369/53) |

Total successes are nearly equal for B and C2 (54 and 53), but C1 and C2 have fewer quick successes. The cause
was not investigated; it cannot be attributed to the feedback or the sentence. All failed episodes ran the full
30 steps (46, 48, 53, 47 episodes for B, R, C1, C2).

**Does the next action change after the sentence? (exploratory, uncorrected; verified analysis, not recomputed
here.)** On read steps where the condition held, the share of next actions that move the hand to the far side of
the object from the goal was 329/825 (39.9%) in B, 342/922 (37.1%) in R, 325/833 (39.0%) in C1 and 328/615
(53.3%) in C2. These steps are not a random sample and the conditions are in different states, so this is a
lead. At the first step of each episode at which the condition held, the next action moved the hand behind the
object in 28/54 C2 episodes (51.9%), 12/46 B, 10/49 R and 9/55 C1 episodes. Most of these backward paths pass close to the
object and low, and in 97 of the 328 C2 cases (31.7%) the object ended up at least 0.02 further from the goal within
two steps (for comparison, over all C2 steps this happens in 248/1,579 = 15.7%; the same pattern appears in B, R
and C1; the paths are straight-line approximations, not contact); these counts depend on thresholds chosen by the analyst (the straight segment from the hand to the
requested position passing within 0.040 of the object, a requested height below 0.07, a 0.02 object
displacement), were confirmed by a second analyst and not recomputed in the final check. The replies in C2
repeat the sentence's words (beyond, goal side) in 184 of the 615 replies that followed it (29.9%); this shows
the words appear, not that they cause the later action.

**The shape of failures for B and C2 did not change** (object-path classes, our own thresholds, not registered;
verified analysis, not recomputed here). B (46 failures): pushed away from the goal 19, sideways 13, toward the
goal but short 12, never touched 2. C2 (47 failures): pushed away 16, sideways 14, short 12, never touched 4,
other 1; B and C2 differ by at most 3 episodes in any class. R (48 failures): pushed away 13, sideways 23,
short 9, never touched 3. C1 (53 failures): pushed away 16, sideways 16, short 14, never touched 6, other 1.
R has 10 more sideways failures than B (23 against 13). No test was done.

**The 19 discordant pairs of C2 vs B** (verified analysis, not recomputed here). The first differing action is
at step 2 in 15 pairs, step 3 in 2, step 4 in 1 and step 5 in 1; the first action is the same in all 100 pairs.
In the 10 pairs won only by B, 9 are instances where B never reached the condition and succeeded in 3 to 5
steps, while C2 moved away at step 2 and then failed; in the 9 pairs won only by C2, 8 are instances where B's
failed episode had reached the condition. The same step-2 divergence also occurs in 32 of the 44 pairs both
succeeded and 21 of the 37 pairs both failed, so these episodes look more like paths that diverged on their own
than an effect of the sentence. The 19 discordant pairs are about as many as the server noise below could
produce on its own, so 9 : 10 is consistent with noise. The success counts show no net effect of the sentence,
and they cannot exclude a small one.

**The server is not fully deterministic at temperature 0** (verified analysis, not recomputed here). At step 1
the first prompt is byte-identical in the four conditions and all 100 replies, actions and observations agree.
Where prompts were byte-identical later, C1 and C2 replies still differed: 2 of 100 at step 2, 39 of 88 at step
3, 2 of 102 at steps 4 to 8. Of the first divergences between C1 and C2 across the 100 instances, 43 were noise,
30 came from the new sentence and 27 never diverged. Per-instance trajectory comparisons therefore show
association, not causation. The cause of the step-3 peak was not found.

**Two things seen afterwards, neither planned, neither a conclusion** (verified analysis, not recomputed here).
Pooled success falls with the group number: 69/104, 52/104, 49/96 and 36/96 over groups 1 to 4; inside single
job and condition cells the sequence is not monotone, and group 1 is above group 4 in all 8 job-by-condition
cells (groups 1 against 4, uncorrected permutation p 0.024, chosen as the extreme of six group pairs;
trend of success with instance index r = -0.21, p = 0.039). It cannot be separated into instance order, time
within a job and chance. The G1 batch showed no consistent fall. Position of a condition inside a group
(first to fourth) shows no consistent pattern; the largest of many comparisons is C2's position 1 against
position 3 (9/24 against 19/26, Fisher p 0.022, uncorrected).

## 5. How to read these results

Each limit is stated once.

| Limit | What it means |
|---|---|
| Power of 100 pairs | 100 pairs detect a true gain of 15 points with about 80% probability, 12 points about 63%, 10 points about 50%, 8 points about 35%, and hardly anything below 8 (registered planning figures; they assume that about 6% of instances are won only by the baseline). The interval [-0.096, +0.076] is wide; "no improvement detected" does not mean "no improvement", and no effect size is excluded. The same limit applies to C2 vs C1: a 7-point advantage over G1 is detected with only about 20% to 40% probability. |
| Near-duplicate start pair | Two start states from different jobs are almost identical: instance 21 of make seed 64040 (episode seed 64067) and instance 25 of make seed 74040 (episode seed 74076), 0.007 apart (Euclidean distance of the 9-dimensional first observations; the smallest of 4,950 pairs, the next is 0.0104; verified analysis, not recomputed here). Both instances failed in B and in C2, and are counted as two pairs. Dropping either one leaves C2 vs B at 9 : 10, p = 1, difference -0.010; dropping both gives n = 98, difference -0.010. In the four conditions the two start states gave different outcomes in two of them. The "near-duplicate" threshold is a human choice, and whether further close pairs were in the freeze record's list was not verified (the freeze record is an unpublished internal document, not in this repository; available from the author). |
| Two jobs on different nodes | The first formal job ran on one node and the second on another node of the same cluster with the same GPU model (the first node was no longer free afterwards). Every instance was run under all four conditions inside one job, so the paired comparisons do not cross nodes, but the 31/50 against 23/50 drop in B between the jobs cannot be separated into instance draw, node and server noise (per-condition Fisher p between 0.16 and 0.55, verified analysis, not recomputed here). The second job's episodes were also slightly slower per step. |
| Server noise at temperature 0 | Replies differ even when the input is byte-identical (section 4). The 19 discordant pairs of C2 vs B are about as many as noise alone can create; noise lowers the power and does not affect whether the test is valid. |
| New draws, not new layouts | The 100 instances come from at most 50 distinct task variants (each make seed gives at most 50), drawn twice. They are new random draws of the same task variants, not unseen layouts. The two start states of one variant may have correlated results; the effect on the test was not computed. The 0.040 threshold was set looking at failures of make seeds 14040 and 44040 of the earlier batch, so the conclusion holds for this task family, model and simulator only. |
| R is a paraphrase of the hint, not a pure control | R's three clauses about the gripper restate three facts of the hint and drop two qualifiers of the hint (one says that a target the hand is already at can still take several steps, the other that open fingers stay open when g = 0). R's length matched C2's (ratio 1.006). R tests "fixed text of the same length", not every alternative explanation. |
| Step 2 was not tested | Because step 1 did not pass, C2 vs R is description only (11 : 10) and says nothing about "state-dependent wording works". |
| Descriptive comparisons | Six comparisons were planned without correction (two primary, four exploratory), so a nominal 26% chance of at least one false positive. The sections 3 and 4 numbers, including the next-action counts, are leads only. |
| The sentence may read as a direction | The new sentence only reports a number, but it may be read as a hint about which side to go to. The registered report prints 20 real examples. |
| One task, one model, one hint | Only Push, only the 27B, one version of the hint, each condition run once per instance. Every condition carried the hint, so the experiment says nothing about whether the hint itself helps. |
| Hand-written program | The rule was written by hand after looking at earlier failures, so this is not evidence that a program written by a language model would work. |
| Scope | Nothing here compares G2 with distillation, and nothing here applies to other tasks or other models. |

## 6. Pilot

The pilot (job 8317, make seed 54040, 30 instances, B and C2, 2 groups with reversed order; 0 errored episodes)
is **not a result**: its instances are not in the formal set, and it was used to select the reminder length and
to check five pass conditions. Source: [tables/cells.csv](tables/cells.csv),
[tables/paired_tests.csv](tables/paired_tests.csv).

| Cell | Successes |
|---|---|
| B | 13/30 |
| C2 | 16/30 |

The counts are shown for completeness; no comparison is drawn (the pair counts are in the CSV only). The only registered use of the success counts was the safety stop
"C2 has 5 or more fewer successes than B", which was not triggered. The five pass conditions (verified analysis,
not recomputed here) were all met: independent replay of the program against a checker with 0 differences (4 steps in old Push records, not in the
pilot, were explained by earlier displaced sentences, 0 unexplained);
distinct start states; at most 2 random-action episodes and 1% random steps per condition (observed 0);
no episode too long (worst-case input margin 8,254 tokens of the 32,768-token limit, from the length check); all cells complete and hashes
matching. The new sentence appeared on all 163 steps where the rule fires (behaviour.csv: 163 of 485 read steps
in C2); no revision was triggered. A look at the pilot B records (verified analysis, not recomputed here)
found the sentence would be shown on 279 of 493 read steps of failed episodes and on 4 of 55 of successful
ones, inside the registered bounds.

## 7. Checks that passed

From the independent verification of the raw records and the registered analysis (verified analysis, not
recomputed here, unless a table of this directory is named). The verified write-up and the registered final
report are not in this repository; both are available from the author:

- Recount from the raw rows by three independent scripts, written before they saw the final report: every
  count, p value and the conclusion row agree with the registered report (400 formal episodes: 2 jobs x 50 instances x 4 conditions); intervals were
  recomputed independently to three decimals, and the finer continuity rule of the phi term was not verified further.
- Structure: each job has 50 instances under each of the four conditions with identical start observations and
  episode seeds; one system prompt (2,147 characters) in all 400 formal rows; no start state or seed is shared
  between the two jobs or with the check episodes; the order of cells equals the order file; all 32 cell exit
  codes are 0; 0 errored episodes; the merge key gives exactly 100 pairs.
- Code tree: the manifest of the frozen code was the same at the start of both formal jobs and before and after the
  registered analysis, 130 files, no mismatching line (in the check file written before the analysis, the
  result for the deployed copy is an unlabelled 0, read as zero mismatching lines); local copies of the 172 formal raw record files equal the
  cluster's by hash.
- Replay: an independent checker program, written from the specification alone, replayed all 32 formal record
  files (400 episodes, 7,031 steps): 0 differences between the program and the checker; the sentences shown in
  the 100 C2 rows (1,779 steps) and the 100 C1 rows (1,898 steps) equal the checker's. The same checker also
  replayed 1,410 episodes of earlier records at the freeze check.
- Realised reminder length ratio 1.006 (R 49.0 against C2 48.70 per step).
- Checked here: this directory's tables were recomputed from the raw records by `scripts/g2-batch/summarize.py`
  and compared programmatically with the registered `final-report.json`. 137 of 138 compared values agree
  (success counts and intervals per condition and per job, the 2x2 counts of the four tests and of the three per-job
  comparisons, the differences and intervals to four decimals, exact McNemar p values, sentence counts, mean
  steps, random-action counts). The one difference: the registered report counts 833 C1 read steps in its
  "next own action" analysis against 834 in `read_steps_beyond_condition_holds`; the registered count only includes
  steps with an action of the agent's own, and C1 has exactly one random-action step (second formal job, episode seed 74041, step 27 of a failed episode),
  and the condition held at that step; excluding it gives 834 - 1 = 833. This was checked here against the raw
  record. Counts of the new sentence in C2 (615, 22/316, 593/1,363, 54 episodes) equal the
  registered values.

## 8. Reproduce

Python 3.11+, standard library only. Raw per-episode records are **not in git** (large); they are available from
the author. The table [tables/raw_files.sha256](tables/raw_files.sha256) lists the sha256 of the 39 raw files
(3 configs and 36 cell files) the tables are computed from, with paths relative to the runs root, which holds the
three job folders.

```bash
# recompute tables and figures from the raw records
python scripts/g2-batch/summarize.py --runs-root <dir with the three job folders> --out results/g2-batch
# check the committed files against the raw records
python scripts/g2-batch/summarize.py --runs-root <dir with the three job folders> --out results/g2-batch --check
# verify the raw files themselves
(cd <dir with the three job folders> && sha256sum -c <path to>/results/g2-batch/tables/raw_files.sha256)
# unit tests
python -m unittest discover -s scripts/g2-batch/tests -v
```

| Item | Where |
|---|---|
| Script and its documentation | [scripts/g2-batch](../../scripts/g2-batch) |
| Tables | [cells.csv](tables/cells.csv), [instances.csv](tables/instances.csv) (one row per instance and condition), [paired_tests.csv](tables/paired_tests.csv), [behaviour.csv](tables/behaviour.csv) |
| G2 program, specification, reminder texts | [feedback/g2](../../feedback/g2) (G1 and the hint: [feedback/g1](../../feedback/g1)) |
| Job configs and the order file | [configs/g2-batch](../../configs/g2-batch) |
| The earlier G1 batch | [results/g1-batch](../g1-batch/README.md) |
