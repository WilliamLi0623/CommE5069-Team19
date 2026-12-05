# G1 batch: results

A finished, pre-registered experiment on whether a factual text-feedback program ("G1") and a short
"simulator facts" hint help an LLM agent on two LLF-Bench MetaWorld tasks, Pick-place and Push.

Contents: [1 Result](#1-result) | [2 Experiment](#2-what-the-experiment-was) |
[3 Exploratory secondaries](#3-exploratory-secondaries) | [4 Episodes](#4-what-happened-in-the-episodes) |
[5 Limits](#5-how-to-read-these-results) | [6 Pilot](#6-pilot-stage-1-next-to-stage-2) |
[7 Checks](#7-checks-that-passed) | [8 Reproduce](#8-reproduce) | [9 Next round](#9-what-this-suggests-for-the-next-round)

## 1. Result

**Established (confirmatory stage, Qwen3.8-27B-FP8, Pick-place, n = 50 instances, each run under every
condition):** giving the agent the simulator-facts hint plus the G1 per-step feedback raised Pick-place
success from 20/50 (no addition) to 50/50 (exact two-sided McNemar on the 30 discordant pairs, all in
favour of C, p = 1.863e-09). The hint alone already reaches 49/50 (B), so Pick-place is at the ceiling: the
next registered comparison, C vs B, could differ in at most one instance, and the experiment cannot show
whether the per-step sentences add anything. On Push the 27B had 9/50 (A), 30/50 (B) and 34/50 (C); these
counts are descriptive, and the paired tests on them are exploratory secondaries reported only in
[section 3](#3-exploratory-secondaries). The 1.7B arm (an optional addition, exploratory by design, see
[section 2](#2-what-the-experiment-was)) solved nothing in any cell (0/50 in all six), so it says nothing about
the hint or G1.

### Success counts, stage 2 (make seed 44040; 27B columns confirmatory, 1.7B columns exploratory)

Each cell: successes / n instances (any step succeeding counts; thinking off, temperature 0, at most 30 steps).
Source: [tables/cells.csv](tables/cells.csv).

| Condition | 27B Pick-place | 27B Push | 1.7B Pick-place (exploratory) | 1.7B Push (exploratory) |
|---|---|---|---|---|
| A: nothing added | 20/50 | 9/50 | 0/50 | 0/50 |
| B: hint | 49/50 | 30/50 | 0/50 | 0/50 |
| R: hint + fixed reminder | 50/50 | not run | not run | not run |
| C: hint + G1 | 50/50 | 34/50 | 0/50 | 0/50 |

Exact 95% Clopper-Pearson intervals (n = 50 per cell; three decimals of the unrounded bounds, so B Pick-place 49/50
has upper bound 0.99949, shown as 0.999; [tables/cells.csv](tables/cells.csv) shows four decimals, 0.9995):

| Condition | 27B Pick-place | 27B Push | 1.7B (both tasks) |
|---|---|---|---|
| A | 0.40 [0.264, 0.548] | 0.18 [0.086, 0.314] | 0.00 [0.000, 0.071] |
| B | 0.98 [0.894, 0.999] | 0.60 [0.452, 0.736] | 0.00 [0.000, 0.071] |
| R | 1.00 [0.929, 1.000] | not run | not run |
| C | 1.00 [0.929, 1.000] | 0.68 [0.533, 0.805] | 0.00 [0.000, 0.071] |

![Stage 2, 27B: success rate per condition with exact 95% intervals, one panel per task. Pick-place A is 20/50 and B, R, C are 49/50, 50/50, 50/50; Push A, B, C are 9/50, 30/50, 34/50.](figures/success_by_condition.svg)

### Primary test sequence (27B, Pick-place, n = 50, fixed order)

Two-sided exact McNemar test on discordant pairs; "passes" means p < 0.05 and the earlier-listed condition
wins more discordant pairs; a later item counts as a primary conclusion only if every earlier item passed.
Source: [tables/paired_tests.csv](tables/paired_tests.csv), rows `primary-1/2/3` and `rule-R`.

| Item | Comparison | Both succeed | Only first | Only second | Neither | p (exact, two-sided) | Result |
|---|---|---|---|---|---|---|---|
| 1 | C vs A | 20 | 30 | 0 | 0 | 1.863e-09 | passes |
| 2 | C vs B | 49 | 1 | 0 | 0 | 1 | does not pass; sequence stops |
| 3 | C vs R | 50 | 0 | 0 | 0 | 1 | description only; both cells are 50/50, at the ceiling, so it cannot separate state-dependent from fixed text |
| rule R | R vs B | 49 | 1 | 0 | 0 | 1 | no evidence that R is worse than B (R lost 0 of the 1 discordant pair) |

No comparison was significant in the reverse direction (C losing more), so there is no adverse finding.

**Pre-registered conclusion row: item 1 passed, item 2 did not.**

| Can say | Cannot say |
|---|---|
| The hint plus the program raised Pick-place success for the 27B (this hint and this G1 version, at most 30 steps, temperature 0). | That the per-step sentences have an effect: it cannot be separated from giving the hint alone. |

**Applies to every row:** secondary tests never change what can be said; nothing here is a comparison with
distillation (better or worse); the program is not shown to work for all tasks. A significant result for C vs B or
C vs R in the reverse direction (C losing more) would be reported separately as an adverse finding; there was none.

![Stage 2, 27B: number of discordant pairs per comparison (only-first, only-second) with exact p values.](figures/paired_discordance.svg)

## 2. What the experiment was

**Conditions.** All conditions use the same agent prompt from LLF-Bench; they differ only in what is added.

| Label | Added to the agent | Run on |
|---|---|---|
| A | nothing (called `A2` in stage 1) | both tasks, both models |
| B | a "simulator facts" hint inside the system prompt ([hint_v1.txt](../../feedback/g1/texts/hint_v1.txt)) | both tasks, both models |
| R | the hint, plus the same fixed reminder sentence after every step ([reminder_v1-mid.txt](../../feedback/g1/texts/reminder_v1-mid.txt)) | 27B Pick-place only |
| C | the hint, plus G1: a program that states facts after every step, computed only from the agent's own text observation and its last action (no expert policy, no environment info, no native LLF-Bench feedback, no success flag), at most 3 short sentences, often none | both tasks, both models |

The 1.7B arm (job 8295) was an optional addition: it had no stage-1 pilot, was only length-checked, and its
results are exploratory by design (only C vs A, secondary 4, was registered for it).

G1 is described in [feedback/g1/README.md](../../feedback/g1/README.md) and specified in
[feedback/g1/G1-SPEC.md](../../feedback/g1/G1-SPEC.md).

**Models and settings.** Qwen3.8-27B-FP8 (key `27b`) and Qwen3-1.7B (key `q17`); thinking disabled,
temperature 0, at most 30 steps per episode, at most 512 reply tokens. Episodes stop at the first success.

**Tasks.** LLF-Bench MetaWorld Pick-place and Push (text observations, 4-dimensional action:
hand target x, y, z and gripper command g in [-1, 1]).

**Stages.**

| Stage | Role | Make seed | Instances per task | Jobs |
|---|---|---|---|---|
| 1 | pilot; hint and G1 were written looking at these instances | 14040 | 30 | 8279 (27B Pick-place), 8280 (27B Push) |
| 2 | confirmatory; code and texts frozen | 44040 | 50 | 8293 (27B Pick-place), 8294 (27B Push), 8295 (1.7B, both tasks) |

**Pairing.** Every instance was run once under every condition of its task, from the identical start state
(the first observation is byte-identical across conditions). All tests are paired on the instance.

**Fixed test sequence.** Stated before stage 2 in the design document (design id `g1-batch-2026-12-03-v8` in
[order.json](../../configs/g1-batch/order.json), dated 2026-12-03; an unpublished internal document, not in this repository): the
primary tests above (27B Pick-place, C vs A, then C vs B, then C vs R, with the R vs B rule), each a two-sided
exact McNemar test plus a direction requirement, run at 0.05 and in fixed order; four secondary tests with no
multiplicity correction (Pick-place B vs A, Push C vs A, Push C vs B, 1.7B C vs A); and a table of what each
outcome allows one to say. Each condition was run once per instance.

**Frozen and hash-checked.** Hint, G1, reminder, runner, analysis script and order file were frozen at code
commit `30853272daf994505695c1d30831be27e454e8fb` before stage 2. Each job checked the hashes of the loaded
files at start; the config of each job was hashed ([configs/g1-batch](../../configs/g1-batch)).

**Order balancing.** Instances were split into groups; inside a group the conditions ran one after another,
and the condition order per group followed a Williams design written in the order file
([order.json](../../configs/g1-batch/order.json)). With 4 conditions (27B Pick-place): 4 groups, each condition first once.
With 3 conditions (27B Push, 1.7B): 6 groups, each condition first twice. This spreads possible
server-cache effects across conditions; it cannot remove them.

## 3. Exploratory secondaries

**Exploratory and uncorrected for multiple comparisons.** They cannot turn a primary conclusion into a
stronger one or change the conclusion row, and the summary paragraph in section 1 makes no claim from them. Source:
[tables/paired_tests.csv](tables/paired_tests.csv). Counts are "only first : only second" discordant
pairs, with both-succeed and neither in the right columns.

| Role | Model, task, comparison | n | Only first : only second | Both / neither | p (exact, two-sided) |
|---|---|---|---|---|---|
| secondary 1 | 27B Pick-place, B vs A | 50 | 29 : 0 | 20 / 1 | 3.725e-09 |
| secondary 2 | 27B Push, C vs A | 50 | 27 : 2 | 7 / 14 | 1.624e-06 |
| secondary 3 | 27B Push, C vs B | 50 | 7 : 3 | 27 / 13 | 0.3438 |
| secondary 4 | 1.7B Pick-place, C vs A (clean success) | 50 | 0 : 0 | 0 / 50 | 1 |
| secondary 4 | 1.7B Push, C vs A (clean success) | 50 | 0 : 0 | 0 / 50 | 1 |
| secondary 4 | 1.7B pooled, C vs A (clean success) | 100 | 0 : 0 | 0 / 100 | 1 |
| descriptive (outside the registered list) | 27B Push, B vs A | 50 | 24 : 3 | 6 / 17 | 4.923e-05 |

"Clean success" is a success with no random-fallback (invalid-format) action before it. Plain success gives the
same 0 : 0 for the 1.7B, and 1.7B B vs A is also 0 : 0 in every task (all in the same table).

Reading (exploratory, uncorrected): the Pick-place gain is almost entirely the hint (B vs A). On Push, the hint alone also accounts for most
of C's gain over A (24:3 for B vs A); C vs B (7:3, p = 0.3438) shows no detectable difference.

## 4. What happened in the episodes

Counts are from [tables/behaviour.csv](tables/behaviour.csv) and [tables/episode_notes.csv](tables/episode_notes.csv)
unless marked "(frozen analysis, not recomputed here)". All of this section is descriptive.

**Pick-place, 27B: first-action gripper closing.** In A, 17 of 50 episodes sent a closing command (g > 0) as the
very first valid action, with the hand not yet at the object. All 17 failed. With the hint (B, R, C) no
episode closed the gripper on its first action (0/50 in each). They hover, descend, and close on step 2 or 3.
The premature close is absent with the hint and present in 17/50 episodes without it. The hint is the only
difference between A and B, but this README does not test why the gain occurs. In B the first close came on step 2
in 10 episodes and on step 3 in 40, so the hint does not in every case prevent closing at hover height.

**The single B failure, and C and R on the same instance.** B's only failure is instance seed 44040: it closed in
the air (reading 0.289, nothing between the fingers), descended with closed fingers, knocked the block aside and
kept pushing it. On that same instance C and R both succeeded (episode records). The three runs are identical
through step 2 (g = 0, 1). B then sent g = 1 on steps 3 and 4 and g = 0 on step 5; it did send g = -1, but only on
step 6, after which it kept pushing the block with g = 0 and never succeeded. C, after its step-2 feedback "closed
with nothing between them", sent g = -1 on step 3 and succeeded on step 11. R, which only has the fixed reminder and
no state-dependent text, sent g = -1 on step 4 and succeeded on step 10. So the difference is an earlier reopening
of the fingers, not reopening versus none, and R recovered without any state-dependent sentence. This is one
instance and is a lead, not evidence; the server is not fully deterministic (below), so it shows association at most.

**Push, 27B: failures shift from "never touched" to "pushed away".** Among failed episodes
(stage 2, source: behaviour.csv; thresholds in [scripts/g1-batch/README.md](../../scripts/g1-batch/README.md)):

| Condition | Failed | Puck never moved | Pushed away from goal | Other |
|---|---|---|---|---|
| A | 41 | 21 | 11 | 9 |
| B | 20 | 0 | 13 | 7 |
| C | 16 | 0 | 10 | 6 |

The hint fixes "the hand never goes down to the puck" (14 of 50 A episodes never put the hand below z = 0.10; 0 in B
and C) but not "pushed in the wrong direction". The "never moved" count for A is 21 here (puck threshold 0.02);
the frozen report used 0.010 and counts 20. The failure classes are this repository's own definitions.

**The first feedback text is where C and B diverge.** In Push, C and B differ on 10 instances (7 only C, 3 only B).
In 8 of those 10, C's trajectory departs from B's right after the first feedback text it saw ("The hand is X away
from the position you sent"). The same sentence appears in instances where C won (4) and where C lost (2).
There is no reliable evidence that G1's sentences make the actions better (frozen analysis, not recomputed here;
these counts are not in the tables).

**1.7B at the floor.** All six cells are 0/50. Observations from the stage-2 records:

- Pick-place, first valid action closes the gripper: A 46/47, B 37/45, C 38/46 valid-action episodes
  (behaviour.csv). No episode in any condition used a valid action with g < 0 (0/50 in A, B and C;
  episode_notes.csv, `episodes_with_valid_g_below_0`).
- Push: 48 of 50 failed episodes in each condition never moved the puck (A, B, C).
- Parsing: 3, 5 and 4 Pick-place episodes (A, B, C) had every one of the 30 steps replaced by a random
  fallback action (90, 150, 120 invalid steps; [tables/cells.csv](tables/cells.csv)). The model wrote
  `Action:` in the middle of a sentence, and the parser requires it at the start of a line. Push had no invalid
  steps; one Push C step needed a format retry (`retry_steps` counts steps with more than one model call).
- Repeated actions: among pairs of consecutive valid Pick-place steps, the two actions were identical in 1,239 of
  1,305 (94.9%) in B, 1,228 of 1,334 (92.1%) in C and 996 of 1,363 (73.1%) in A (episode_notes.csv).
- G1 sentences were shown: 922 of 1,450 non-final Pick-place C steps (50 episodes x 29) carried a non-empty
  sentence (episode_notes.csv). Descriptive only, confounded by episode state, and the 1.7B is at the floor: among
  steps whose previous action was a closing command (g > 0) in Pick-place C, the next action opened the fingers
  (g <= 0) in 27 of 275 cases (9.8%) when the feedback shown after that action contained "closed with nothing",
  and in 10 of 477 (2.1%) when it did not; in B (no sentences) 35 of 573 (6.1%), in A 6 of 1,285 (0.5%).

**The 27B needed some format retries on Push.** In stage 2, 2 (A), 5 (B) and 0 (C) Push steps needed a retry
(`retry_steps` in cells.csv: steps with more than one model call). Every one recovered to a valid action: invalid
steps are 0 for the 27B in every cell.

**The server is not fully deterministic at temperature 0.** When the full input was byte-identical, replies
still differed in 20 of 99 Pick-place cases (8 with a different action) and 5 of 69 Push cases (frozen analysis,
not recomputed here).
Per-instance trajectory comparisons therefore show association, not causation.

## 5. How to read these results

Each limit is stated once.

| Limit | What it means |
|---|---|
| Pick-place ceiling | B is already 49/50, so C vs B can differ in at most one instance and cannot reach significance. Item 2 not passing is "no room to compare", not evidence that G1 has no effect. C vs R is also at the ceiling (50/50 vs 50/50), so it cannot separate state-dependent from fixed text. |
| Push power | With n = 50 pairs, C has to beat B by about 18 to 22 percentage points to be detected with 80% power (planning figure in the frozen analysis, not recomputed here; it assumes about 25 to 30% of instances differ between two nearly equal conditions, whereas the observed C vs B discordance was 10 of 50, 20%). The observed difference is +8 points (34 vs 30). This supports "no difference detected", not "no difference". |
| 1.7B floor and status | The 1.7B arm is exploratory by design (no stage-1 pilot). 0/50 in all six cells (upper bound of the 95% interval 0.071). Nothing can be said about whether the hint or G1 helps a small model. |
| R is not a strict equal-facts control | R's added clause "g = -1 reopens the fingers fast" paraphrases a hint fact without its qualifier ("with the same dependence on step length"). The reminder was written by hand (the plan's rule of adding facts one by one in a fixed order was not feasible). R ran on Pick-place only. |
| Instances are new draws, not new layouts | Stage-2 instances are new random draws of the same task variants. The closest stage-1 and stage-2 start states are 1.4 cm apart on Pick-place and 1.2 cm on Push (6-D object-plus-goal position from the first observations of the 27B A cells; median nearest-neighbour distance 6.1 cm and 4.3 cm; no identical start; computed from the raw records, not in the tables). The hint and G1 were written from stage-1 instances, so conclusions hold for this task family, model and simulator only. |
| Two deviations from the pre-registration | (1) G1's per-step limit was lowered from 120 to 110 tokens to satisfy the context-length rule; (2) the R reminder was hand-written (mid-length version). Both are frozen in the code; (1) is recorded in G1-SPEC section 13 and both are described in [feedback/g1/README.md](../../feedback/g1/README.md). |
| One run per condition | Each condition was run once per instance. The hint may let the model infer an expert-like rule (reach, then close); this is possible and was not tested. |
| Scope | Nothing here compares G1 with distillation, and nothing here applies to other tasks or other models. |

## 6. Pilot (stage 1) next to stage 2

Stage 1 is **pilot** data: the hint and G1 were written looking at these instances, so it is a consistency check
and not a test. Stage 1 R was the short reminder; stage 2 R was the mid-length one. Source:
[tables/cells.csv](tables/cells.csv), [tables/paired_tests.csv](tables/paired_tests.csv).

| 27B cell | Stage 1 pilot (n = 30) | Stage 2 confirmatory (n = 50) |
|---|---|---|
| Pick-place A | 12/30 | 20/50 |
| Pick-place B | 30/30 | 49/50 |
| Pick-place R | 30/30 | 50/50 |
| Pick-place C | 30/30 | 50/50 |
| Push A | 7/30 | 9/50 |
| Push B | 15/30 | 30/50 |
| Push C | 16/30 | 34/50 |

Pilot paired counts (n = 30, only-first : only-second; not evidence, because the instances were used to write the
hint and G1, so the rates are biased high; the p values are in paired_tests.csv and deliberately not quoted here):
Pick-place C vs A 18:0, C vs B 0:0, B vs A 18:0; Push C vs A 11:2, C vs B 3:2, B vs A 11:3.
Rates move in both directions between the stages (Pick-place A 40% in both, B 100% then 98%; Push A 23% then 18%,
B 50% then 60%, C 53% then 68%); with n = 30 and n = 50 no closer comparison is made.

![27B success rate, stage 1 pilot next to stage 2 confirmatory, per task and condition.](figures/pilot_vs_confirmatory.svg)

## 7. Checks that passed

From the independent verification of the raw records and the frozen analysis:

- Recount from raw rows by three independent scripts: every success count, discordant table, p value and the
  conclusion row agree with this README (650 stage-2 episodes).
- Pairing: each cell has 50 rows with 50 distinct instances; the start observation is identical across conditions.
- Labels and hint: A and B/R/C carry the right condition labels; the hint is present in every B, R, C episode and
  absent from A; every R step shows the reminder text unchanged; C shows at most 3 sentences per step.
- G1 sentences: for all 3,978 logged C steps (200 episodes; the count is the sum of `logged_steps` over the four stage-2
  C cells in episode_notes.csv) G1's output equals an independent re-implementation
  (frozen analysis).
- Order: the first-position counts and the order of the stage-2 groups (22 group definitions in the order file,
  70 group files) match the order file.
- No errored episodes; no invalid actions for the 27B in any cell (1.7B invalid actions and the 27B Push format
  retries are described in section 4).
- Lengths: the largest prompt in stage 2 is 15,145 tokens (cells.csv) against a limit of 32,768; every reply ended
  with finish_reason `stop` (frozen analysis).
- Reminder length: C's per-step feedback averages 34.12 real tokens (silent steps count 0) against 35 for R, a
  ratio of 1.03 (frozen analysis only; not recomputed here, since it needs the tokenizer).
- The code tree on the cluster passed hash checks before and after the stage-2 jobs.

## 8. Reproduce

Python 3.11+, standard library only. Raw per-episode records are **not in git** (large); they are available from
the author. The table [tables/raw_files.sha256](tables/raw_files.sha256) lists the sha256 of the 104 raw
files the tables are computed from (paths relative to the runs root, which holds the five job folders).

```bash
# recompute tables and figures from the raw records
python scripts/g1-batch/summarize.py --runs-root <dir with the five job folders> --out results/g1-batch
# check the committed files against the raw records
python scripts/g1-batch/summarize.py --runs-root <dir with the five job folders> --out results/g1-batch --check
# verify the raw files themselves
(cd <dir with the five job folders> && sha256sum -c <path to>/results/g1-batch/tables/raw_files.sha256)
# unit tests
python -m unittest discover -s scripts/g1-batch/tests -v
```

| Item | Where |
|---|---|
| Script and its documentation | [scripts/g1-batch](../../scripts/g1-batch) |
| Tables | [cells.csv](tables/cells.csv), [instances.csv](tables/instances.csv) (one row per instance and condition), [paired_tests.csv](tables/paired_tests.csv), [behaviour.csv](tables/behaviour.csv), [episode_notes.csv](tables/episode_notes.csv) |
| G1 program, spec, hint and reminder texts | [feedback/g1](../../feedback/g1) |
| Job configs and the order file | [configs/g1-batch](../../configs/g1-batch) |
| Geometry notes for other tasks (Assembly, Hand-insert; not used in this batch) | [envs/metaworld-geometry-facts.md](../../envs/metaworld-geometry-facts.md) |

## 9. What this suggests for the next round

These are suggestions, not results.

- **Test feedback where there is headroom.** Pick-place is at the ceiling with the hint and the 1.7B is at the floor.
  The 27B on Push (B 30/50, C 34/50) or a model of intermediate strength gives room for a feedback effect.
- **Separate "program only" from "hint only".** Add a no-hint arm with G1 (program, no hint), so the program's own
  contribution is measured instead of being confounded with the hint.
- **Add a fixed-text control on Push.** R was only run on Pick-place; a fixed-sentence arm on Push would show
  whether state-dependent sentences beat constant text where the task is not saturated.
- **Target the Push "pushed away" failures.** After the hint, most Push failures are pushes in the wrong
  direction (B 13 of 20, C 10 of 16 failures); feedback about puck-to-goal direction is where there is something left to fix.
- **Size the next test from the data.** At n = 50 pairs Push only resolves differences of about 18 to 22 points;
  a smaller expected effect needs more instances.
