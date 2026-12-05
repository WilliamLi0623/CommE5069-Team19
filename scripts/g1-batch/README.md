# G1 batch: summary tables and figures

`summarize.py` turns the raw per-episode records of the finished G1 batch (LLF-Bench MetaWorld
Pick-place and Push) into small, deterministic tables and SVG figures under `results/g1-batch/`.
Python 3.11+, standard library only. The raw records are not in git.

## Experiment in one paragraph

Conditions: **A** nothing added (called `A2` in stage 1; the script writes `A` and keeps the
original name in `raw_label`), **B** a "simulator facts" hint in the system prompt, **R** hint plus
the same fixed reminder sentence after every step, **C** hint plus G1, a feedback program that
states facts from the agent's own text observation and last action after every step (no expert
policy, no environment info, no native LLF-Bench feedback). Agents: Qwen3.8-27B-FP8 (`27b`) and
Qwen3-1.7B (`q17`), thinking off, temperature 0, at most 30 steps, 512 reply tokens. Stage 1
(`s1`, pilot) uses make seed 14040 with 30 instances per task; the hint and G1 were written looking
at these instances, so stage 1 is descriptive only. Stage 2 (`s2`, confirmatory) uses make seed
44040 with 50 instances per task and frozen code and texts. Stage 1 R is the short reminder, stage 2
R the mid-length one; R was run on Pick-place only.

## What it reads

`--runs-root` is a directory holding the five job folders `s1-27b-pp-8279`, `s1-27b-push-8280`,
`s2-27b-pp-8293`, `s2-27b-push-8294`, `s2-q17-8295`. From each it reads only
`cells/<model>/<task>/<label>/g<k>.jsonl` (one JSON row per episode). Smoke-test folders, logs and
summary files are ignored. Instances are identified by the per-episode `seed` field and paired
across conditions on it.

## Commands

Run from the repository root:

```bash
python scripts/g1-batch/summarize.py --runs-root <dir with the job folders> --out results/g1-batch
python scripts/g1-batch/summarize.py --runs-root <dir with the job folders> --out results/g1-batch --check
python -m unittest discover -s scripts/g1-batch/tests -v
```

`--check` recomputes everything in memory and exits with status 1 if any committed table or
figure differs or is missing. Output is deterministic: sorted rows, fixed number formats, LF line
endings, UTF-8. Anyone who has the raw records can verify them against
`tables/raw_files.sha256` (`sha256sum -c` style, paths relative to `--runs-root`).

## Outputs

| file | content |
|---|---|
| `tables/cells.csv` | one row per stage / job / model / task / label |
| `tables/instances.csv` | one row per stage / model / task / seed / label |
| `tables/paired_tests.csv` | pre-registered paired comparisons, exact McNemar |
| `tables/behaviour.csv` | behaviour counts per stage / model / task / label |
| `tables/episode_notes.csv` | step-level counts quoted in the results README (numerator, denominator) |
| `tables/raw_files.sha256` | sha256 and relative path of every cell jsonl read |
| `figures/success_by_condition.svg` | stage 2, 27B: success rate with 95% intervals, one panel per task |
| `figures/paired_discordance.svg` | stage 2, 27B: discordant-pair counts and p values |
| `figures/pilot_vs_confirmatory.svg` | 27B success rate, stage 1 next to stage 2 |

### cells.csv

`n` episodes; `successes` episodes with `success` true (success at any step, random-fallback actions
count); `success_rate`; `cp95_low`, `cp95_high` exact Clopper-Pearson 95% interval (bisection on
the binomial tail); `clean_successes` successes with no invalid action before the success;
`episodes_with_invalid` episodes with at least one invalid (random-fallback) action step, where a
step is invalid when `action_valid` is false; `invalid_steps` total such steps;
`episodes_all_invalid` episodes in which every step was invalid; `retry_steps` steps with a format
retry (more than one `llm_usage` entry); `mean_steps` mean `num_steps` per episode (episodes stop
at success); `max_prompt_tokens` maximum `prompt_tokens` over all LLM calls in the cell.

### instances.csv

`success`, `clean_success` (0/1), `num_steps`, `first_success_step` (empty if never),
`invalid_actions` (from the record), and for Pick-place `first_valid_gripper`: the 4th action
component of the first valid action (empty for Push, or if no step was valid).

### paired_tests.csv

Each row compares `first` with `second` on the same instances. The comparison set of a
stage/model/task is the instances present in every condition of that task; `n` is its size. `both`,
`only_first`, `only_second`, `neither` are the 2x2 counts; `p_exact_two_sided` is the exact McNemar
p (two-sided binomial test on the `only_first + only_second` discordant pairs, p = 1 when there are
none; formatted with 4 significant digits); `direction` is the condition that wins more discordant
pairs (`tie` if equal). `status` is `confirmatory` (stage 2) or `pilot` (stage 1, descriptive).
`metric` is `success` or `clean_success`. `task` is `pooled` for the 1.7B rows that stack both
tasks (n = 100). `role`:

- `primary-1/2/3`: 27B Pick-place C vs A, C vs B, C vs R, tested in this fixed order, each only if the
  previous one passed; `rule-R`: R vs B (R harmful if it is significant and R loses more).
- `secondary-1`: Pick-place B vs A. `secondary-2`: Push C vs A. `secondary-3`: Push C vs B.
  `secondary-4`: 1.7B C vs A (per task and pooled; `clean_success` is the pre-registered
  definition, `success` is also given). Secondary tests are exploratory, no multiplicity correction.
- `descriptive`: Push B vs A (27B) and 1.7B B vs A. `pilot`: every stage 1 comparison.

### behaviour.csv

Empty cells mean "not applicable to this task".

- Pick-place: `episodes_with_valid_action`; `first_valid_action_closes_gripper`, episodes whose first
  valid action has gripper command g > 0.
- Push (observations are JSON strings; `puck_pos`, `goal_pos`, `hand_pos` are parsed; distances are
  3-D Euclidean; the start is `first_observation`, the end is the last step observation). Among
  failed episodes (`failed_episodes`), mutually exclusive and checked in this order:
  `failed_puck_never_moved`: the puck never got more than 0.02 from its start in any step
  observation; `failed_pushed_away`: otherwise, the final puck-goal distance is larger than the
  initial one plus 0.02; `failed_other`: all remaining failures; `failed_unparsed`: observation
  could not be parsed (0 in the real data). `episodes_hand_never_below_z`: episodes (all, not only
  failed) in which the hand z never went below 0.10.

These thresholds (0.02, 0.02, 0.10) are this script's own choices. The frozen stage 2 report used a
0.010 puck threshold, so its "never moved" counts can differ slightly (stage 2 27B Push A: 20 there,
21 here).

### episode_notes.csv

One row per stage / model / task / label / `metric`, with `numerator` and `denominator`. Metrics:
`adjacent_valid_actions_identical` (consecutive steps that are both valid and have equal action
vectors, over all such pairs); `nonfinal_steps_with_shown_feedback` (steps other than the last of an
episode with a non-empty `shown_feedback`, over all non-final steps);
`next_action_opens_after_close_with_closed_sentence` and `..._without_closed_sentence` (among valid
consecutive pairs whose first action closes the gripper, g > 0: the second action has g <= 0, split by
whether the feedback shown after the first action contains "closed with nothing"; the sentence only
exists in Pick-place C); `episodes_with_valid_g_below_0` (episodes with a valid action g < 0, over
episodes); `logged_steps` (steps over episodes). These are descriptive counts, not tests.

## Figures

Hand-written SVG with an explicit white background and dark text, so they read the same in light
and dark viewers. One colour per condition everywhere (A blue, B orange, R aqua, C yellow; the
categorical slots 1-4 of the dataviz reference palette, checked with its validator: colourblind
separation passes, three hues are below 3:1 contrast on white so every mark carries a direct value
label). Whiskers are exact 95% Clopper-Pearson intervals; every label shows the count and n.

## Tests

`tests/test_summarize.py` checks the exact McNemar p (30:0 gives 1.863e-09, 7:3 gives 0.34375,
1:0 and 0:0 give 1), Clopper-Pearson (20/50 gives [0.264, 0.548], 50/50 [0.929, 1], 0/50
[0, 0.071]), and runs the whole pipeline, including `--check`, on a tiny synthetic runs root.
