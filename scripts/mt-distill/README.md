# Multi-task distillation baseline: summary tables and figures

`summarize.py` turns the raw per-episode records of the finished distillation baseline (LLF-Bench
MetaWorld) into small, deterministic tables and SVG figures under `results/mt-distill/`.
Python 3.11+, standard library only. The raw records are not in git.

## Experiment in one paragraph

Two arms were evaluated on the same instances: the **student** (Qwen3-1.7B fine-tuned on scripted-expert
demonstrations of 8 training tasks; folder `expert-mt-q17`) and the **untrained** Qwen3-1.7B (folder
`base-q17`). Three evaluation roles: `heldout` (10 tasks never used in training, 30 instances each, 300
pairs; the registered primary analysis), `intask` (the 8 training tasks on 10 new instances each) and
`stage2` (Pick-place and Push, the 50 instances of stage 2 of the G1 batch). Condition `none`, temperature
0, at most 30 steps, success stops the episode. Settings: [../../configs/mt-distill](../../configs/mt-distill).
Results: [../../results/mt-distill/README.md](../../results/mt-distill/README.md).

## What it reads

`--runs-root` is a directory holding the two arm folders `base-q17` and `expert-mt-q17`. From each it
reads, for each of the 20 cells, `<role>__<task>.jsonl` (one JSON row per episode) and
`<role>__<task>.jsonl.summary.json`. Logs and other files are ignored. Instances are identified by the
episode `seed` and paired across the two arms on it.

**Acceptance (the experiment's rule, re-implemented).** The script refuses to write anything (exit message
"cells not accepted") unless every cell has a summary with `complete` true and no stop reason, rows that carry
exactly the expected episode seeds in order (recomputed from the make seed with the runner's
`--distinct-tasks` rule), and no infrastructure-error row. A row with an error of a model-side class
(`too_long`, `g1_error`, `other_condition`) counts as a failed episode; there are none in the real data.

**Inclusion rule of the registered script.** Two intask episodes are left out of every table except the row
counts: plate-slide seeds 66309 and 66315 (their first observation equals a training one). They stay in
`instances.csv` with `in_analysis` 0 and are counted in `rows_in_file` / `dropped_rows` of `cells.csv`. All
other numbers, including the intask pool of 78 pairs, exclude them.

## Commands

Run from the repository root:

```bash
python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill
python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill --check
python -m unittest discover -s scripts/mt-distill/tests -v
```

`--check` recomputes everything in memory and exits with status 1 if any committed table or figure differs
or is missing. The script also compares its numbers with the report that the registered script printed
(see `report_comparison.csv`) and exits with status 1 if any of them differs. `--skip-report-comparison`
turns that comparison off; the unit tests use it, because they run on synthetic records. Output is
deterministic: sorted rows, fixed number formats, LF line endings, UTF-8. Anyone who has the raw records can
verify them against `tables/raw_files.sha256` (`sha256sum -c`, paths relative to `--runs-root`).

## Outputs

| file | content |
|---|---|
| `tables/cells.csv` | one row per role / task / arm, plus pooled rows |
| `tables/instances.csv` | one row per role / task / instance (seed) / arm |
| `tables/paired_tests.csv` | the registered primary tests, the pre-registered near/far split, descriptive pairs, a sensitivity check |
| `tables/behaviour.csv` | counts with precise definitions (numerator, denominator) per role / task / arm, plus pooled rows |
| `tables/report_comparison.csv` | the numbers of the registered report next to the recomputed ones |
| `tables/raw_files.sha256` | sha256 and relative path of the 80 raw files read |
| `figures/heldout_by_task.svg` | success per held-out task, both arms, exact 95% intervals |
| `figures/paired_discordance.svg` | discordant pairs per held-out task and pooled |
| `figures/success_by_role.svg` | pooled success per role, both arms |

In the tables the arm is `untrained` (folder `base-q17`) or `student` (folder `expert-mt-q17`).

### cells.csv

`row_type` is `cell` or `pooled`. Pooled rows have task `ALL` (the whole role), and for held-out also `NEAR`
and `FAR` (the pre-registered split: near = push, faucet-close, window-close, door-unlock, button-press; far =
the other five). `group` is `train`, `heldout-near`, `heldout-far` or `stage2`. `n` episodes in the analysis;
`successes` episodes whose recorded `success` field is true; `cp_low`, `cp_high` exact Clopper-Pearson 95%
interval; `wilson_low`, `wilson_high` Wilson 95% interval (the interval of the registered report);
`success_inner_any` episodes in which the environment's internal success flag was true at some step (the
recorded `success` field can be false when it is true; see section 3 of the results README);
`error_episodes` episodes with a model-side error row; `steps` total executed steps (the field `num_steps`);
`invalid_steps` steps without a usable action (a random action was executed; counted after the format retry);
`invalid_share` = invalid steps / steps; `episodes_with_invalid`; `episodes_all_invalid` episodes of 30 steps
in which every step was invalid; `mean_steps`; `median_first_success_step` over successful episodes (empty when
there is none); `rows_in_file` and `dropped_rows` (rows in the file and rows left out, cells only).

### instances.csv

`in_analysis` 0 only for the two dropped episodes. `success`, `success_inner_any` (0/1), `num_steps`,
`first_success_step` (empty if none), `invalid_actions`, `replies` (model replies, retries included),
`first_valid_x/y/z/g` the first valid action (empty if no step was valid), `distinct_valid_actions` number of
different valid action vectors in the episode.

### paired_tests.csv

Student against untrained on the instances present in both arms. `only_student`, `only_untrained`, `both`,
`neither` are the 2x2 counts; `p_exact_two_sided` the exact McNemar p (two-sided binomial test on the discordant
pairs, p = 1 when there are none; format `%.4g`); `direction` names the side with more discordant pairs (or more
winning tasks) and carries no significance; `difference` = student rate - untrained rate with the Newcombe-style
square-and-add interval (`newcombe_low/high`, continuity-corrected phi for a positive correlation only, as in the
registered script; written from the formula and not checked against the published tables; it treats pairs as
independent, so it is too narrow when the 30 instances of a task are correlated). `scope` is `pooled`, `task`
or `task-level`. Task-level rows give `task_wins`, `task_ties`, `task_losses` (a task is a win when the student has
more successes than the untrained model on that task) and, where a test is defined, the two-sided exact binomial
(sign test) p over the non-tied tasks, valid only with at least 6 non-tied tasks. `status`:

- `registered-primary`: the two pre-registered primary analyses, both on the held-out role (exact McNemar on
  the 300 pairs; sign test over the 10 tasks).
- `registered-split`: the near/far split of the held-out tasks (counts and McNemar per group).
- `descriptive`: everything else (intask, stage2, per task). Stage 2 has no p value or interval by design.
- `descriptive-sensitivity`: the same two primary analyses recomputed with `success_inner_any` instead of `success`.

### behaviour.csv

Columns: role, task, arm, metric, numerator, denominator. Episodes are the included ones; "step" is an
executed step of the record (`steps`); "valid" means the record's `action_valid` is true.

| metric | numerator / denominator |
|---|---|
| `episodes_reaching_30_steps` | episodes with 30 steps / episodes |
| `episodes_all_steps_invalid` | episodes of 30 steps in which every step is invalid / episodes |
| `successes_with_an_invalid_step` | successful episodes with at least one invalid step / successful episodes |
| `invalid_steps` | invalid steps / steps |
| `invalid_steps_action_not_at_line_start` | invalid steps whose last reply contains `Action:` but never at the start of a line / steps |
| `invalid_steps_action_at_line_start` | invalid steps whose last reply has `Action:` at the start of a line but no usable action (for example a bracket with three numbers) / steps |
| `invalid_steps_no_action_text` | invalid steps whose last reply has no `Action:` / steps |
| `valid_steps_g_below_0`, `_g_0`, `_g_between_0_and_1`, `_g_1_or_more` | valid steps whose gripper value g is < 0, equal to 0, strictly between 0 and 1, >= 1 / valid steps |
| `replies_action_line_only` | replies that are exactly one line `Action: [...]` / all replies (retries included) |
| `repeated_valid_actions` | pairs of consecutive steps that are both valid and have an identical action vector / pairs of consecutive valid steps |
| `episodes_30_steps_one_distinct_valid_action` | episodes of 30 steps whose valid actions are one single vector / episodes of 30 steps |
| `first_valid_g_below_0`, `_g_0`, `_g_between_0_and_1`, `_g_1_or_more` | episodes whose first valid action has that g class / episodes with a valid action |
| `first_valid_xyz_equals_goal_pos` / `_hand_pos` / `_object_pos` | episodes whose first valid action has x, y and z each at most 0.01 (inclusive, plain floating-point comparison) from the position in the first observation (the goal; the hand; the task's object: the first-observation field listed below) / episodes with a valid action. Present only for tasks whose first observation has that field |
| four template probes (below) | held-out tasks only; denominator: episodes with a valid action |

The 0.01 bound is inclusive and some counts sit on it: the stage-2 push untrained `goal_pos` count is 21/50 with the
inclusive bound and 20/50 with a strict one, and the student's dial-turn `object_pos` count is 10/30 (9/30 with a
bound of 0.00999, because one episode differs by 0.009999999999999998).

The probes count first valid actions that match a pattern relative to a position of the first observation, the
three probes below that name a position offset test all three coordinates, each at most 0.02 away (inclusive), while the two faucet-close probes
are special: the dz probe tests the z coordinate only (x and y are unconstrained; tolerance 0.02), and the dx probe is true
when x minus the faucet x is below -0.02 (strict, no tolerance). The probes are `first_valid_dz_0.13_above_faucet` (faucet-close, z offset 0.13 from the faucet),
`first_valid_dx_below_-0.02_of_faucet` (faucet-close, x offset below -0.02), `first_valid_hand_plus_0_-0.1_0.1_g_neg`
(door-unlock, hand position + (0, -0.1, +0.1) and g < 0), `first_valid_button_plus_0_0_0.1_g_pos` (button-press,
button position + (0, 0, +0.1) and g > 0), `first_valid_window_plus_0_0_0.1` (window-close, window position +
(0, 0, +0.1)). The offsets are the ones the verified analysis (an unpublished internal write-up, not in this
repository) reports for the student; the script does not know
which training task they come from, because the demonstrations are not in this repository.

Object field of the first observation used by `first_valid_xyz_equals_object_pos` (the key `OBJECT_KEY` in the
script): `puck_pos` for push, pick-place, reach and plate-slide; `faucet_pos` for faucet-close and faucet-open;
`wndw_pos` for window-close and window-open; `lock_pos` for door-unlock and door-lock; `button_pos` for button-press and
button-press-topdown; `drwr_pos` for drawer-close; `dial_pos` for dial-turn; `peg_pos` for peg-unplug-side; `lid_pos` for
box-close; `mug_pos` for coffee-push; `ball_pos` for basketball.

Pooled rows (`ALL`, `NEAR`, `FAR`) sum the generic metrics over the cells where the metric exists (for example
`first_valid_xyz_equals_goal_pos` pools only the tasks whose observation has a goal position). Thresholds (0.01, 0.02) and class names are this
script's own choices; the verified analysis used its own scripts, and the comparison table lists the values on
which they agree.

### report_comparison.csv

`reference` is a value printed by the report of the registered script (cells, per-task and pooled pairs,
pooled rows, sign-test lines, the primary block, the pairing check; copied from that report when this script
was written) or a value of the verified write-up for the behaviour counts it states; `recomputed` is this
script's value in the same format; `match` is `yes` or `NO`. All 105 rows match.

## Figures

Hand-written SVG with an explicit white background and dark text, so they read the same in light and dark
viewers. Untrained is blue, student orange (slots 1 and 2 of the dataviz reference palette); every mark carries
a direct value label because two of the hues are below 3:1 contrast on white. Whiskers are exact 95%
Clopper-Pearson intervals.

## Tests

`tests/test_summarize.py` checks the exact McNemar p (22:44 gives 0.0092; 3:4 gives 1), the sign test (3 wins and 4
losses is valid and not significant; 2 and 3 is not enough tasks), Wilson and Newcombe values of the held-out
pool, Clopper-Pearson, the expected seed lists, that the embedded plan equals `configs/mt-distill/mt_distill_split.json`,
the invalid-reply classes, and a full run on a synthetic runs root (every cell, both arms): byte-identical rerun,
`--check`, key table values, the 80-line hash list, and refusal of an incomplete cell, a wrong seed list and an
infrastructure error row. The tests need neither the raw records nor the cluster.
