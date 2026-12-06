# G2 batch: summary tables and figures

`summarize.py` turns the raw per-episode records of the finished G2 batch (LLF-Bench MetaWorld Push,
Qwen3.8-27B-FP8) into small, deterministic tables and SVG figures under `results/g2-batch/`.
Python 3.11+, standard library only; it does not import anything from `scripts/g1-batch`. The raw records are
not in git.

## Experiment in one paragraph

Conditions: **B** the system-prompt hint only, **R** hint plus one fixed reminder sentence after every step,
**C1** hint plus the G1 feedback program, **C2** hint plus G2 (G1 plus one sentence saying how far the hand is
beyond the object toward the goal). One pilot job (make seed 54040, 30 instances, B and C2 only; its success
counts are not a result) and two formal jobs (make seeds 64040 and 74040, 50 instances each, all four
conditions, each instance run once under every condition). Thinking off, temperature 0, at most 30 steps,
episodes stop at the first success.

## What it reads

`--runs-root` is a directory holding the three job folders `p-27b-push-8317`, `f1-27b-push-8322`,
`f2-27b-push-8326`. From each it reads only `config.json` (for the make seed) and
`cells/27b/push/<label>/g<k>.jsonl` (one JSON row per episode). Smoke-test folders, logs, summary and report
files are ignored. Instances are identified by the episode's `seed` field. The **instance index** is the rank of
that seed among the job's distinct seeds in ascending order (0 to 49); an instance is the pair
(make seed, instance index), and two jobs are never merged on `seed` alone. The comparison of two conditions
uses the instances present in both.

## Commands

Run from the repository root:

```bash
python scripts/g2-batch/summarize.py --runs-root <dir with the job folders> --out results/g2-batch
python scripts/g2-batch/summarize.py --runs-root <dir with the job folders> --out results/g2-batch --check
python -m unittest discover -s scripts/g2-batch/tests -v
```

`--check` recomputes everything in memory and exits with status 1 if any committed table or figure differs or
is missing. Output is deterministic: sorted rows, fixed number formats, LF line endings, UTF-8. Anyone who has
the raw records can verify them against `tables/raw_files.sha256` (`sha256sum -c` style, paths relative to
`--runs-root`).

## Outputs

| file | content |
|---|---|
| `tables/cells.csv` | one row per scope and condition (each job, then the pooled formal jobs) |
| `tables/instances.csv` | one row per instance and condition |
| `tables/paired_tests.csv` | paired comparisons: pooled, per make seed, and the pilot pair |
| `tables/behaviour.csv` | counts with the definitions below |
| `tables/raw_files.sha256` | sha256 and relative path of every raw file read (3 configs, 36 cell files) |
| `figures/success_by_condition.svg` | formal stage: success rate with exact 95% intervals, pooled and per make seed |
| `figures/paired_difference.svg` | formal stage, pooled: difference in success rate with the paired Newcombe interval |
| `figures/beyond_condition.svg` | formal stage, pooled: share of read steps on which the geometric condition holds |

A **scope** is a job folder name or `formal-pooled` (the two formal jobs together, 100 instances).

### Statistics

- Exact two-sided McNemar test: two-sided binomial test with p = 0.5 on the discordant pairs, `p = min(1, 2 * P(X <= min(b, c)))`;
  p = 1 when there are no discordant pairs. Written with 4 significant digits. The registered decision rule
  ("passes" = p < 0.05 and the first condition wins more discordant pairs) is the one of the analysis script
  of the experiment.
- Success rates carry exact Clopper-Pearson 95% intervals (bisection on the binomial tail).
- The interval of a paired difference (first minus second) is the paired Newcombe interval, method 10: Wilson
  limits combined with phi, with the continuity correction of the numerator of phi applied only when the
  numerator is positive (`C > n/2` gives `C - n/2`; `0 <= C <= n/2` gives 0; `C < 0` is unchanged) and phi = 0
  when any marginal is 0. This is the same formula as `distill/g2_batch_report.py` of the experiment code
  (the registered analysis script, in the experiment code repository, not in this repository; available from the
  author), copied; the tests check it against the registered values.

### cells.csv

`n` episodes; `successes` episodes with `success` true and no error; `success_rate`; `cp95_low`, `cp95_high`;
`errored_episodes` (rows with `errored` true or a non-empty `error`; they count as failures and the script
warns, because it does not separate error classes; there are none in the real data);
`episodes_with_random_action` and `random_steps` (a step is a random-action step when `action_valid` is
false: the reply could not be parsed and the system executed a random action); `mean_steps` mean `num_steps`
per episode; `max_prompt_tokens` maximum `prompt_tokens` over all model calls.

### instances.csv

`job`, `stage` (pilot or formal), `make_seed`, `instance` (index), `seed` (the episode seed), `label`,
`success`, `num_steps`, `first_success_step` (empty if never), `random_steps`, `errored`.

### paired_tests.csv

Each row compares `first` with `second`. `n`, `both`, `only_first`, `only_second`, `neither` are the 2x2 counts
over the instances present in both conditions; `difference` is the first success rate minus the second, with
`diff_ci95_low`, `diff_ci95_high`; `p_exact_two_sided` is filled only for rows that are tested. `direction` is
`first`, `second` or `tie`: which condition wins more discordant pairs. `role`:

- `primary-1`: pooled, C2 vs B. `primary-2`: pooled, C2 vs R. They are tested in this fixed order, and step 2
  is tested only if step 1 passed (p < 0.05 and C2 wins more discordant pairs). In the real data step 1 did
  not pass, so the `primary-2` row has no p and its `test_status` says "not tested (step 1 did not pass)".
- `descriptive`: every other pooled pair (C2 vs C1, C1 vs B, R vs B, C1 vs R) and every per-make-seed row.
  `registered_as` says whether the pair was one of the registered exploratory comparisons (E1: C2 vs C1,
  E2: C1 vs B, E3: R vs B), and "not in the registered list" for C1 vs R, which this script adds. Pooled
  descriptive rows carry a p value labelled "uncorrected, exploratory". Per-make-seed rows carry counts and
  an interval but never a p value (registered: reported, never tested).
- `pilot`: the pilot pair C2 vs B, counts only, with no difference, interval or p (the pilot is not a result).

### behaviour.csv

Each row is `numerator` over `denominator` for one scope and condition. Definitions:

- An episode has T steps (at most 30). **Read steps** are steps 1 to T-1: the feedback of the last step is
  computed and logged but no action follows it, so the agent never reads it.
- `read_steps`: number of read steps over episodes (denominator: the number of episodes of the scope and
  condition, so the ratio is the mean number of read steps per episode).
- `read_steps_with_nonempty_feedback`: read steps whose logged `shown_feedback` is not empty.
- `read_steps_with_beyond_sentence`: read steps whose `shown_feedback` contains the text "Measured along the
  straight line from the object to the goal" (the start of the BEYOND sentence). The same count is also given
  over read steps of successful episodes and of failed episodes (`..._in_success_episodes`,
  `..._in_failure_episodes`; the denominator is the read steps of those episodes).
- `episodes_with_beyond_sentence`: episodes with at least one such read step (denominator: the number of
  episodes); also split into `success_episodes_...` and `failure_episodes_...` (denominators: successful and
  failed episodes).
- `first_beyond_step_sum`: over those episodes, the sum of the first read step showing the sentence; divide by
  the denominator (the number of such episodes) for the mean first step.
- `read_steps_beyond_condition_holds`: read steps at which the geometric condition of G2 holds, computed from
  the step's logged observation with the integer test of the G2 rule: positions rounded to integer thousandths
  (half away from zero, as G1 and G2 do; the choice between half-up and half-even changes no count in the real
  data),
  horizontal plane only, silent if the object is closer than 0.010 to the goal, otherwise true if the hand is at
  least 0.040 further toward the goal than the object measured along the object-to-goal line. For B, R and C1
  this is a counterfactual: those conditions never show the sentence. The Push observation has no gripper
  field, so the activation condition of G2 is always met.
- `read_steps_beyond_shown_differs_from_condition` (C2 only): read steps at which "sentence shown" and
  "condition holds" disagree. It is 0 in the real data.
- `successes_within_5_steps`, `successes_after_step_10`: successful episodes with `first_success_step` at most 5,
  or more than 10 (denominator: successful episodes). `steps_to_success_sum`: sum of `first_success_step` over
  successful episodes (denominator: successful episodes; divide for the mean).
- `failed_episodes_with_30_steps`: failed episodes with `num_steps` equal to 30 (denominator: failed episodes).

These are descriptive counts, not tests. The analyses of the verified write-up that need the agent's
replies, the next action or an object-path classification are not recomputed by this script.

## Figures

Hand-written SVG with an explicit white background and dark text, so they read the same in light and dark
viewers. One colour per condition everywhere (B orange, R aqua, C1 yellow, C2 blue); every mark carries a direct
value label. Whiskers in `success_by_condition.svg` are exact 95% Clopper-Pearson intervals;
`paired_difference.svg` shows the paired Newcombe interval.

## Tests

`tests/test_summarize.py` checks the exact McNemar p against known values (for example 9:10 gives 1,
6:8 gives 0.7905, 10:4 gives 0.1796, 30:0 gives 1.863e-09), Clopper-Pearson (54/100, 0/50, 50/50), the paired
Newcombe interval against the registered values for C2 vs B (44, 9, 10, 37 gives -0.010 [-0.096, +0.076]) and C2
vs C1, the BEYOND geometry on worked cases (a fire, silent cases, the 0.040 boundary, the 0.010 goal distance),
and runs the whole pipeline, including `--check` and a byte-identical second run, on small synthetic job
folders (no raw records needed).
