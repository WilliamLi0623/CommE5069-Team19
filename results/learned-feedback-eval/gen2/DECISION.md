# Gen-2: choice of candidate and gate result

Written on 2026-12-11 between 11:09 and 11:16 UTC, after the four development-seed jobs finished. The commit that
adds this file (`681438f`, 11:15:52 UTC) was made before any F-0 or F-1 episode file, log line or summary has been read (`PROTOCOL.md`, A3).
Job 8393 (F-0, Qwen3.5-9B) started at 11:08:36 UTC and was running while this was written; nothing under
`runs_fresh32/` has been opened.

**Result: by the pre-registered rule candidate b is the Gen-2 candidate (130.5 against 112.0 for candidate a;
Gen-1 123.0). The gate failed: Qwen3.5-9B stick-push is 0/30 under candidate b, below Gen-0 (19/30) and Gen-1
(8/30). F-2 is not run; Gen-0 vs Gen-1 is reported alone.** Both models lose all stick-push successes under both
candidates.

The choice, the gate and every score below were recomputed from the raw records by two independent
recomputations (one with the seed-to-layout rule, one that grouped seeds by identical reset observations); both
give the same numbers.

## Runs behind this decision

Facts level, seeds 101-130, `run_vllm_eval.sbatch`, one GPU each, node gpu-1-vm, code commit `5f677b8`.

| Job | Run | Model | Program (sha256, first 12) | Episodes | Elapsed |
|---|---|---|---|---:|---|
| 8389 | D-b | Qwen3.5-9B | `feedback_mw_gen2b.py` (`9e05274aabc2`) | 270 | 42:02 |
| 8390 | D-b | Gemma-4-E4B-it | `feedback_mw_gen2b.py` (`9e05274aabc2`) | 270 | 37:28 |
| 8391 | D-a | Qwen3.5-9B | `feedback_mw_gen2a.py` (`1b41d418ffac`) | 120 | 24:49 |
| 8392 | D-a | Gemma-4-E4B-it | `feedback_mw_gen2a.py` (`1b41d418ffac`) | 120 | 21:21 |

All four jobs completed with exit code 0. Every episode's `meta.json` holds the program hash above and the code
commit; every task folder holds seeds 101-130 exactly once, all finished. `summarize_gen2.py --skip-fresh` reported
no problem. Its tables are in `gen2_dev.csv` and its decision in `gen2_decision.json`.

## Scores

Each cell: successes / seeds, then the layout score out of 18 (A2). Gen-0 and Gen-1 are the earlier runs on the
same seeds. Candidate a was run on the four tasks with an approach stage; on the other five its text is Gen-1's
and its scores are Gen-1's earlier runs, not reruns.

Qwen3.5-9B

| Task | Gen-0 | Gen-1 | Candidate a | Candidate b |
|---|---:|---:|---:|---:|
| reach | 30/30 (18.0) | 30/30 (18.0) | = Gen-1 | 30/30 (18.0) |
| hand-insert | 23/30 (12.0) | 24/30 (13.0) | 16/30 (11.0) | 19/30 (12.0) |
| assembly | 0/30 (0.0) | 0/30 (0.0) | 0/30 (0.0) | 0/30 (0.0) |
| push | 21/30 (12.0) | 24/30 (13.0) | 22/30 (12.0) | 21/30 (11.0) |
| button-press-topdown | 1/30 (1.0) | 4/30 (4.0) | = Gen-1 | 24/30 (15.0) |
| drawer-open | 0/30 (0.0) | 4/30 (3.0) | = Gen-1 | 3/30 (2.0) |
| door-open | 0/30 (0.0) | 0/30 (0.0) | = Gen-1 | 1/30 (1.0) |
| stick-push | 19/30 (12.3) | 8/30 (5.3) | 0/30 (0.0) | 0/30 (0.0) |
| drawer-close | 22/30 (11.0) | 27/30 (16.0) | = Gen-1 | 28/30 (17.0) |
| **Total** | 116/270 (66.3) | 121/270 (72.3) | 103/270 (64.0) | 126/270 (76.0) |

Gemma-4-E4B-it

| Task | Gen-0 | Gen-1 | Candidate a | Candidate b |
|---|---:|---:|---:|---:|
| reach | 30/30 (18.0) | 30/30 (18.0) | = Gen-1 | 30/30 (18.0) |
| hand-insert | 8/30 (5.0) | 12/30 (5.2) | 10/30 (5.5) | 8/30 (5.0) |
| assembly | 0/30 (0.0) | 0/30 (0.0) | 0/30 (0.0) | 0/30 (0.0) |
| push | 12/30 (8.0) | 13/30 (5.0) | 14/30 (8.5) | 16/30 (9.0) |
| button-press-topdown | 0/30 (0.0) | 21/30 (11.0) | = Gen-1 | 22/30 (11.5) |
| drawer-open | 0/30 (0.0) | 0/30 (0.0) | = Gen-1 | 3/30 (2.0) |
| door-open | 0/30 (0.0) | 0/30 (0.0) | = Gen-1 | 0/30 (0.0) |
| stick-push | 8/30 (5.2) | 7/30 (6.5) | 0/30 (0.0) | 0/30 (0.0) |
| drawer-close | 2/30 (2.0) | 6/30 (5.0) | = Gen-1 | 14/30 (9.0) |
| **Total** | 60/270 (38.2) | 89/270 (50.7) | 81/270 (48.0) | 93/270 (54.5) |

Both models

| | Gen-0 | Gen-1 | Candidate a | Candidate b |
|---|---:|---:|---:|---:|
| Selection score (layouts, of 324) | 104.5 | 123.0 | 112.0 | 130.5 |
| Raw successes (of 540) | 176 | 210 | 184 | 219 |

## The rules applied

- **Choice.** Candidate b scores 130.5 and candidate a 112.0. The difference, 18.5, is larger than the band of
  3.0, so the higher score decides: **candidate b**. The raw-count rule gives the same choice (219 vs 184, band 5).
  On the four approach tasks the two candidates tie (Qwen3.5-9B 23.0 and 23.0, Gemma-4-E4B-it 14.0 and 14.0). The
  whole margin comes from the five tasks where candidate a is Gen-1's earlier runs, so it is the same quantity as
  candidate b minus Gen-1 on those five tasks (+12.0 and +6.5) and it includes rerun noise. Candidate a states gaps
  in both directions inside one episode on the approach tasks (new direction in the approach stage, Gen-1's
  afterwards); candidate b uses one direction throughout.
- **Gate.** Two conditions, both required.
  - Qwen3.5-9B stick-push at least 9.0 of 18: it is **0.0** (0/30). Not met.
  - Selection score at least 123.0: it is 130.5. Met.
  - **The gate failed.** The raw-count version also fails, on stick-push alone (0/30 against 15/30); its total
    condition is met (219 against 210). The two versions of the rules agree on the choice and on the gate.
    Candidate a would fail both conditions (stick-push 0.0; 112.0 against 123.0).
- **Direction by model.** Candidate b minus Gen-1 is positive for both models in total (Qwen3.5-9B +3.7,
  Gemma-4-E4B-it +3.8) and negative for both on the four approach tasks taken together. By task the two models
  differ in sign on push (Qwen3.5-9B -2.0, Gemma-4-E4B-it +4.0) and on drawer-open (-1.0 and +2.0). The gate is a
  screening rule and this does not change it.
- **Consequence.** F-2 is not submitted. The fresh-layout retest reports Gen-0 vs Gen-1 (jobs 8393 to 8396).
  No program is changed on the basis of the fresh-layout results (protocol, "No further edits").

## The predictions recorded in A1 against the outcome

First move on stick-push: the first commanded x, y is within 0.02 of `stick_pos` at reset ("to the stick"), else
within 0.02 of the hand's own x, y at reset ("stays"), else "other". At reset the stick is 0.04 to 0.08 from the
hand in x, y on all 30 seeds, so the two classes cannot overlap. "Stays" means no sideways move; the commanded
height still changes (Qwen3.5-9B lowers the hand to z 0.02 or 0.05, Gemma-4-E4B-it raises it to z 0.3 in 29/30
episodes under candidate a and 28/30 under candidate b). Counts are per seed, 30 per cell; the 30 seeds are 18
layouts and seeds on one layout nearly always agree, so a cell holds about 18 independent observations.

| | Gen-0 | Gen-1 | Candidate a | Candidate b |
|---|---|---|---|---|
| Qwen3.5-9B: to the stick / stays / other | 18 / 11 / 1 | 4 / 25 / 1 | 0 / 28 / 2 | 0 / 28 / 2 |
| Gemma-4-E4B-it: to the stick / stays / other | 14 / 16 / 0 | 30 / 0 / 0 | 0 / 30 / 0 | 0 / 30 / 0 |
| Qwen3.5-9B successes | 19 | 8 | 0 | 0 |
| Gemma-4-E4B-it successes | 8 | 7 | 0 | 0 |

- "If the sign direction is the cause, both candidates bring the first move back to the stick": this did not
  happen. Neither candidate produced a first move to the stick in any episode, with either model.
- "If the cause is something else, both candidates stay near Gen-1 (first move 4/30, success 8/30)": the outcome is
  below Gen-1 on both counts and for both models. Qwen3.5-9B: first move to the stick 0/30 (Gen-1 4/30), success
  0/30 (Gen-1 8/30). Gemma-4-E4B-it: first move 0/30 (Gen-1 30/30), success 0/30 (Gen-1 7/30). The gate fails, as
  this prediction said it would.
- "The two candidates' first moves should agree": they did. The two candidates share the approach line, so their
  first prompts are identical in all 240 episode pairs and they are one test of the first move, not two. The
  first replies are identical in 120/120 pairs for Qwen3.5-9B and in 112/120 for Gemma-4-E4B-it (stick-push 29/30).
- "Gen-2 cannot help Gemma through the first move": it changed that first move, away from the stick. Under Gen-1
  Gemma's first action went to the stick's x, y in 30/30 episodes (7/30 solved); under both candidates it kept the
  hand's own x, y in 30/30, and 0/30 were solved.

What the data show and what they do not:

- On stick-push the first prompt of a Gen-1 episode and of the candidate-b episode on the same seed differ in the
  state line only, for both models and all 30 seeds. For Gemma-4-E4B-it, replacing "The hand is +0.07 in x ... from
  stick_pos" by "stick_pos is -0.07 in x ... from hand_pos" changed the first action from the stick's x, y to the
  hand's x, y on every seed. The edit changes the signs and the order of the two names at once, so these runs do
  not say which of the two matters.
- For Qwen3.5-9B the reversal did not restore the first move (18/30 under Gen-0, 4/30 under Gen-1, 0/30 under the
  candidates) or the success (19/30, 8/30, 0/30).
- This is evidence against "reversing the sign repairs the stick-push loss". It does not show what in the Gen-1
  line caused the Qwen3.5-9B drop from Gen-0. One task, development seeds 101-130.

## Candidate b against Gen-1 on the other tasks (development seeds, descriptive)

| Layout score, b minus Gen-1 | Four approach tasks | Five other tasks |
|---|---:|---:|
| Qwen3.5-9B | 23.0 vs 31.3 (-8.3) | 53.0 vs 41.0 (+12.0) |
| Gemma-4-E4B-it | 14.0 vs 16.7 (-2.7) | 40.5 vs 34.0 (+6.5) |

The positive differences are concentrated in Qwen3.5-9B button-press-topdown (4/30 to 24/30, +11.0 of +12.0) and in
Gemma-4-E4B-it drawer-close (6/30 to 14/30, +4.0 of +6.5) and drawer-open (0/30 to 3/30, +2.0). The negative
difference on the approach tasks is stick-push (Qwen3.5-9B -5.3, Gemma-4-E4B-it -6.5); the other three approach
tasks net -3.0 and +3.8. All of these are development-seed differences on 18 layouts per task. They are not tested
on other layouts, and under the protocol they do not lead to a fresh-layout run of candidate b.

## Analysis of the fresh-layout runs now that F-2 is not run

Fixed here before any fresh-layout result is read.

- Two of the four primary tests of A4 remain: Gen-1 vs Gen-0, one per model. The Holm adjustment is over these two
  tests, as `summarize_gen2.py` computes it. The raw p-value times 4, an upper bound for the Holm adjustment over
  the planned four tests, is reported next to it.
- Everything else in A4 stands: the exact two-sided McNemar test per model on the 288 paired episodes, the
  layout-level sign-flip test over the 32 layouts, the per-task discordant counts, and "not established" wherever
  the McNemar test and the sign-flip test disagree at 0.05.
- One descriptive item is added: the stick-push first-move table (definition as above) for Gen-0 and Gen-1 on the
  fresh layouts, because the development seeds showed the two models moving in opposite directions there (first
  move to the stick, Gen-0 to Gen-1: Qwen3.5-9B 18/30 to 4/30, Gemma-4-E4B-it 14/30 to 30/30).
