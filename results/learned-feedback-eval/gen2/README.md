# Gen-2 and the fresh-layout retest: results

Protocol: [`PROTOCOL.md`](PROTOCOL.md) (with Amendment 1; A1 to A7 below are its numbered clauses). Choice of the
Gen-2 candidate and the gate: [`DECISION.md`](DECISION.md), committed before any fresh-layout result was read. This
file reports the fresh-layout runs, which finished on 2026-12-11 at 14:10 UTC.

Gen-0, Gen-1 and Gen-2 are three versions of the facts-level text (A6); "facts" is not one fixed level across
them. Gen-0 states an unsigned horizontal distance, with a signed height difference on some lines. Gen-1 states a
signed gap on each axis. Two recorded state lines from the first step of seed 201 (the line after the stage
header), Gen-0 then Gen-1:

- stick-push: "The hand is 0.08 sideways from stick_pos" / "The hand is +0.08 in x, -0.01 in y, and +0.17 in z from
  stick_pos".
- button-press-topdown: "The hand is 0.49 sideways from the contact point (over button_pos, 0.04 above it) and -0.15
  from it in z" / "The hand is -0.01 in x, -0.49 in y, and -0.15 in z from the contact point (x = button_pos x,
  y = button_pos y, z = button_pos z +0.04)".

The planner, the knowledge files and the instruction text are the same in all three programs.

## Summary

- **Gen-2 was not run on the fresh layouts.** On the development seeds no stick-push episode was solved under
  either candidate, with either model (0/30 in each of the four cells), so the gate failed on Qwen3.5-9B stick-push
  (`DECISION.md`). The retest is Gen-0 against Gen-1.
- **Qwen3.5-9B: Gen-1 solves more fresh-layout episodes than Gen-0, 133/288 against 112/288.** 33 episodes are
  solved only under Gen-1 and 12 only under Gen-0. Both pre-registered tests for this model are below 0.05: McNemar
  p = 0.0025 and layout-level sign-flip p = 0.012 (times four, the bound for the four comparisons planned in A4:
  0.0098 and 0.048). Eight of the nine tasks have a higher count under Gen-1, by 1 to 7 episodes, and none a lower
  one; the per-task counts are reported without a test. Without button-press-topdown, the task with the largest
  difference, the McNemar p-value is 0.034 and the sign-flip p-value 0.053.
- **Gemma-4-E4B-it: no difference is shown, 82/288 under Gen-1 against 72/288 under Gen-0.** 39 episodes are solved
  only under Gen-1 and 29 only under Gen-0 (McNemar p = 0.27, sign-flip p = 0.13). The total combines opposite
  per-task differences, reported without a test: button-press-topdown goes from 0/32 to 23/32 and push from 15/32
  to 5/32. Two of the nine leave-one-task-out looks, which are descriptive and not corrected for the number of
  looks: without button-press-topdown Gen-1 is below Gen-0 (Gen-1 59, Gen-0 72 of 256; McNemar p = 0.072, sign-flip
  p = 0.059); without push it is above (Gen-1 77, Gen-0 57 of 256; McNemar p = 0.012, sign-flip p = 0.002).
- **For Qwen3.5-9B the stick-push drop under Gen-1 is not seen on the fresh layouts.** On the development seeds (30
  seeds on 18 layouts) it went from 19/30 to 8/30. Here it goes from 12/32 to 14/32 (6 seeds solved only under
  Gen-1, 4 only under Gen-0). The first move, as defined under "Stick-push: first move", still goes to the stick
  less often under Gen-1 (11 to 6 of 32).

These are results for nine tasks, two models and 32 layouts of one layout pool, with each program run once (see
"Limits").

## Runs

Facts level, temperature 0, at most 30 steps, `run_vllm_eval.sbatch`, one GPU each, node gpu-1-vm, code commit
`5f677b8`. Thinking was off: the jobs were submitted with `TEMPLATE_KWARGS={"enable_thinking":false}`, and each
model-server log shows `default_chat_template_kwargs: {'enable_thinking': False}`; `meta.json` does not record this
setting. Seeds: the 32 fresh-layout seeds listed in `PROTOCOL.md`. Tasks: the nine of the protocol. 288 episodes
per run.

| Job | Run | Model | Program (sha256, first 12) | Episodes | Elapsed |
|---|---|---|---|---:|---|
| 8393 | F-0 | Qwen3.5-9B | `feedback_mw.py` (`88c72993b4fc`) | 288 | 48:23 |
| 8394 | F-1 | Qwen3.5-9B | `feedback_mw_gen1.py` (`5356fb6a3d51`) | 288 | 47:10 |
| 8395 | F-0 | Gemma-4-E4B-it | `feedback_mw.py` (`88c72993b4fc`) | 288 | 44:03 |
| 8396 | F-1 | Gemma-4-E4B-it | `feedback_mw_gen1.py` (`5356fb6a3d51`) | 288 | 42:22 |

Gen-0 is `scripts/learned-feedback/feedback_mw.py` on branch `waitingweng/initial`; it is not on `main`. Gen-1 is
`scripts/learned-feedback-eval/feedback_mw_gen1.py`.

All four jobs completed with exit code 0. F-2 was not submitted. GPU time: 3.0 hours for these four jobs and 2.1
hours for the four development-seed jobs of `DECISION.md`.

Checks on the records (A4, and further checks):

- `summarize_gen2.py` checks seeds, completeness and program hash, and reported no problem: each of the 36 task
  folders (four runs, nine tasks) holds exactly the 32 seeds, each once, all finished, with the program hash above.
  Checked separately on all 1152 episodes: `meta.json` holds the code commit, level facts, temperature 0 and 30
  steps.
- The 32 seeds select 32 different layouts, none of them selected by seeds 101-130.
- For every task and seed the start observation is identical in all four runs (288 of 288). The 32 seeds give 32
  distinct start observations on seven tasks and 30 on drawer-open and drawer-close, as noted in A4.
- The success in `summary.json` equals the environment's success flag in `steps.jsonl` in 1152 of 1152 episodes.
- One reply in 25,636 decisions was invalid (see "Notes on the evaluator").

## Successes by task

32 episodes per cell. "Only Gen-1 / only Gen-0" are the paired episodes (same task and seed) that one program
solved and the other did not.

| Task | Qwen3.5-9B Gen-0 | Gen-1 | only Gen-1 / only Gen-0 | Gemma-4-E4B-it Gen-0 | Gen-1 | only Gen-1 / only Gen-0 |
|---|---:|---:|---:|---:|---:|---:|
| reach | 31 | 32 | 1 / 0 | 32 | 32 | 0 / 0 |
| hand-insert | 21 | 23 | 6 / 4 | 8 | 4 | 1 / 5 |
| assembly | 0 | 0 | 0 / 0 | 0 | 0 | 0 / 0 |
| push | 22 | 24 | 4 / 2 | 15 | 5 | 0 / 10 |
| button-press-topdown | 0 | 7 | 7 / 0 | 0 | 23 | 23 / 0 |
| drawer-open | 0 | 3 | 3 / 0 | 0 | 0 | 0 / 0 |
| door-open | 0 | 1 | 1 / 0 | 1 | 0 | 0 / 1 |
| stick-push | 12 | 14 | 6 / 4 | 5 | 9 | 9 / 5 |
| drawer-close | 26 | 29 | 5 / 2 | 11 | 9 | 6 / 8 |
| **Nine tasks (of 288)** | **112** | **133** | **33 / 12** | **72** | **82** | **39 / 29** |

Tasks higher / lower / equal under Gen-1: Qwen3.5-9B 8 / 0 / 1, Gemma-4-E4B-it 2 / 4 / 3.

## Tests

Gen-1 against Gen-0, per model, as fixed in A4 and in the last section of `DECISION.md`. McNemar: exact, two-sided,
on the 288 paired episodes. Sign-flip: exact, two-sided, on the 32 per-layout differences in the number of tasks
solved (0 to 9).

Adjustment for the number of comparisons. A4 planned four comparisons (Gen-1 against Gen-0 and Gen-2 against
Gen-1, per model). Without F-2 two remain, one per model. "Holm (2)" is the Holm adjustment over these two, applied
separately to the McNemar p-values and to the sign-flip p-values, as `summarize_gen2.py` computes it and as
`DECISION.md` fixed before the results were read. "x 4" is the raw p-value times four (capped at 1), which is at
least the Holm value over the four comparisons planned in A4.

| Model | Test | Statistic | p | Holm (2) | x 4 |
|---|---|---|---:|---:|---:|
| Qwen3.5-9B | McNemar | 33 only Gen-1, 12 only Gen-0 | 0.0025 | 0.0049 | 0.0098 |
| Qwen3.5-9B | Sign-flip | sum of differences +21 | 0.0121 | 0.0241 | 0.0482 |
| Gemma-4-E4B-it | McNemar | 39 only Gen-1, 29 only Gen-0 | 0.2750 | 0.2750 | 1.0000 |
| Gemma-4-E4B-it | Sign-flip | sum of differences +10 | 0.1345 | 0.1345 | 0.5381 |

Layouts with more / fewer / the same number of tasks solved under Gen-1: Qwen3.5-9B 16 / 6 / 10, Gemma-4-E4B-it
12 / 7 / 13.

Reading by the rule of A4 (a difference is "not established" where the two tests disagree at 0.05):

- **Qwen3.5-9B:** the two tests agree below 0.05, raw, with Holm over the two models, and times four. Gen-1 solves
  more episodes than Gen-0 on these layouts. The figure that corresponds to the four comparisons planned, the
  sign-flip p-value times four, is 0.048.
- **Gemma-4-E4B-it:** the two tests agree above 0.05. No difference between Gen-1 and Gen-0 is shown in the total.

The McNemar test treats the 288 pairs as independent although the nine tasks of one seed share a layout; the
sign-flip test does not need that. The two models are not pooled.

## How far the totals rest on one task or one layout

Not pre-registered; descriptive, with no correction for the number of looks.

| Without button-press-topdown (256 pairs) | Gen-0 | Gen-1 | only Gen-1 / only Gen-0 | McNemar p | Sum of layout differences | Sign-flip p |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 112 | 126 | 26 / 12 | 0.034 | +14 | 0.053 |
| Gemma-4-E4B-it | 72 | 59 | 16 / 29 | 0.072 | -13 | 0.059 |

- **Qwen3.5-9B.** Leaving out any one task keeps the McNemar p-value below 0.05 (0.002 to 0.034). The sign-flip
  p-value stays below 0.05 for eight of the nine deletions; without button-press-topdown it is 0.053. Leaving out
  any one layout keeps both below 0.05 (McNemar 0.0006 to 0.008, sign-flip 0.004 to 0.023). Button-press-topdown
  carries 7 of the net 21 episodes. A plain exact two-sided sign test on the 22 layouts that differ (16 up, 6 down;
  the 10 ties dropped) gives p = 0.052.
- **Gemma-4-E4B-it.** The net +10 is button-press-topdown alone (+23); the other eight tasks sum to -13. Leaving
  out push gives Gen-0 57 and Gen-1 77 of 256 (McNemar p = 0.012, sign-flip p = 0.002); the sign-flip p-value is
  also below 0.05 without hand-insert (0.028) or without drawer-close (0.048). Leaving out any one layout never
  brings either test below 0.05 (McNemar 0.21 to 0.46, sign-flip 0.09 to 0.25).
- On the four layouts that no seed from 1 to 130 selects (seeds 205, 219, 282, 300) Gen-1 is above Gen-0 as on the
  other 28, with no test: Qwen3.5-9B 18 against 14 of 36 (other 28 layouts: 115 against 98 of 252), Gemma-4-E4B-it
  13 against 7 of 36 (69 against 65 of 252).
- The per-layout differences of the two models are not clearly related (same sign on 7 layouts, opposite on 5, at
  least one of them zero on 20).

## Stick-push: first move

`DECISION.md` fixed one descriptive item in advance: the first-move counts for Gen-0 and Gen-1 on the fresh
layouts, with this definition. The first commanded x, y is within 0.02 of `stick_pos` at reset ("to the stick"),
else within 0.02 of the hand's own x, y at reset ("stays"), else "other". On the fresh layouts the stick is 0.037
to 0.087 from the hand in x, y at reset, and no first move falls in both classes. The rows "successes" and "solved
among stays", the paired counts and the distance comparison below were not fixed in advance. Development seeds: 30
episodes on 18 layouts. Fresh layouts: 32 episodes on 32 layouts.

| | Dev Gen-0 | Dev Gen-1 | Fresh Gen-0 | Fresh Gen-1 |
|---|---|---|---|---|
| Qwen3.5-9B: to the stick / stays / other | 18 / 11 / 1 | 4 / 25 / 1 | 11 / 16 / 5 | 6 / 24 / 2 |
| Qwen3.5-9B: successes | 19/30 | 8/30 | 12/32 | 14/32 |
| Qwen3.5-9B: solved among "stays" | 2/11 | 4/25 | 2/16 | 9/24 |
| Gemma-4-E4B-it: to the stick / stays / other | 14 / 16 / 0 | 30 / 0 / 0 | 22 / 10 / 0 | 32 / 0 / 0 |
| Gemma-4-E4B-it: successes | 8/30 | 7/30 | 5/32 | 9/32 |

- **Qwen3.5-9B.** Under Gen-1 the first move goes to the stick less often on the fresh layouts too (11 to 6;
  paired: 7 seeds change from "to the stick" to "stays", 2 change to "to the stick"), a smaller shift than on the
  development seeds (18 to 4). The successes do not fall with it: 12 to 14 (6 seeds solved only under Gen-1, 4
  only under Gen-0), against 19 to 8 on the development seeds (3 and 14). On the fresh layouts 9 of the 24 "stays"
  episodes under Gen-1 were solved. Qwen3.5-9B's Gen-0 successes are lower on the fresh layouts (12/32) than on the
  development seeds (19/30, on 18 layouts).
- **Gemma-4-E4B-it.** Under Gen-1 the first move goes to the stick in every episode of both seed sets (62 of 62);
  16 of those 62 are solved.
- The fresh layouts place the stick closer to the hand than the development layouts (horizontal distance at reset:
  median 0.054 against 0.070; below 0.05 on 12 of 32 layouts against 5 of 30 seeds). The stick is on the same side
  of the hand in x on all 62 starts. Under Gen-1, Qwen3.5-9B's first moves to the stick are nearly all on starts
  with a distance of 0.07 or more (9 of its 10 over both seed sets), but 17 further starts at that distance are
  "stays". These are counts; the records do not show why the model stays or why "stays" episodes are solved more
  often on the fresh layouts.

## Development seeds against fresh layouts

Successes under Gen-0 and Gen-1, and the difference. The Gen-1 text was designed on the development seeds
(101-130) and was first evaluated on them.

| Task | Qwen3.5-9B dev (of 30) | Qwen3.5-9B fresh (of 32) | Gemma-4-E4B-it dev (of 30) | Gemma-4-E4B-it fresh (of 32) |
|---|---|---|---|---|
| reach | 30, 30 (0) | 31, 32 (+1) | 30, 30 (0) | 32, 32 (0) |
| hand-insert | 23, 24 (+1) | 21, 23 (+2) | 8, 12 (+4) | 8, 4 (-4) |
| assembly | 0, 0 (0) | 0, 0 (0) | 0, 0 (0) | 0, 0 (0) |
| push | 21, 24 (+3) | 22, 24 (+2) | 12, 13 (+1) | 15, 5 (-10) |
| button-press-topdown | 1, 4 (+3) | 0, 7 (+7) | 0, 21 (+21) | 0, 23 (+23) |
| drawer-open | 0, 4 (+4) | 0, 3 (+3) | 0, 0 (0) | 0, 0 (0) |
| door-open | 0, 0 (0) | 0, 1 (+1) | 0, 0 (0) | 1, 0 (-1) |
| stick-push | 19, 8 (-11) | 12, 14 (+2) | 8, 7 (-1) | 5, 9 (+4) |
| drawer-close | 22, 27 (+5) | 26, 29 (+3) | 2, 6 (+4) | 11, 9 (-2) |
| **Total** | 116, 121 of 270 (+5) | 112, 133 of 288 (+21) | 60, 89 of 270 (+29) | 72, 82 of 288 (+10) |

Development cells count seeds. The 30 seeds are 18 layouts, and seeds on one layout nearly always agree (A2), so a
development cell holds about 18 independent observations; in layout scores (of 162) the development differences
are +6.0 for Qwen3.5-9B and +12.5 for Gemma-4-E4B-it. The two seed sets are not compared with a test.

- **Qwen3.5-9B:** five tasks have the same sign in both sets (hand-insert, push, button-press-topdown,
  drawer-open, drawer-close), two are 0 on the development seeds and +1 on the fresh layouts, stick-push has the
  opposite sign, and assembly is 0 in both.
- **Gemma-4-E4B-it:** button-press-topdown is the one task with the same sign in both sets (+21, +23). Hand-insert,
  push, stick-push and drawer-close change sign.

## What the records show, by task (descriptive)

Counts from the recorded actions and states on the fresh layouts, chosen after the results were seen and not
adjusted for the number of looks. They describe what the models did under each text and where the first target
fell; they do not identify a cause.

**Button-press-topdown** (Qwen3.5-9B 0 to 7, Gemma-4-E4B-it 0 to 23). Both texts name a contact point 0.04 above
`button_pos`; the two wordings are quoted at the top of this file.

- Gemma-4-E4B-it: the first commanded height is 0.35 (the contact point) in 28 of 32 episodes under Gen-1 and 0.21
  to 0.25 in all 32 under Gen-0. Under Gen-1, 20 of the 32 first targets are within 0.03 of `button_pos` in x, y
  (19 within 0.02) and all 20 are solved; of the 12 others, 3 are solved and 9 fail. The 23 solved episodes take
  6.2 steps on average. Under Gen-0, 20 first targets are also within 0.03 and none of the 32 episodes is solved;
  every Gen-0 episode repeats one action for ten or more steps in a row.
- Qwen3.5-9B: the first commanded height is within 0.01 of `button_pos` z in 32 of 32 episodes under Gen-1 (equal
  in 30); under Gen-0 it is within 0.005 of the hand's own height in 21 of 32 (equal in 19), and those 21 never
  leave the first stage. The
  second stage ("press") is reached in 24 of 32 episodes under Gen-1 and in 5 of 32 under Gen-0. The 7 solved
  episodes take 15 to 30 steps.

**Push, Gemma-4-E4B-it** (15 to 5; no seed gained, 10 lost). The first target is on the puck in x, y (within 0.03)
about equally often, 18 episodes under Gen-0 and 19 under Gen-1, but its height is above 0.22 in 13 of those 19
under Gen-1 and in none of the 18 under Gen-0. Solved: 13 of 18 under Gen-0; 3 of 13 (high) and 2 of 6 (low) under
Gen-1. All 27 failures under Gen-1 end in the approach stage. On the development seeds Gen-1 produced the same
high first targets (0.30 in 24 of 30) and solved 10 of the 15 that were on the puck and above 0.22 (fresh layouts:
3 of 13), so the records do not show what differs on the fresh layouts.

**Drawer-close, Gemma-4-E4B-it** (11 to 9; 6 gained, 8 lost). The gains and losses fall on different layouts, in
groups cut at 0.03 after the fact (10, 10 and 12 layouts, no test). Drawer more than 0.03 to the +x side of the
hand: 9 of 10 under Gen-0, 1 of 10 under Gen-1. Within 0.03: 2 of 10 and 6 of 10. More than 0.03 to the -x side: 0
of 12 and 2 of 12. All 8 lost seeds are in the first group. 3 of the 6 gained seeds (206, 258, 267) are episodes
whose first Gen-1 reply was misread by the parser (see "Notes on the evaluator").

**Hand-insert, Gemma-4-E4B-it** (8 to 4; 1 gained, 5 lost). No single pattern: the first target is on the object
(within 0.03 in x, y) equally often, 18 and 17 episodes, and all five lost episodes reach the carry stage under
Gen-1.

**Qwen3.5-9B, other tasks.** Drawer-open 0 to 3 (solved at steps 16, 26, 28). Drawer-close 26 to 29 (5 gained, 2
lost); the second stage is reached in 30 of 32 episodes under Gen-1 and 19 of 32 under Gen-0. Hand-insert 6 gained,
4 lost; push 4 gained, 2 lost. The one reach failure under Gen-0 (seed 256) repeats one action for 30 steps and
stays about 0.0506 from the target (the environment's distance), against a success threshold of 0.05.

Between the two programs the full action sequence of a paired episode is identical in 12 of 288 pairs for
Qwen3.5-9B and 22 of 288 for Gemma-4-E4B-it. No program was run twice on the same seeds, so these runs do not
separate the effect of the text from run-to-run variation at temperature 0.

## Notes on the evaluator

The same parser ran every program, but its effect is not the same in every run: the misread replies of the first
note occur only for Gemma-4-E4B-it under Gen-1, so they touch one side of that comparison.

- **Replies with arithmetic are misread without being flagged.** These replies carry no "Action:" label, and for
  such replies the parser takes the first four numbers. Gemma-4-E4B-it under Gen-1 wrote `[x, y, 0.14 - 0.05, g]`
  as its first reply in 11 drawer-close episodes; the parser used z = 0.14 and gripper = 0.05. One reach reply
  (`0.159 + 0.04` in the z slot) is misread the same way: z = 0.159, gripper = 0.04. No such reply occurs under
  Gen-0 or with Qwen3.5-9B. Removing these 12 pairs from both programs gives Gemma-4-E4B-it Gen-0 69 and Gen-1 76
  of 276, instead of 72 and 82 of 288; no task changes direction (drawer-close becomes Gen-0 9 and Gen-1 4 of 21).
  The same replies occur on the development seeds (12 of 30 drawer-close first replies under Gen-1).
- **Other reply deviations are minor.** Six Gemma-4-E4B-it replies under Gen-1 are four numbers separated by
  spaces and parse to the same numbers. 25 replies hold a value above 1, which is clipped to 1.0 (Qwen3.5-9B: 2
  under Gen-0, 15 under Gen-1; Gemma-4-E4B-it: 8 under Gen-1). One reply was invalid: Qwen3.5-9B under Gen-1,
  door-open, seed 360, step 29, three numbers; the hand was held in place. All 13 episodes with such a reply (12
  with clipped replies, 1 with the invalid one) fail under both programs.
- **In some stick-push failures the object came within 0.12 of the goal and the success flag stayed false.** The
  instruction says "Success: obj_pos within 0.12 of goal_pos". On the fresh layouts this happened
  in 10 of Qwen3.5-9B's 20 failed episodes under Gen-0 and 6 of 18 under Gen-1 (Gemma-4-E4B-it: 1 of 27 and 2 of
  23). In each of these Qwen3.5-9B episodes the stick was not lifted (it rose by 0.007 at most), and in every
  solved Qwen3.5-9B stick-push episode it was (by 0.022 or more). The records do not show the environment's rule.

## Limits

- **What "fresh" means (A5).** The 32 layouts were not used by seeds 101-130, on which the Gen-1 text was designed.
  They are not new to the planner: seeds 1-100 of its no-LLM benchmark select 28 of the 32. The planner is shared
  by both programs, so this bears first on the absolute success rates of both. These runs do not test whether it
  also changes the difference between the texts.
- One layout pool, nine tasks, two models. The results say nothing about other layout pools or about tasks without
  their own knowledge file.
- The two programs differ in several elements of the text (A6), so a difference is a difference between two texts,
  not between single features. Each program was run once per cell at temperature 0; the runs do not separate the
  effect of the text from run-to-run variation.
- Pre-registered are the McNemar and layout-level sign-flip tests of Gen-1 against Gen-0 for each model (with Holm
  and the times-four bound), the per-task counts, and the stick-push first-move counts. Every other number here is
  descriptive and not corrected for the number of looks. Per-task differences rest on 0 to 23 discordant pairs.
- McNemar treats the 288 pairs as independent although the nine tasks of one seed share a layout; the sign-flip
  test on the 32 layouts does not.
- The 30 development seeds are 18 layouts, and seeds on one layout nearly always agree (A2); development counts are
  not 30 independent observations.
- Gemma-4-E4B-it under Gen-1 has 12 first replies that the evaluator misread (see "Notes on the evaluator").
- The Gen-2 candidates were run on the development seeds only. Their differences from Gen-1 on other tasks
  (`DECISION.md`) are untested on other layouts.
- No program was changed on the basis of these results (protocol, "No further edits"). A later version needs
  layouts outside both seed sets.

## Files

| File | Content |
|---|---|
| `gen2_fresh32.csv` | successes per model, task and program on the fresh layouts |
| `gen2_fresh32_per_task.csv` | per task: successes, the two discordant counts, pairs |
| `gen2_fresh32_tests.csv` | the tests above, with Holm-adjusted p-values (the "x 4" column is computed from this file) |
| `gen2_dev.csv`, `gen2_decision.json` | development-seed scores, choice and gate (`DECISION.md`) |

Produced on the cluster by `python3 summarize_gen2.py --runs runs --fresh runs_fresh32 --out gen2_out_full`
(script sha256 `02238a9749c8`), run on a compute node without a GPU. The raw episode records stay on the cluster
(`runs_fresh32/<model>-gen{0,1}/facts/`) and are not in git.

## Verification

Two independent recomputations from the raw records, one written from the protocol text and one written without
access to the summary script or its output, reproduce every count and p-value in "Successes by task" and "Tests".
The descriptive sections come from four further analyses of the records; a separate checker recomputed most of
their numbers, and its corrections are applied here. This file was then audited against the records and the protocol,
and the points raised are applied. Not verified: the cause of any difference, run-to-run reproducibility of a
single program, and the environment's success rule for stick-push.
