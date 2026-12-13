# Extension 1: Gen-0 against Gen-1 on larger models (fresh layouts)

Written on 2026-12-12 (Taipei), before any run below was submitted. The commit that adds this file is the
`CODE_COMMIT` recorded in every job of this extension. This file does not change `PROTOCOL.md` or its Amendment 1;
"A4", "A5" and "A7" below are the items of that amendment. Results will go into a separate file in this folder.

This extension was planned after the fresh-layout results for Qwen3.5-9B and Gemma-4-E4B-it had been read
(`README.md` in this folder). It adds models. It changes no program, prompt, parser, task, seed or setting, so the
rule of `PROTOCOL.md` (no program is changed on the basis of the fresh-layout results) is not touched. The 32 fresh
layouts are looked at again with other models; they are not new data for the two models already tested.

## Question

For each added model: does the Gen-1 facts text change the number of solved episodes relative to the Gen-0 facts
text on the 32 fresh layouts of the nine retest tasks?

The two models tested so far gave: Qwen3.5-9B 112 against 133 of 288 (exact McNemar p = 0.0025, layout-level
sign-flip p = 0.012); Gemma-4-E4B-it 72 against 82 of 288 (p = 0.27 and 0.13).

## What is held fixed

- **Programs.** Gen-0 `feedback_mw.py` (sha256 first 12: `88c72993b4fc`; on commit `f3e39d1`, not on `main`) and
  Gen-1 `feedback_mw_gen1.py` (`5356fb6a3d51`). No Gen-2 arm.
- **Evaluator.** `run_vllm_meta.py` (`098bf0e319d6`) and `run_vllm_eval.sbatch` (`ba2e4daae4c8`). The copies in the
  cluster working directory have the same hashes as the files on `main` at commit `6909491` (checked on 2026-12-12).
  The action parser is unchanged.
- **Settings.** Facts level, at most 30 steps, temperature 0, `max_tokens` 256, the `vllm serve` arguments of the
  job script (`--max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 16 --seed 0`), vLLM 0.34.0,
  thinking off through `TEMPLATE_KWARGS='{"enable_thinking":false}'`, one run per program, one GPU per job.
- **Tasks.** reach, hand-insert, assembly, push, button-press-topdown, drawer-open, door-open, stick-push,
  drawer-close.
- **Seeds.** The 32 fresh-layout seeds, one per layout that seeds 101-130 never select (last line of
  `fresh_layout_seeds.py`): 201 202 204 205 206 209 218 219 222 223 233 235 237 238 239 247 248 251 253 256 257 258
  267 270 282 283 300 307 311 326 355 360. The smoke test uses development seeds 101 and 102 only.
- **Node.** Both programs of one model run on the same node: Qwen3-14B on `gpu-1-vm`, Qwen3.8-27B-FP8 on
  `gpu-8-vm`. The node of every job is recorded from the Slurm accounting. The two nodes are not assumed to give
  identical numerics; no comparison is made between runs on different nodes.

## Models

| Model | Role | Cached id | Notes |
|---|---|---|---|
| Qwen3-14B | primary | `Qwen/Qwen3-14B` | Ran in this evaluator before (jobs `8379`, `8380`); the vLLM log of job `8379` shows `enable_thinking: False` among the default chat-template arguments. |
| Qwen3.8-27B-FP8 | primary, only if smoke test S1 passes | `Qwen/Qwen3.8-27B-FP8`, snapshot `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | Never ran in this evaluator. Its chat template has a branch for `enable_thinking` false. |

No other model is added. Model size is not a design variable: the four models (Gemma-4-E4B-it, Qwen3.5-9B,
Qwen3-14B, Qwen3.8-27B-FP8) differ in family, generation, post-training and, for the 27B, numeric precision.

## Smoke test S1 (before the 27B runs)

Qwen3.8-27B-FP8, Gen-1, facts, tasks reach, push and stick-push, development seeds 101 and 102 (six episodes), run
root `runs_models_smoke/qwen3.8-27b-gen1`. S1 passes if all of these hold:

1. the server is ready within 30 minutes;
2. all six episodes finish normally;
3. invalid replies are at most 5% of steps;
4. no stored raw reply contains `<think>` or `</think>`;
5. the mean wall time per episode is at most 30 seconds.

One repeat is allowed after a change of configuration only (for example the context length), and is reported. If
S1 fails after that, the 27B arm is dropped and Qwen3-14B is reported alone under the same rules. The outputs of S1
enter no test and no table other than these five criteria; its success flags are not reported.

## Tests and multiplicity

- Per model, the 288 episodes of Gen-1 and of Gen-0 are paired by (task, seed). The two tests are those of A4,
  computed by the functions `mcnemar` and `sign_flip` of `summarize_gen2.py` (`02238a9749c8`, unchanged): the exact
  two-sided McNemar test on the paired episodes, and the exact two-sided sign-flip test over the 32 layouts on the
  per-layout difference in the number of tasks solved.
- **Family.** The added models for which both arms finish: two, or one if the 27B arm is dropped. The Holm
  adjustment is made inside this family, separately for the McNemar p-values and for the sign-flip p-values. This
  family is a new choice made for this extension, not part of A4. The values already published for Qwen3.5-9B and
  Gemma-4-E4B-it are not recomputed. One descriptive line gives the Holm values over all four models.
- A difference is **shown** for a model when both raw p-values and both Holm-adjusted p-values are below 0.05.
- Fixed in advance as counts without a test: per-task successes and discordant pairs, and the share of invalid
  steps per arm.
- Replies with arithmetic inside the action (the misreading described in `README.md`, "Notes on the evaluator")
  are counted per arm on the first reply of each episode, and the totals are also given with those (task, seed)
  pairs removed from both arms. The pattern that defines such a reply must reproduce the 12 Gemma-4-E4B-it replies
  on the stored records, and it is committed before any success count of this extension is read. This is a
  description; the parser is not changed in these runs and no episode is re-scored.

## Reading rules (per model)

X is the number of episodes solved under Gen-1, Y under Gen-0, both of 288. The rules are applied in this order
and exactly one applies.

- **R0, not interpretable.** Either arm has more than 5% invalid steps, or both arms have at most 29 successes, or
  both have at least 259. Sentence: "The comparison is not interpretable for this model", with the reason; the
  tests are listed without a reading.
- **R1.** X > Y and the difference is shown. Sentence: "For this model Gen-1 solved X of 288 episodes against Y for
  Gen-0 on the layouts not used to design the Gen-1 text (sign-flip p, McNemar p, and the Holm values). The
  difference has the same direction as for Qwen3.5-9B."
- **R2.** X < Y and the difference is shown. Sentence: "For this model Gen-0 solved more episodes than Gen-1 (Y
  against X; the same four values). The direction is opposite to Qwen3.5-9B. No cause is claimed."
- **R3, every other case** (including X = Y, raw p-values that do not both fall below 0.05, and raw p-values below
  0.05 whose Holm values are not). Sentence: "No difference between Gen-1 and Gen-0 is shown for this model (X and
  Y of 288, with the p-values)." If exactly one of the two raw tests is below 0.05, this is added: "The two tests
  disagree at 0.05, so the difference is not established (A4)." "No difference shown" is not written as "no
  effect".

Across models, one descriptive sentence: "Gen-1 solved more episodes than Gen-0 for N of the four models, and the
difference was shown for M of them." The four-model table is descriptive.

## What will not be claimed

- That the difference grows, shrinks or disappears with model size. The models differ in more than size and are
  not pooled or compared by a test.
- That Gen-1 helps in general, on other tasks, on other layout pools, or at levels other than facts.
- Anything about absolute capability. The 32 layouts are fresh for the Gen-1 text design only (A5): seeds 1-100 of
  the planner's own benchmark select 28 of them, and both programs share that planner.
- Anything about thinking mode (all runs have thinking off), about Gen-2, or about a comparison with earlier
  27B results from another evaluator.
- That these runs measure run-to-run variation: each program is run once per model.

## Stop rules

- No program, prompt, parser, task list, seed list or setting is changed after the first job is submitted, and no
  model is added after any result has been read.
- Before both arms of a model have finished, checks look only at the job state, the finished-normally flags, the
  invalid replies and `<think>` strings. Success counts of a model are not read before both of its arms have
  finished.
- A job that stops early is resubmitted with the same run root, program and seeds (A7). A job that exits at start
  because the GPU is in use (exit code 2 of the job script) is resubmitted and is not a failed run. A run root with
  missing or unexpected seeds, or with a program hash other than those above, is reported and not used.
- A run in which any raw reply contains `<think>` is void; it is repeated once with corrected arguments, and the
  void run is not read.
- Runs not finished by 2026-12-16 24:00 Taipei are reported as unfinished. A model with only one finished arm is
  not tested.

## Analysis script

`scripts/learned-feedback-eval/summarize_models.py` is new and will be committed before any success count of this
extension is read. It imports `load`, `mcnemar`, `sign_flip` and `holm` from `summarize_gen2.py` without changing
that file, checks the program hashes, stops with an error on any missing or unexpected episode, and must first
reproduce `gen2_fresh32_tests.csv` from the stored Qwen3.5-9B and Gemma-4-E4B-it records.

## Jobs

All jobs use `run_vllm_eval.sbatch` in `/u701/x366li/llf/team-learned-feedback`, with new run roots that did not
exist on 2026-12-12. Expected times come from the earlier Qwen3-14B runs in this evaluator (14.7 to 17.3 seconds
per facts-level episode on seeds 101-130); the 27B times are a guess, since that model has not run here.

| Job | Name | Model | Program | Tasks | Seeds | Run root | Node | Expected hours |
|---|---|---|---|---|---|---|---|---|
| A1 | `tlf-q3-14b-gen0-fresh32` | Qwen3-14B | Gen-0 | nine | 32 fresh | `runs_models32/qwen3-14b-gen0` | gpu-1-vm | 1.5 (1.2 to 2.0) |
| A2 | `tlf-q3-14b-gen1-fresh32` | Qwen3-14B | Gen-1 | nine | 32 fresh | `runs_models32/qwen3-14b-gen1` | gpu-1-vm | 1.5 (1.2 to 2.0) |
| S1 | `tlf-q38-27b-smoke` | Qwen3.8-27B-FP8 | Gen-1 | reach, push, stick-push | 101, 102 | `runs_models_smoke/qwen3.8-27b-gen1` | gpu-8-vm | 0.4 |
| B1 | `tlf-q38-27b-gen0-fresh32` | Qwen3.8-27B-FP8 | Gen-0 | nine | 32 fresh | `runs_models32/qwen3.8-27b-gen0` | gpu-8-vm | 2.2 (1.5 to 3.5) |
| B2 | `tlf-q38-27b-gen1-fresh32` | Qwen3.8-27B-FP8 | Gen-1 | nine | 32 fresh | `runs_models32/qwen3.8-27b-gen1` | gpu-8-vm | 2.2 (1.5 to 3.5) |

A1, A2 and S1 were approved by the team member responsible for the cluster account on 2026-12-12, on `gpu-1-vm` and
`gpu-8-vm`. B1 and B2 are submitted only after S1 passes and after a separate approval.

Checks made without a GPU before submission (2026-12-12): the seed list printed by `fresh_layout_seeds.py` on the
cluster equals the list above; `runs_models32` and `runs_models_smoke` do not exist; the program and evaluator
hashes are those above; the Qwen3-14B snapshot holds its eight weight files and index; the 27B snapshot is the
revision above. An earlier check without an LLM (job `8388`, see `PROTOCOL.md`) showed that Gen-0 and Gen-1, each
following its own suggested action, solve 32 of 32 fresh seeds on each of the nine tasks.

## Amendment 1

Written on 2026-12-12 after an independent review of the text above. At that time jobs `8399` and `8400` (A1, A2)
and job `8401` (S1) had been submitted (07:44:34 UTC); job `8401` had failed at model load (07:46:53 UTC, no
episode); job `8403` (S1 again, see E2) had been submitted (07:48:53 UTC) and was running, and its outcome had not
been read; B1 and B2 had not been submitted. No success count of any job of this extension had been read.

This amendment changes no program, prompt, parser, task, seed or sampling setting. It fixes readings and procedures
that the text above left open. Where the two differ, this amendment applies.

**E1. S1, criteria 1 and 5.** Criterion 1 reads: the server is ready within the 20 minutes that
`run_vllm_eval.sbatch` allows (240 polls of 5 seconds), shown by the line `vllm ... up on port` in the job log. A
job that ends with `timed out during startup` or `died during startup` fails criterion 1. Criterion 5 reads: the
mean of `wall_s` over the six `summary.json` files is at most 30 seconds (server start-up is not included). S1
passes only if all five criteria hold; no criterion is waived.

**E2. Job 8401 and the model id.** Job `8401` was submitted with the repository id `Qwen/Qwen3.8-27B-FP8`. The
offline cache of this model has no `refs/main`, so the id could not be resolved and the job stopped before the
model was loaded. It wrote no episode; its empty run root was removed before the next submission. Every 27B job
(S1, B1, B2) uses as `MODEL_ID` the snapshot path
`/u701/x366li/hf_cache/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, the
revision named in the Models table. Job `8401` is treated as a failed submission and not as an S1 outcome: job
`8403` is the first S1 run, and the one repeat allowed above remains available. This reading was fixed after job
`8401` had failed and before the outcome of job `8403` was known. The job ids of all attempts are listed in the
results file.

**E3. Change of configuration (27B only).** If S1 fails, its one repeat may use a changed `vllm serve` argument
(context length, memory fraction or `--max-num-seqs`). The change is decided before any success count of any job of
this extension is read, is made in a copy of the job script whose sha256 (first 12) is reported next to
`ba2e4daae4c8`, applies identically to S1, B1 and B2, and needs the same separate approval as B1 and B2. No change
of model, chat-template arguments, program, prompt, parser or sampling is allowed. The Qwen3-14B runs (A1, A2)
never change. If the repeat also fails, the 27B arm is dropped.

**E4. Resubmission.** A resubmission uses the same job name, node, `MODEL_ID`, `MODEL_TAG`, tasks, level, program,
seeds, `TEMPLATE_KWARGS`, `CODE_COMMIT` (`5d021846e1d13781e8940cecd0233efc91d04058`) and run root as the first
submission. The submit script refuses a run root that exists, and the job script creates the root before its GPU
check, so a resubmission is made by running the same `sbatch` line directly. A void run is moved to
`<run root>_void` and is not read; its replacement uses the original run root. The Slurm state, exit code, node and
job id of every attempt are reported. If the accounting shows episodes of one arm on two nodes, this is stated
beside the table.

**E5. Finished arms and deadlines.** An arm is finished when its run root holds the 288 expected (task, seed)
episodes, each with `finished_normally` true, written by the expected program. The deadline 2026-12-16 24:00 Taipei
is not moved. An arm not finished by then is reported as unfinished; its partial episodes are not tested or
counted, and a model with fewer than two finished arms is not tested. If B1 and B2 are not both submitted by
2026-12-14 24:00 Taipei, the 27B arm is dropped. The decision to submit B1 and B2 depends only on S1 (E1 to E3) and
on the approval, never on a success count.

**E6. Family and order of reading.** The Holm family is the added models whose two arms are both finished under
E5, whether or not R0 applies to them. It is fixed when both 27B arms have finished, or the 27B arm has been
dropped, or the deadline has passed. No success count of Qwen3-14B is read and no test is computed before that
moment. In a family of one the Holm values equal the raw p-values, and the results file says so; a family of zero
gives no test. The Holm values over all four models are always given in a separate column and are descriptive;
readings R1 to R3 use only the values inside this extension.

**E7. Invalid steps.** The share of invalid steps of an arm is the sum of `invalid_replies` over the sum of
`steps` in the `summary.json` files of its episodes (288; six in S1). R0 uses the share of the whole arm. Under R0
the tests are listed with the statement that they are not read, and no sentence cites them.

**E8. Sentence across models.** The sentence reads: "Gen-1 solved more episodes than Gen-0 for N of K models, and
the difference was shown for M of them." K counts the models, named, whose two arms are finished and to which R0
does not apply; N counts those with X > Y; M counts those under R1. For Qwen3.5-9B and Gemma-4-E4B-it, "shown" is
taken as published in `README.md`; for the added models, as defined above. A model that is R0, dropped or
unfinished is named and not counted. The sentence is followed by the statement that the two earlier models had
been read before this extension was planned. M is not used as evidence of a general effect.

**E9. Descriptive reply counts.** For every added model and arm these are counted from the stored raw replies,
without reading successes: replies; replies without an `Action:` label; replies in which a parsed value lies beyond
1 or -1 and is clipped; invalid replies; replies with arithmetic inside the action, at any step and separately on
the first reply of an episode. A reply has arithmetic when its first bracketed list has four comma-separated
elements and at least one of them is a number followed by one or more operator-number pairs (`+`, `-`, `*`, `/`).
Two totals are given with (task, seed) pairs removed from both arms: pairs in which the first reply of either arm
has arithmetic (as was done for Gemma-4-E4B-it), and pairs in which any reply of either arm has. These are
descriptions; R0 to R3 and the tests use the full 288 episodes. Token counts per reply are not stored, so
replies that reach the 256-token limit are not counted.

**E10. `<think>` rule.** If any raw reply of an arm contains `<think>` or `</think>`, that arm and the other arm of
the same model are both void and both repeated once with the same single change of arguments, which is named in
the results file: for the 27B a change allowed under E3 or a corrected thinking-off setting, for Qwen3-14B only a
corrected thinking-off setting. The void runs are listed with their job ids and their success counts are not
read. If the repeat is also void, the model is reported under R0.

**E11. Checks and reporting.** The job log of the evaluator prints a success flag per episode and a success count
per task. Checks made before the moment of E6 therefore read only the job state and exit code, the log lines for
job start, server ready and finish, and the fields `finished_normally`, `invalid_replies`, `steps`, `wall_s`, the
token totals and the raw replies; success lines, `aggregate.json` and `summary_*.tsv` files are not opened. For
every job the model-server log is read for the vLLM version and for `enable_thinking` false among the default
chat-template arguments; both are reported, and a job whose log lacks the second is void under E10. All results of
this extension are reported whatever the outcome: one table lists Gemma-4-E4B-it, Qwen3.5-9B, Qwen3-14B and
Qwen3.8-27B-FP8 with the same columns; every job id, resubmission, void run and S1 run is listed (S1 with its five
criterion values); a dropped or unfinished 27B arm is stated in the same place as the Qwen3-14B result.

**Analysis script.** `scripts/learned-feedback-eval/summarize_models.py` is committed together with this
amendment. Its self-check (`--check`) on the stored fresh-layout records of the two earlier models reproduces
`gen2_fresh32_tests.csv` (p-values to six decimals and the discordant counts) and the figures of `README.md`:
25,636 replies in the four runs, one invalid reply, 12 first replies with arithmetic (all Gemma-4-E4B-it under
Gen-1), 69 against 76 of 276 without those pairs, and 2, 15, 0 and 8 clipped replies.

## Amendment 2

Written on 2026-12-12 after the team member responsible for the cluster account asked for a third model and
approved its smoke test. At that time jobs `8399` (A1) and `8405` (B1) were running, job `8400` (A2) was queued and
B2 had not been submitted. No success count of any job of this extension had been read (E6, E11). The sentence "No
other model is added" in the Models section is replaced by this amendment, which is made under the stop rule that
no model is added after a result has been read.

**F1. Third added model.** Qwen4-35B-A3B-FP8, with the snapshot path
`/u701/x366li/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c` as
`MODEL_ID`. Role: primary, only if smoke test S2 passes. It is the newest model in the offline cache and was
chosen before any result of this extension was read. It ran once on this cluster before (job `8307` on
2026-12-05: five short requests on part of a GPU) and never in this evaluator.

**F2. What differs for this model.** vLLM 0.34.0 cannot serve it. Its server runs in the conda environment
`vllm-qwen4` (vLLM `0.35.0rc1.dev290+gf8d351340`) and is started by `run_vllm_eval_ext.sbatch` (sha256 first 12:
`0d4ce0543efb`), a copy of `run_vllm_eval.sbatch` with two optional variables, `VLLM_ENV` and `VLLM_SERVE_ARGS`;
with neither set, the copy builds the same server command as the original. The jobs of this model set
`VLLM_ENV=vllm-qwen4`, `VLLM_USE_RUST_FRONTEND=1` and
`VLLM_SERVE_ARGS="--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --language-model-only"`.
These are the arguments of the earlier trial; the context length, the memory fraction, `--max-num-seqs 16` and
`--seed 0` are those of the job script, as for the other models. Everything else is as above: the two programs, the
evaluator client `run_vllm_meta.py` (`098bf0e319d6`), prompts, parser, tasks, seeds, facts level, 30 steps,
temperature 0, `max_tokens` 256 and thinking off through `TEMPLATE_KWARGS`. Both arms of this model use the same
server, so the comparison of Gen-1 with Gen-0 inside the model is made under one configuration. The server
software differs from that of the other models, which is one more reason not to compare absolute success rates
between models.

**F3. Smoke test S2.** As S1 with the criteria of E1: Qwen4-35B-A3B-FP8, Gen-1, facts, tasks reach, push and
stick-push, development seeds 101 and 102, run root `runs_models_smoke/qwen4-35b-gen1`, node `gpu-8-vm`. One
repeat is allowed after a change of `VLLM_SERVE_ARGS` only; the change is decided before any success count is
read, applies identically to S2, C1 and C2, and is reported. If S2 fails after that, Qwen4-35B-A3B-FP8 is dropped.
The outputs of S2 enter no test and no table other than the five criteria.

**F4. Jobs C1 and C2.**

| Job | Name | Program | Tasks | Seeds | Run root | Node | Expected hours |
|---|---|---|---|---|---|---|---|
| S2 | `tlf-q4-35b-smoke` | Gen-1 | reach, push, stick-push | 101, 102 | `runs_models_smoke/qwen4-35b-gen1` | gpu-8-vm | 0.3 |
| C1 | `tlf-q4-35b-gen0-fresh32` | Gen-0 | nine | 32 fresh | `runs_models32/qwen4-35b-gen0` | gpu-1-vm | not known before S2 |
| C2 | `tlf-q4-35b-gen1-fresh32` | Gen-1 | nine | 32 fresh | `runs_models32/qwen4-35b-gen1` | gpu-1-vm | not known before S2 |

S2 was approved on 2026-12-12, together with B1 and B2. C1 and C2 are submitted only after S2 passes and after a
separate approval; the decision depends only on S2 and on that approval, never on a success count. If C1 and C2
are not both submitted by 2026-12-14 24:00 Taipei, the model is dropped. E4 (resubmission) and E5 (finished arms,
the deadline of 2026-12-16 24:00 Taipei) apply. The smoke test runs on another node than C1 and C2; it checks only
that the model can be served and how long an episode takes.

**F5. Family and order of reading.** E6 now covers three added models. The Holm family is those of Qwen3-14B,
Qwen3.8-27B-FP8 and Qwen4-35B-A3B-FP8 whose two arms are both finished under E5. It is fixed when, for each of the
27B and the Qwen4 model, both arms have finished, or the model has been dropped, or the deadline has passed. No
success count of any added model is read and no test is computed before that moment. The descriptive Holm column
covers all models tested, up to five, and E8 applies with K up to five. In E10, the change allowed for
Qwen4-35B-A3B-FP8 is a change under F3 or a corrected thinking-off setting.

**F6. Checks without a GPU (2026-12-12).** The snapshot holds its 33 weight files and every link resolves; the
environment `vllm-qwen4` holds the vLLM version named in F2; `run_vllm_eval_ext.sbatch` differs from
`run_vllm_eval.sbatch` in the environment line and in the appended `${VLLM_SERVE_ARGS:-}` only, and with neither
variable set the two scripts print the same server command.

## Amendment 3

Written on 2026-12-12 after an independent review of Amendment 2. At that time jobs `8399` (A1) and `8405` (B1)
were running; jobs `8400` (A2), `8406` (S2) and `8407` (B2) were queued; C1 and C2 had not been submitted; S2 had
not started; and no success count of any job of this extension had been read (E6, E11). This amendment changes no
program, prompt, parser, task, seed or sampling setting. Where the parts of this file differ, the later amendment
applies.

**G1. Commit and job script for Qwen4.** For every job of Qwen4-35B-A3B-FP8 (S2, C1, C2 and every resubmission or
repeat) `CODE_COMMIT` is `9182b897e626375e5177aba6179bfcd72a4371dc`, the commit that adds Amendment 2, and the job
script is `run_vllm_eval_ext.sbatch` (`0d4ce0543efb`). The statements that the commit that adds this file, or
`5d021846e1d13781e8940cecd0233efc91d04058`, is the `CODE_COMMIT` of every job, and that all jobs use
`run_vllm_eval.sbatch`, apply to the jobs of Qwen3-14B and Qwen3.8-27B-FP8 only. For a resubmission of a Qwen4
job, E4 also fixes `VLLM_ENV`, `VLLM_USE_RUST_FRONTEND`, `VLLM_SERVE_ARGS` and the job script. F6 is corrected:
the copy differs from `run_vllm_eval.sbatch` in two added comment lines, the environment line and the appended
`${VLLM_SERVE_ARGS:-}`; with neither variable set the `vllm serve` command is the same. The `code_commit` field of
`meta.json` is reported for every arm.

**G2. Additional conditions for S2.** S2 passes only if, besides the five criteria of E1, the model-server log of
the S2 job names the vLLM version of F2, shows `enable_thinking` false among the default chat-template arguments
(E11), and shows the arguments of `VLLM_SERVE_ARGS` as received. A job that fails this fails S2 and uses the one
repeat of F3. If the log of this server prints the `enable_thinking` setting in another form, that form is named
in the results file before C1 and C2 are submitted, and E11 is applied with it. These checks read no success
count. S2 is listed in the results file with its five criterion values and these log findings.

**G3. Scope of the S2 repeat.** The one repeat of F3 may change the words of `VLLM_SERVE_ARGS`, including
`--max-model-len`, `--gpu-memory-utilization` and `--max-num-seqs` (a later argument overrides the default of the
job script), and the value of `VLLM_USE_RUST_FRONTEND`. It may not change `VLLM_ENV`, `MODEL_ID`,
`TEMPLATE_KWARGS`, the program, prompt, parser or sampling. The change is decided before any success count of any
job of this extension is read, applies identically to S2, C1 and C2, is reported, and needs the same separate
approval as C1 and C2. The run root of the failed S2 is moved to `runs_models_smoke/qwen4-35b-gen1_failed` and
read only for the five criteria and the checks of G2; the repeat uses the original run root. A job that ends
before any episode for a reason outside the configuration (as job `8401` in E2, or exit code 2 of the job script)
is a failed submission and not an S2 outcome; it is resubmitted under E4 and the repeat remains available.

**G4. Nodes and submission of C1 and C2.** C1 and C2 run on `gpu-1-vm`; S2 is not a test of that node. If a C job
ends before any episode on `gpu-1-vm` and does so a second time with the same configuration, C1 and C2 move
together to `gpu-8-vm` with a separate approval, and the node of each job is reported. The node of C1 and C2 is
not changed after an episode of either has been written. C1 and C2 are submitted together, C1 first, once S2 has
passed and the approval is given; no expected time, queue state or result is used to submit one arm only or to
leave the model out.

**G5. Family, dropped and unfinished.** Before the first run of `summarize_models.py` that reads a success count,
the family is written down as a list of model tags in the results file and in the message of the commit that fixes
it. It is every added model whose two arms are both finished under E5, with no exclusion for R0 or for any other
reason. A model is dropped when its smoke test has failed after the allowed repeat, or when its two arms were not
both submitted by 2026-12-14 24:00 Taipei (E5, F4). A model that is not dropped is unfinished if an arm is not
finished under E5 by 2026-12-16 24:00 Taipei; "the deadline has passed" in F5 means this date. The family is fixed
at the first moment at which each of Qwen3.8-27B-FP8 and Qwen4-35B-A3B-FP8 is finished, dropped or unfinished, as
determined from the Slurm state and the run roots only. `summarize_models.py` is run with `--models` equal to
exactly this list; the option has no default, and a run with any other list is not used or reported. The success
counts of a model outside the list are not read or reported, even if one of its arms is complete; the model is
named in the results file with the reason.

**G6. Void twice.** The last sentence of E10 is replaced by: if the repeat is also void, the model is treated as
unfinished for E6, E8 and F5. It is not in the Holm family, no test is computed for it, its success counts are not
read, and it is named in E8 as not counted. It is not reported under R0.

**G7. Descriptive column, sentence of E8, reporting.** The descriptive Holm column is computed over Qwen3.5-9B,
Gemma-4-E4B-it and exactly the models of the family of G5; the number of models is stated beside it. The sentence
of E8 is written from the reading-rule column: K counts the two earlier models and the models of the family to
which R0 does not apply, N counts those with X > Y, M counts those under R1 (for the two earlier models, "shown"
as published). In this file "four models" and "four-model table" mean the models counted in this way. E7 and E11
apply to Qwen4-35B-A3B-FP8 and S2 as to the 27B and S1: the table has a row for the model, or a statement beside
the Qwen3-14B result that it was dropped or unfinished, and the vLLM version and the server arguments of F2 are
stated in a note to the row.

**G8. Configuration of Qwen4.** The Qwen4 server differs from the others in software (vLLM
`0.35.0rc1.dev290+gf8d351340`, Rust front end) and in configuration (fp8 key-value cache and fp8 indexer cache,
prefix caching, `--trust-remote-code`, `--language-model-only`). The fp8 caches can change replies at temperature
0. The comparison of Gen-1 with Gen-0 is made inside one configuration; no statement is made about the effect of
the configuration, and absolute success rates are not compared between models.

**G9. Analysis script.** `summarize_models.py` was changed with this amendment: `--models` has no default and is
printed at the top of the output; the code commit of every arm is printed; the closing line that counted models
is removed; the file with the descriptive Holm values is named `models_fresh32_all_models_holm.csv`; and the
self-check also compares the number of invalid replies in the four stored runs with `README.md` (one). The
self-check passes after these changes.
