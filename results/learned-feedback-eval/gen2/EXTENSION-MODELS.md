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
