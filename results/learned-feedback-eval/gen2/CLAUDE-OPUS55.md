# Claude Opus 5.5 as the acting model on the 27 external Meta-World tasks: Gen-0 and Gen-1 feedback text

Written on 2026-12-14 UTC, before any API call of this evaluation. The commit that adds this file is the
`CODE_COMMIT` recorded in every episode. No run of an API model on these tasks existed when this file was written.
Results will go into `CLAUDE-OPUS55-RESULTS.md` in this folder.

## Why

A teammate asked whether a stronger commercial model should be added as the acting model. This run measures one
such model, `claude-opus-5-5`, on the test bed that already holds four open-weight models
(`EXTENSION-NEWTASKS.md`, `NEWTASKS-LARGER-MODELS.md`), with the same two feedback programs.

## Questions

1. **Registered test (family of one model).** On the 27 STAY tasks and the 20 registered layouts (540 paired
   episodes per program), does the Gen-1 `facts` text change the number of solved episodes relative to Gen-0 when
   Claude Opus 5.5 acts?
2. **Description, no test.** Per program: solved episodes, invalid replies, stop reasons, tokens and cost.

## Held fixed (same as the open-weight runs)

- **Tasks (27, the STAY list, in this order):**
  `reach-wall+bin-picking+shelf-place+pick-out-of-hole+peg-insert-side+push-back+sweep+sweep-into+plate-slide+plate-slide-back+plate-slide-side+plate-slide-back-side+coffee-push+button-press+button-press-topdown-wall+button-press-wall+coffee-button+handle-press+handle-press-side+window-open+window-close+handle-pull+handle-pull-side+door-close+door-lock+faucet-open+faucet-close`
- **Seeds (20, one per layout):** `401, 403, 404, ..., 421` (`BED_SEEDS` of `newtasks_bed.py`; seed 402 is omitted
  so the 20 seeds select 20 distinct layouts).
- **Programs:** `feedback_mw.py` (`88c72993b4fc`, Gen-0) and `feedback_mw_gen1.py` (`5356fb6a3d51`, Gen-1); `mw_env.py`
  (`f7477fd3bf02`), `mw_tasks.py` (`11a2c8f34839`), tree hash of `mw_feedback/*.py` and `knowledge_mw/**/*.json`
  `248deefa5ea5` (the value recorded for the larger-model runs).
- **Evaluator:** the registered cluster `run_vllm_meta.py` (`098bf0e319d6`, commit `6909491`), loaded unchanged by
  `run_claude_meta.py`: system prompt, prompt text, action parser, hold-in-place rule for invalid replies, episode
  loop and `summary.json`/`steps.jsonl` format are its own. Level `facts`, `eval_style team`, `instruction program`,
  `history_len all`, `max_steps 30`. `run_claude_meta.py` overrides `max_tokens` to 8192, sets `meta.json` fields
  `backend`, `temperature: null`, and `claude`, adds `cost.json` and `runs_api/ledger/*.jsonl`, and records
  thinking + visible tokens in `completion_tokens` (while `raw_reply` holds visible text only).

## What differs, by necessity

`run_claude_meta.py` replaces one function of the evaluator, the model call, with the official `anthropic` Python
SDK. The request differs from the open-weight request in these points, all recorded in `meta.json` under `claude`:

| Point | Open-weight runs | This run | Reason |
|---|---|---|---|
| Sampling | `temperature 0` | no sampling parameter | the API rejects `temperature`, `top_p`, `top_k` on this model; replies are sampled, so a repeated episode can differ |
| Thinking | off | `thinking: {type: adaptive}`, `output_config.effort: medium` | thinking cannot be switched off on this model |
| `max_tokens` | 256 | 8192 | the limit covers thinking plus the visible reply |
| Prompt | one text | the same text sent as several text blocks (instruction, one per recorded step, the `Action:` cue) with two cache breakpoints | the unchanged prefix is read from the prompt cache instead of being billed again; the concatenation is byte-identical to the registered prompt |
| Refusal | cannot occur | counts as an invalid reply (empty text); no fallback model | the run measures this model |
| API errors | 5 attempts | up to 3 retries on rate-limit, 5xx, and connect errors (none on read timeout); then the episode is left unfinished and run again from its start on the next submission | an episode's replies always come from one attempt; an incomplete attempt is discarded only when aborted before `finished_normally` by an API error or job interruption (such as the 8-hour wall-time limit), never for its outcome (so rare 30-step failures face slightly more mid-episode abort hazard) |

Check of the prompt blocks on stored real prompts (2026-12-14, local, no API call): all 37,248 prompts of the
Gen-0 and Gen-1 runs of `qwen3.8-27b` and `qwen4-35b` on these 27 tasks split and re-join byte-identically (0
failures), and in every episode the blocks of step t are a prefix of the blocks of step t+1 (0 violations).

## Cost and limits

- Prices used by the ledger (USD per million tokens): input 4.00, cache write 5.00, cache read 0.20, output 20.00.
- Every real API call is appended and fsynced to `runs_api/ledger/*.jsonl` (tokens, cost, stop reason, request id;
  never the key; dry runs write under `claude_eval/dryrun/<stamp>/ledger/*.jsonl`, never `runs_api`). The runner
  checks the ledger total before each episode and before each real API call, stopping once it reaches its limit.
- **Ceiling: 200 USD for everything in this file.** The person whose key is used chose the model for its lower
  price and named no number; the agent set 200 USD and told them. The runner's stop limit for full runs is 195 USD
  and per-call checking limits 12 concurrent in-flight API calls to at most ~$3 overshoot (keeping total spend
  within the 200 USD ceiling). The pilot has its own limit of 20 USD (checked per call across 12 workers, so
  in-flight calls can push pilot spend slightly above 20 USD).
- Estimate before the pilot (from the stored prompt sizes, with caching): 50 to 250 USD for 20 seeds. The output
  tokens of thinking dominate and are not known in advance, which is why the pilot comes first.

## Stages

0. **Free checks.** Hash check (`submit_claude_eval.sh check`) of the registered evaluator, two programs, `mw_env.py`,
   `mw_tasks.py`, `mw_feedback`+`knowledge_mw` tree (`248deefa5ea5`), `run_claude_meta.py`, `run_claude_eval.sbatch`,
   and `summarize_claude.py`; unit tests (`tests/test_run_claude_meta.py`, `tests/test_summarize_claude.py`); a dry
   run on a CPU node with a stand-in client that needs no key and no network (`submit_claude_eval.sh dry`: 27 tasks
   x seed 401 x 2 programs), which exercises the unchanged evaluator, the simulator, the prompt blocks on live
   prompts, the ledger and the log files; the free `models.retrieve` and parameter-signature pre-flight at the
   start of every real job.
1. **Pilot.** Both programs x 27 tasks x seed 401 = 54 episodes, limit 20 USD. Seed 401 is the first registered seed:
   these episodes are part of the run and are not repeated (`summarize_claude.py --runs runs_api --expect-commit
   <CODE_COMMIT> --seeds 1 --precheck` verifies pilot completion without reading success counts).
2. **Seed count, decided by the pilot's cost only.** Let C be the real ledger total (`runs_api/ledger/*.jsonl`,
   including any discarded `EpisodeFailed` calls) after the pilot. Because solved episodes finish in fewer steps,
   C correlates negatively with pooled pilot solve rate and conditions retained seed 401 in `full20` on `C <= 9.00`
   USD (preserving symmetric Gen-1 vs Gen-0 pairing within seed 401).
   - 20 x C <= 180 USD: run the 20 seeds (`full20`). This is the registered run of question 1.
   - otherwise, 5 x C <= 180 USD: run the first five seeds `401, 403, 404, 405, 406` (`full5`). Question 1 is
     answered as `not tested (descriptive only: 5 of 20 seeds)` and only the descriptive per-task, plan-group,
     reply/arithmetic, and usage tables are reported (no p-values).
   - otherwise: stop and ask the person.
   Stop and ask as well if the pilot reaches its 20 USD limit (`C >= 20.0`), or if in either arm more than 5% of
   calls in the 27 finished pilot episodes (from `cost.json`) end with a stop reason other than `end_turn` (for
   example `max_tokens` or `refusal`). If `full20` or `full5` stops at the 195 USD limit before both arms hold all
   expected finished episodes, Question 1 is `not tested (unfinished)`, partial success counts are not read, and
   only ledger and usage totals are reported. A change of a request setting after the pilot needs an amendment of
   this file before any further call; the pilot episodes are then run again under the new settings and the old ones
   are kept aside and reported.
3. **Order of reading.** While jobs run and until step (a) has passed, only cost, tokens, stop reasons, invalid-reply
   counts and error lines (`EPISODE_FAILED`, `BUDGET_REACHED`, `FATAL`, `Spent`) are read from `ledger/*.jsonl`,
   `cost.json`, or job logs; never open worker-log per-episode `run` lines (which print `success=...`),
   `aggregate.json`, or `summary_*.tsv`.
   (a) `summarize_claude.py --runs runs_api --expect-commit <CODE_COMMIT> --seeds 20 --precheck` (or `--seeds 5`;
   reads no success field): every episode present once, finished, with the expected seed, program hash, registration
   commit, backend, model, registered request settings, `steps.jsonl`, and matching ledger;
   (b) `summarize_claude.py --runs runs_api --expect-commit <CODE_COMMIT> --seeds 20 --out ...` (or `--seeds 5`) once;
   (c) an independent recomputation from the raw records by an agent that has not seen the output of (b).

## Analysis and reading rule

`summarize_claude.py` imports the loader, the three tests and the reading rule of `summarize_newtasks.py`
(`7458fd0f4d1d`) unchanged: T1 task-level sign-flip over the 27 task differences (primary), T2 layout-level
sign-flip over the 20 seeds, T3 exact McNemar over the 540 pairs, plus the 5-plan-group table and `scan()` reply /
arithmetic counts. The family is this one model, so the Holm values equal the raw values. Reading, as in
`EXTENSION-NEWTASKS.md` (Amendment 1, H6): fewer than 6 tasks with a non-zero difference: tests listed without a
reading (floor rule); more than 5% invalid steps in an arm (including empty replies from `refusal`): tests listed
without a reading; no test below 0.05: "no difference shown"; all three below 0.05 with the same direction:
"established"; otherwise "not established". Said in advance: if the model solves nearly every episode under both
programs, the floor rule will apply, and that outcome is reported as it is.

## What this run cannot show

- It is not a ranking against the open-weight models: sampling, adaptive thinking (which allows internal reasoning
  even though `SYSTEM` says "No explanation"), and `max_tokens` differ (table above), and `SYSTEM` mentions images
  while `visual=False` is passed. A side-by-side table of counts may be shown as a description, with these
  differences named next to it.
- One model, one effort level, `facts` level only, 20 registered layouts only, no tool-plan task, and one run per
  episode with sampled replies (so run-to-run sampling noise is absorbed into the T1/T2/T3 paired tests): no
  statement about other Claude models, other effort levels, other feedback levels or tasks, or the size of
  run-to-run variation.
- Tasks within a plan group (e.g. push or press variants) are not independent, so no causal claim is made per
  plan group or for parser effects.
- No arm, task or episode is run again because of its result.

## Jobs (no GPU)

| Stage | Slurm job names | Program | Run root | Episodes | Limit |
|---|---|---|---|---:|---:|
| dry | `tlf-claude-gen0-dry`, `tlf-claude-gen1-dry` | Gen-0, Gen-1 | `claude_eval/dryrun/<stamp>/dryrun-gen0`, `-gen1` | 27 + 27 | no cost |
| pilot | `tlf-claude-gen0`, `tlf-claude-gen1` | Gen-0, Gen-1 | `runs_api/claude-opus-5-5-gen0`, `-gen1` | 27 + 27 | 20 USD |
| full | `tlf-claude-gen0`, `tlf-claude-gen1` | Gen-0, Gen-1 | the same roots (finished episodes are kept) | 540 + 540 in total, or 135 + 135 | 195 USD in total |

Each job is `run_claude_eval.sbatch` on partition `ALL` without a GPU (`--exclude=gpu-6-vm`, 6 CPUs, 24 GB, 8 hours),
with 6 worker processes over disjoint groups of tasks. A `full20`/`full5` job that reaches its time limit is
submitted again with the same command; an interrupted `pilot` job is resumed with `PILOT_RESUME=1`; finished
episodes are kept.

## The API key

The key is the person's own. It is read from a file in their home folder on the cluster (`$HOME/.anthropic_api_key`,
mode 600) into the job's environment by the job script. It is never printed, logged, written to a result file or
committed, and the account owner (or their running session under their instruction) deletes `$HOME/.anthropic_api_key`
when the run is over or aborted.

## Files

`scripts/learned-feedback-eval/`: `run_claude_meta.py` (`2589ba16aaf7`), `run_claude_eval.sbatch` (`a5715d12ca8d`),
`submit_claude_eval.sh`, `summarize_claude.py` (`e11e38b00eea`), `run_kiro_meta.py`
(`f748980f360d`), `tests/test_run_claude_meta.py`, `tests/test_summarize_claude.py`,
`tests/test_run_kiro_meta.py`. The file hashes are checked by `submit_claude_eval.sh` before every submission.

## Amendment 1 (2026-12-14 UTC, before any Kiro-CLI episode)

Direct-API `full20` jobs `8596` (`gen0`) and `8597` (`gen1`) halted on 2026-12-14T14:11Z with HTTP 400
(`Your credit balance is too low to access the Anthropic API`) at **1,007 of 1,080 finished episodes** (`gen0`
487/540, `gen1` 520/540; 6,781 real calls, $40.21 spent, 100% `end_turn`, no success counts read). The unfinished
episodes are 53 in `gen0` (`button-press-wall`: 9, `door-lock`: 2, `faucet-close`: 13, `handle-pull`: 19,
`handle-pull-side`: 10) and 20 in `gen1` (`handle-pull`: 12, `handle-pull-side`: 8). `$HOME/.anthropic_api_key`
was deleted on the cluster immediately (`KEY_DELETED`).

On 2026-12-14 (22:55 Taipei), the user instructed continuing the remaining **73 unfinished episodes** using local
`kiro-cli` (`claude-opus-5.5`, `--effort medium`, minimal no-tools agent `llf-eval-opus55` whose system prompt is
verbatim `run_vllm_meta.py`'s `SYSTEM`) bridged to `watgpu` CPU `srun` workers via `run_kiro_meta.py`
(`f748980f360d`):

- **Unchanged vs changed:** `run_vllm_meta.py` (`098bf0e319d6`), the 1,007 finished direct-API episodes, tasks,
  seeds, `feedback_mw.py`, `feedback_mw_gen1.py`, `mw_env.py`, `max_steps=30`, and reading rules stay untouched.
  `run_kiro_meta.py` sets `backend: "kiro-cli"`, `code_commit: <AMEND_COMMIT>`, `cost_usd: 0.0`, and records
  `kiro_credits` and `kiro-cli` settings in `meta.json`, `cost.json`, and `runs_api/ledger/kiro-*.jsonl`.
- **Dual reporting rule (pre-registered before running Kiro):** `summarize_claude.py` (`e11e38b00eea`,
  passed `--expect-commit 87ce3ab35091d561d2eb992dc1d3be9b0639e8ab --amendment-commit <AMEND_COMMIT>`) reports:
  1. The **27-task (540-pair) amended mixed-backend result** with T1/T2/T3/reading and explicit per-task
     `anthropic` / `kiro-cli` counts on the 5 mixed tasks (`button-press-wall`, `door-lock`, `faucet-close`,
     `handle-pull`, `handle-pull-side`).
  2. **Pure direct-API sensitivity checks** (uncontaminated by Kiro): the **22 pure-API tasks** (440 pairs with
     all 40 episodes on direct `anthropic` API: T1, T2, T3), the **487 matched pure-API `(task, seed)` pairs**
     (McNemar T3), and the **5 mixed tasks** separately.
