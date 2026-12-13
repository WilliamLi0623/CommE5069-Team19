# Extension 1 results: Gen-0 against Gen-1 on larger models (fresh layouts)

Registration: [EXTENSION-MODELS.md](EXTENSION-MODELS.md) with Amendments 1 to 3. This file has two parts. The first
part (family, jobs, smoke tests, checks) was committed before any success count of this extension was read, as G5
requires. The results are added after that commit.

## Holm family

`--models qwen3-14b,qwen3.8-27b,qwen4-35b`

Determined from the Slurm state and the run roots only (2026-12-12 12:26 UTC): each of the three added models has
two finished arms under E5, that is, 288 expected (task, seed) episodes per arm, each finished normally and written
by the expected program. No model was dropped and none is unfinished.

## Jobs

Times are UTC on 2026-12-12. All jobs ran once; there was no resubmission of a formal run and no void run.

| Job | Slurm id | Name | State | Submitted | Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|---|
| A1 | `8399` | `tlf-q3-14b-gen0-fresh32` | COMPLETED 0:0 | 07:44:34 | 07:44:34 | 09:13:16 | 1:28:42 | gpu-1-vm |
| A2 | `8400` | `tlf-q3-14b-gen1-fresh32` | COMPLETED 0:0 | 07:44:34 | 09:13:16 | 10:25:58 | 1:12:42 | gpu-1-vm |
| S1, failed submission | `8401` | `tlf-q38-27b-smoke` | FAILED 1:0 | 07:44:34 | 07:44:35 | 07:46:53 | 0:02:18 | gpu-8-vm |
| S1 | `8403` | `tlf-q38-27b-smoke` | COMPLETED 0:0 | 07:48:53 | 07:48:53 | 07:53:34 | 0:04:41 | gpu-8-vm |
| B1 | `8405` | `tlf-q38-27b-gen0-fresh32` | COMPLETED 0:0 | 08:34:46 | 08:34:46 | 09:38:10 | 1:03:24 | gpu-8-vm |
| S2 | `8406` | `tlf-q4-35b-smoke` | COMPLETED 0:0 | 08:37:39 | 09:38:11 | 09:46:25 | 0:08:14 | gpu-8-vm |
| B2 | `8407` | `tlf-q38-27b-gen1-fresh32` | COMPLETED 0:0 | 08:37:42 | 09:46:25 | 10:34:40 | 0:48:15 | gpu-8-vm |
| C1 | `8408` | `tlf-q4-35b-gen0-fresh32` | COMPLETED 0:0 | 09:47:09 | 10:25:58 | 11:29:12 | 1:03:14 | gpu-1-vm |
| C2 | `8409` | `tlf-q4-35b-gen1-fresh32` | COMPLETED 0:0 | 09:47:09 | 11:29:12 | 12:24:20 | 0:55:08 | gpu-1-vm |

- Job `8401` could not resolve the model id offline and wrote no episode (E2). It is a failed submission, not an S1
  outcome.
- B1 and B2 were submitted after S1 had passed and after the approval. C1 and C2 were submitted together, C1 first,
  44 seconds after S2 had ended, with the approval given for the case that S2 passed.
- GPU time of the six formal runs: 6 hours 31 minutes. With the three smoke-test jobs: 6 hours 47 minutes.

## Smoke tests

| | S1 (`8403`, Qwen3.8-27B-FP8) | S2 (`8406`, Qwen4-35B-A3B-FP8) |
|---|---|---|
| 1. server ready | 3 min 48 s | 6 min 33 s |
| 2. episodes finished normally | 6 of 6 | 6 of 6 |
| 3. invalid replies | 0 of 59 steps | 0 of 99 steps |
| 4. replies with `<think>` | 0 | 0 |
| 5. mean `wall_s` per episode | 7.02 s | 11.27 s |
| outcome | passed | passed |

Log findings for S2 (G2): the server log names vLLM `0.35.0rc1.dev290+gf8d351340`; `default_chat_template_kwargs`
is `{'enable_thinking': False}`, the same form as for the other models; the arguments of `VLLM_SERVE_ARGS` appear as
received (`trust_remote_code` True, `enable_prefix_caching` True, `kv_cache_dtype` fp8, `indexer_kv_dtype` fp8,
`language_model_only` True, `enable_flashinfer_autotune` False; `--tensor-parallel-size 1` is the default and is
not listed among the non-default arguments), and the Rust front end was launched. The success flags of S1 and S2
were not read.

## Checks of the six arms

Read from the job state, the start, ready and finish lines of the job logs, the server logs, and the fields
`finished_normally`, `invalid_replies`, `steps`, `wall_s` and the raw replies. No success count was read for this
table.

| Arm | Job | Episodes finished normally | Steps | Invalid replies (share of steps) | Replies with `<think>` | Mean `wall_s` per episode | Program | `code_commit` | vLLM, `enable_thinking` |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-14B, Gen-0 | `8399` | 288 of 288 | 7,151 | 0 | 0 | 16.92 s | `88c72993b4fc` | `5d02184` | 0.34.0, False |
| Qwen3-14B, Gen-1 | `8400` | 288 of 288 | 6,069 | 0 | 0 | 14.69 s | `5356fb6a3d51` | `5d02184` | 0.34.0, False |
| Qwen3.8-27B-FP8, Gen-0 | `8405` | 288 of 288 | 5,280 | 0 | 0 | 12.75 s | `88c72993b4fc` | `5d02184` | 0.34.0, False |
| Qwen3.8-27B-FP8, Gen-1 | `8407` | 288 of 288 | 3,955 | 0 | 0 | 9.61 s | `5356fb6a3d51` | `5d02184` | 0.34.0, False |
| Qwen4-35B-A3B-FP8, Gen-0 | `8408` | 288 of 288 | 5,067 | 15 (0.30%) | 0 | 11.69 s | `88c72993b4fc` | `9182b89` | 0.35.0rc1.dev290, False |
| Qwen4-35B-A3B-FP8, Gen-1 | `8409` | 288 of 288 | 4,560 | 24 (0.53%) | 0 | 10.62 s | `5356fb6a3d51` | `9182b89` | 0.35.0rc1.dev290, False |

Every arm holds the 32 registered seeds on each of the nine tasks. The Qwen4 server log shows the arguments of F2
in both formal jobs. No arm is above the 5% invalid-step limit of R0.

## Analysis

`summarize_models.py`, sha256 first 12 `3dc980b63901`. Since the version of Amendment 3 (`47fe389fdafd`) one thing
changed: `scan()` takes an optional task list, added for the new-task extension; with no list given it reads the
nine tasks as before, and the self-check passes. The command is

    python summarize_models.py --fresh runs_models32 --models qwen3-14b,qwen3.8-27b,qwen4-35b \
        --old-tests gen2_fresh32_tests.csv --out models_out

## Results

Added after the commit that fixed the family (`906a856`). Before the analysis the self-check of the script passed on
the stored records of the two earlier models. The exact p-values below come from two independent recomputations
from the raw records, written without the analysis script; they agree with each other and with the script on every
count, every p-value, the Holm values and the reading rules (the tables of the script print six decimals).

### All five models

X is the number of episodes solved under Gen-1 and Y under Gen-0, of 288 paired episodes (nine tasks, 32 layouts).
"Holm in family" is the adjustment inside the family in which the model was registered: two models in `PROTOCOL.md`,
three models in this extension. "Holm over five" is descriptive.

| Model | Gen-0 (Y) | Gen-1 (X) | Only Gen-1 / only Gen-0 | Sign-flip p (Holm in family) | McNemar p (Holm in family) | Holm over five: sign-flip, McNemar | Reading |
|---|---:|---:|---:|---|---|---|---|
| Gemma-4-E4B-it (earlier) | 72 | 82 | 39 / 29 | 0.1345 (0.1345) | 0.2750 (0.2750) | 0.1354, 0.2750 | no difference shown |
| Qwen3.5-9B (earlier) | 112 | 133 | 33 / 12 | 0.0121 (0.0241) | 0.0025 (0.0049) | 0.0362, 0.0074 | shown |
| Qwen3-14B | 63 | 116 | 63 / 10 | 8.2e-08 (2.5e-07) | 1.6e-10 (3.1e-10) | 4.1e-07, 6.2e-10 | R1: shown |
| Qwen3.8-27B-FP8 | 149 | 195 | 49 / 3 | 1.9e-07 (3.9e-07) | 1.0e-11 (3.1e-11) | 7.7e-07, 5.2e-11 | R1: shown |
| Qwen4-35B-A3B-FP8 | 164 | 185 | 58 / 37 | 0.0677 (0.0677) | 0.0396 (0.0396) | 0.1354, 0.0792 | R3: no difference shown |

Layouts with more, fewer and equally many tasks solved under Gen-1: Qwen3-14B 27, 1, 4; Qwen3.8-27B-FP8 26, 1, 5;
Qwen4-35B-A3B-FP8 18, 8, 6. R0 applies to no added model: no arm has more than 5% invalid steps, and no model has
both arms at or below 29 or at or above 259 successes.

### Sentences

- **Qwen3-14B (R1).** For this model Gen-1 solved 116 of 288 episodes against 63 for Gen-0 on the layouts not used
  to design the Gen-1 text (sign-flip p = 8.2e-08, McNemar p = 1.6e-10; Holm over the three added models 2.5e-07 and
  3.1e-10). The difference has the same direction as for Qwen3.5-9B.
- **Qwen3.8-27B-FP8 (R1).** For this model Gen-1 solved 195 of 288 episodes against 149 for Gen-0 on the layouts not
  used to design the Gen-1 text (sign-flip p = 1.9e-07, McNemar p = 1.0e-11; Holm over the three added models
  3.9e-07 and 3.1e-11). The difference has the same direction as for Qwen3.5-9B.
- **Qwen4-35B-A3B-FP8 (R3).** No difference between Gen-1 and Gen-0 is shown for this model (185 and 164 of 288;
  sign-flip p = 0.068, McNemar p = 0.040; the Holm values are the same). The two tests disagree at 0.05, so the
  difference is not established (A4).
- **Across models (E8, G7).** Gen-1 solved more episodes than Gen-0 for 5 of 5 models (Gemma-4-E4B-it, Qwen3.5-9B,
  Qwen3-14B, Qwen3.8-27B-FP8, Qwen4-35B-A3B-FP8), and the difference was shown for 3 of them (Qwen3.5-9B, Qwen3-14B,
  Qwen3.8-27B-FP8). The two earlier models had been read before this extension was planned. The count of three is
  not evidence of a general effect.

### Successes by task (added models)

Each cell: Gen-0, Gen-1 of 32, then the pairs solved only under Gen-1 and only under Gen-0. Counts, no test.

| Task | Qwen3-14B | Qwen3.8-27B-FP8 | Qwen4-35B-A3B-FP8 |
|---|---|---|---|
| reach | 30, 31 (1 / 0) | 32, 32 (0 / 0) | 32, 32 (0 / 0) |
| hand-insert | 3, 6 (4 / 1) | 32, 30 (0 / 2) | 20, 25 (8 / 3) |
| assembly | 0, 0 (0 / 0) | 1, 5 (5 / 1) | 6, 14 (12 / 4) |
| push | 13, 10 (6 / 9) | 22, 32 (10 / 0) | 21, 19 (6 / 8) |
| button-press-topdown | 0, 32 (32 / 0) | 15, 32 (17 / 0) | 20, 32 (12 / 0) |
| drawer-open | 0, 7 (7 / 0) | 0, 0 (0 / 0) | 8, 13 (9 / 4) |
| door-open | 0, 2 (2 / 0) | 0, 0 (0 / 0) | 7, 8 (7 / 6) |
| stick-push | 0, 0 (0 / 0) | 18, 32 (14 / 0) | 18, 10 (4 / 12) |
| drawer-close | 17, 28 (11 / 0) | 29, 32 (3 / 0) | 32, 32 (0 / 0) |
| **nine tasks** | **63, 116 (63 / 10)** | **149, 195 (49 / 3)** | **164, 185 (58 / 37)** |

- Button-press-topdown is 32 of 32 under Gen-1 for all three added models (from 0, 15 and 20 under Gen-0). It
  carries 32 of the net 53 episodes for Qwen3-14B, 17 of 46 for Qwen3.8-27B-FP8 and 12 of 21 for Qwen4-35B-A3B-FP8.
- Tasks that are lower under Gen-1: push for Qwen3-14B (13 to 10) and Qwen4-35B-A3B-FP8 (21 to 19), hand-insert for
  Qwen3.8-27B-FP8 (32 to 30), and stick-push for Qwen4-35B-A3B-FP8 (18 to 10).
- Stick-push moves in opposite directions for two models: 18 to 32 for Qwen3.8-27B-FP8 and 18 to 10 for
  Qwen4-35B-A3B-FP8. With the first-move classes of `DECISION.md` (first commanded x, y within 0.02 of the stick,
  else within 0.02 of the hand, else other), Qwen3.8-27B-FP8 goes to the stick in 19 of 32 first moves under Gen-1
  and in none under Gen-0 (31 stay, 1 other); Qwen4-35B-A3B-FP8 stays in 32 of 32 under Gen-1 (30 stay and 2
  invalid first replies under Gen-0); Qwen3-14B stays in 32 of 32 under both programs and solves none. These
  first-move counts were not registered for this extension.

### Replies (E9)

| Model, program | Replies | Without an `Action:` label | With a clipped value | Invalid | With arithmetic (any step / first reply) |
|---|---:|---:|---:|---:|---|
| Qwen3-14B, Gen-0 | 7,151 | 7,151 | 0 | 0 | 1 / 0 |
| Qwen3-14B, Gen-1 | 6,069 | 6,069 | 0 | 0 | 0 / 0 |
| Qwen3.8-27B-FP8, Gen-0 | 5,280 | 5,280 | 0 | 0 | 0 / 0 |
| Qwen3.8-27B-FP8, Gen-1 | 3,955 | 3,955 | 1 | 0 | 0 / 0 |
| Qwen4-35B-A3B-FP8, Gen-0 | 5,067 | 4,550 | 350 | 15 | 0 / 0 |
| Qwen4-35B-A3B-FP8, Gen-1 | 4,560 | 4,088 | 294 | 24 | 0 / 0 |

- No first reply holds arithmetic, so the totals without such pairs equal the totals above. One later reply of
  Qwen3-14B under Gen-0 does (a reach episode); without that pair the model has 62 and 115 of 287.
- **Qwen4-35B-A3B-FP8 writes text around the action in about 28% of its replies**, typically a line `**Step N**`
  and an analysis before the list; the two Qwen3 models reply with a bare list. For a reply without an `Action:`
  label the evaluator reads the first four numbers, so in most of the clipped replies the step number is read as x
  and the other three values shift by one place. The count of clipped replies depends on how the parser is
  reproduced: 350 and 294 with the reading of `summarize_models.py`, 364 and 316 in an independent count that
  reproduces the recorded action in 99.6% and 99.3% of the valid replies. Under either count this affects both
  programs, somewhat more replies under Gen-0, and it is concentrated in assembly, drawer-open, door-open, push and
  stick-push. Episodes with at least one such reply: 140 under Gen-0 and 121 under Gen-1. The parser was not changed
  and no episode was re-scored.
- The 15 and 24 invalid replies of Qwen4-35B-A3B-FP8 are replies with fewer than four numbers (a bare `**Step N**`,
  a sentence without a number, a three-number list); the hand is then held in place.

### Limits

- Each program was run once per model at temperature 0. These runs do not measure run-to-run variation.
- The three models were added after the results of the two earlier models had been read, and the same 32 layouts
  were used again. The added models are a replication on other models, not new layouts.
- The 32 layouts are fresh for the design of the Gen-1 text only (A5); nothing is said about other tasks, other
  layout pools or levels other than facts.
- The models differ in family, generation, numeric precision and, for Qwen4-35B-A3B-FP8, server software and
  configuration (G8). No statement is made about model size, and absolute success rates are not compared between
  models.
- For Qwen4-35B-A3B-FP8 the evaluator misreads a share of the replies of both programs (above). The comparison of
  Gen-1 with Gen-0 for this model is made under that reading.
- Per-task counts and first-move counts are descriptions, with 0 to 32 discordant pairs per cell, and are not
  corrected for the number of looks.

### Files

`models_fresh32.csv` (successes per model, task and program), `models_fresh32_per_task.csv` (discordant pairs per
task), `models_fresh32_tests.csv` (the tests, Holm values, invalid shares and reading rule per model),
`models_fresh32_all_models_holm.csv` (descriptive Holm over five models) and `models_fresh32_replies.csv` (reply
counts per arm) are the output of the command above. The raw records stay on the cluster
(`runs_models32/`, `runs_models_smoke/`) and are not in git.
