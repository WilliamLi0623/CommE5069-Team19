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

Not read when this part was committed.
