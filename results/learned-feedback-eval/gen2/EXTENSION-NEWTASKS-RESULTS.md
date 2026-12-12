# Extension 2 results: Gen-0 against Gen-1 on tasks outside the twelve evaluated with these programs

Registration: [EXTENSION-NEWTASKS.md](EXTENSION-NEWTASKS.md) with Amendment 1. This file has two parts. The first
part (family, jobs, checks) was committed before any success count of this extension was read, as H7 requires. The
results are added after that commit.

## Holm family

`--models qwen3.5-9b,gemma-4-e4b`

Determined from the Slurm state and the run roots only (2026-12-12 16:50 UTC): each of the two models has two
finished arms under "Stop rules", that is, the 540 expected (task, seed) episodes of the STAY list per arm, each
finished normally and written by the expected program. No model was dropped and none is unfinished. Holm is applied
over the two models, separately for T1 and for T2; T3 is reported raw.

Analysis script: `scripts/learned-feedback-eval/summarize_newtasks.py`, sha256 (first 12) `7458fd0f4d1d`, run as
`python summarize_newtasks.py --runs runs_newtasks --models qwen3.5-9b,gemma-4-e4b` on a copy of the episode
records (`meta.json`, `steps.jsonl` and `summary.json` of the 2,160 episodes; archive of 6,480 files made on the
cluster on 2026-12-12 16:46 UTC, sha256 `a7ec82ab32a0a92f2c74ea63b78c75cfb60ab9cdc47bf977afc7c091cbbaf71e`).

## Jobs

Times are UTC on 2026-12-12. All jobs ran once; there was no resubmission and no void run.

| Job | Slurm id | Name | State | Submitted | Started | Ended | Elapsed | Node |
|---|---|---|---|---|---|---|---|---|
| readiness check (no GPU) | `8414` | `tlf-newtasks-ready` | COMPLETED 0:0 | 12:03:19 | 12:03:19 | 12:05:35 | 0:02:16 | gpu-8-vm |
| N0-q | `8415` | `tlf-new-qwen-gen0` | COMPLETED 0:0 | 12:12:19 | 12:12:19 | 13:37:33 | 1:25:14 | gpu-8-vm |
| N1-q | `8416` | `tlf-new-qwen-gen1` | COMPLETED 0:0 | 12:12:19 | 13:37:33 | 14:55:07 | 1:17:34 | gpu-8-vm |
| N0-g | `8417` | `tlf-new-gemma-gen0` | COMPLETED 0:0 | 12:12:19 | 12:24:20 | 13:43:48 | 1:19:28 | gpu-1-vm |
| N1-g | `8418` | `tlf-new-gemma-gen1` | COMPLETED 0:0 | 12:12:19 | 13:43:48 | 14:58:00 | 1:14:12 | gpu-1-vm |

- The four runs were submitted together after the readiness check had passed and after the approval of the job list
  and the two nodes. Each arm ran on one node, and both arms of a model ran on the same node.
- GPU time of the four runs: 5 hours 16 minutes (registered estimate: about 6.2 hours).

## Checks of the four arms

Read from the job state, the start, ready and finish lines of the job logs, the server logs, and the fields
`finished_normally`, `invalid_replies`, `steps`, `wall_s` and the raw replies. No success count was read for this
table.

| Arm | Job | Episodes finished normally | Steps | Invalid replies | Replies with `<think>` or `</think>` | Mean `wall_s` per episode | Program | `code_commit` | vLLM, `enable_thinking` |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B, Gen-0 | `8415` | 540 of 540 | 12,059 | 0 | 0 | 9.14 s | `88c72993b4fc` | `45adb6f` | 0.34.0, False |
| Qwen3.5-9B, Gen-1 | `8416` | 540 of 540 | 10,863 | 0 | 0 | 8.37 s | `5356fb6a3d51` | `45adb6f` | 0.34.0, False |
| Gemma-4-E4B-it, Gen-0 | `8417` | 540 of 540 | 13,230 | 0 | 0 | 8.26 s | `88c72993b4fc` | `45adb6f` | 0.34.0, False |
| Gemma-4-E4B-it, Gen-1 | `8418` | 540 of 540 | 12,716 | 0 | 0 | 7.90 s | `5356fb6a3d51` | `45adb6f` | 0.34.0, False |

Every arm holds the 20 registered seeds (401, 403 to 421) on each of the 27 tasks of the STAY list, and every episode
records `code_commit` `45adb6f888466c214527c8ff2acac514ccb724df`. The server log of every job names vLLM 0.34.0 and
shows `default_chat_template_kwargs` `{'enable_thinking': False}`. The invalid-reply share is 0 for every arm, so the
5% rule does not apply to either model.
