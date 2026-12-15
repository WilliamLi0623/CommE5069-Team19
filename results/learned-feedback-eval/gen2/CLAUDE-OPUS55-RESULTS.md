# Claude Opus 5.5 on the 27 external Meta-World tasks: results

Registration: [`CLAUDE-OPUS55.md`](CLAUDE-OPUS55.md) (`CODE_COMMIT`: `87ce3ab35091d561d2eb992dc1d3be9b0639e8ab`, amended by Amendment 1 commit `c146afc3a0e622fef2e57be5021215e580bb964b` before any Kiro-CLI episode). All runs load the registered cluster evaluator `run_vllm_meta.py` (`098bf0e319d6`, commit `6909491`) unchanged for `feedback_mw.py` (`88c72993b4fc`, Gen-0) and `feedback_mw_gen1.py` (`5356fb6a3d51`, Gen-1).

## Summary

- **Amended 27-task run (`540` pairs, `1,007` direct Anthropic API + `73` Kiro-CLI episodes):** `Claude Opus 5.5` solved **`502` of `540`** episodes (`93.0%`) under Gen-0 and **`515` of `540`** (`95.4%`) under Gen-1 (`22` solved only under Gen-1, `9` only under Gen-0; `d = +13`). Under Gen-1, `20` of the `27` tasks reached `20/20`.
- **Registered reading (`floor rule`):** Only **`5` of `27` tasks** have a non-zero difference $d_t \neq 0$ (`4` higher under Gen-1, `1` lower, `22` equal), fewer than the pre-registered minimum of `6`. Under the registered rule, the tests are listed without a reading: `T1` (task-level sign-flip, primary) `p = 0.2500`, `T2` (layout-level sign-flip) `p = 0.0718`, `T3` (exact McNemar) `p = 0.0294`.
- **Pure direct-API sensitivity checks (zero Kiro-CLI episodes):**
  - **`22` pure-API tasks (`440` pairs):** Gen-0 `423` vs. Gen-1 `431` (`10` only Gen-1, `2` only Gen-0; `T1 p = 0.5000`, `T2 p = 0.0557`, `T3 p = 0.0386`).
  - **`487` matched pure-API `(task, seed)` pairs:** Gen-0 `465` vs. Gen-1 `473` (`14` only Gen-1, `6` only Gen-0; `T3 p = 0.1153`).
- **Formatting and refusals:** **`0` invalid replies** across all `7,974` kept steps (`4,216` Gen-0, `3,758` Gen-1), `0` clipped actions, `0` arithmetic replies, and `8,034` of `8,034` real ledger calls ended with `stop_reason = end_turn` (`0` refusals, `0` `max_tokens`).

---

## Execution, backends, and cost (`2026-12-14` UTC)

| Stage / Jobs | Backend | Episodes kept | Real calls | Spend | Notes |
|---|---|---:|---:|---:|---|
| Dry run (`8587`, `8588`) | `anthropic-fake` | 0 (`54` dry) | 0 | `$0.00` | `claude_eval/dryrun/20261214T133500Z`, `COMPLETED 0:0` |
| Pilot (`8589`, `8590`) | `anthropic` (`2.20.0`) | 54 (`seed 401`) | 377 | `$2.57` | `C = $2.5672`; `20 * C = $51.34 <= $180` -> `full20` |
| Direct API `full20` (`8596`, `8597`) | `anthropic` (`2.20.0`) | +953 (`1,007` total) | +6,404 | `+$37.64` | Halted at `14:11Z` on HTTP 400 (account credits exhausted); `$0.30` in 7 aborted episodes; key deleted from cluster (`KEY_ABSENT_OK`) |
| Kiro smoke (`kiro-smoke`) | `kiro-fake` | 0 (`1` dry) | 0 | `0.00` cr | `30` steps over `ssh -> srun` stdio bridge, `COMPLETED 0:0` |
| Kiro bridge (`8615`–`8618`, `8621`) | `kiro-cli` (`llf-eval-opus55`) | +73 (`1,080` total) | +1,253 | `213.05` cr | `53` Gen-0 + `20` Gen-1 episodes; `4.51` cr in interrupted `w0` attempt before resume (`8621`) |

| Arm | Episodes | Backends (`anthropic` / `kiro-cli`) | Steps | Invalid (`share`) | Calls | Input tok | Cache write tok | Cache read tok | Output tok | Direct API USD | Kiro credits | Stop reasons |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Gen-0 (`88c72993b4fc`) | 540 | `487` / `53` | 4,216 | `0` (`0.0000`) | 4,216 | 26,880 | 888,147 | 7,717,774 | 710,111 | `$20.29` | `146.48` | `end_turn` `4,216` |
| Gen-1 (`5356fb6a3d51`) | 540 | `520` / `20` | 3,758 | `0` (`0.0000`) | 3,758 | 27,088 | 950,176 | 7,621,165 | 661,640 | `$19.62` | `62.06` | `end_turn` `3,758` |

Ledger totals across all `8,034` real calls: **`$40.21`** USD (`$39.91` in kept episodes + `$0.30` in interrupted episodes) and **`213.05` Kiro credits** (`208.54` kept + `4.51` interrupted). `summarize_claude.py --precheck` passed with `0` defects prior to reading any success field.

---

## Amended 27-task results (`540` paired episodes per arm)

### Tests and reading

| Scope | Tasks | Pairs | Gen-0 | Gen-1 | `sum d_t` | Only Gen-1 / Only Gen-0 | T1 `p` | T2 `p` | T3 `p` | Reading |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **Amended all 27 tasks** | 27 | 540 | 502 | 515 | +13 | 22 / 9 | 0.2500 | 0.0718 | 0.0294 | **floor rule** (`5 < 6` nonzero tasks) |
| Pure direct-API tasks | 22 | 440 | 423 | 431 | +8 | 10 / 2 | 0.5000 | 0.0557 | 0.0386 | sensitivity (`3 < 6` nonzero tasks) |
| Matched pure-API pairs | 27 | 487 | 465 | 473 | +8 | 14 / 6 | - | - | 0.1153 | sensitivity (paired subset) |
| Mixed-backend tasks | 5 | 100 | 79 | 84 | +5 | 12 / 7 | - | - | - | descriptive |

### Plan-group summary (`27` tasks)

| Plan group | Tasks | Episodes | Gen-0 | Gen-1 | Diff | Only Gen-1 | Only Gen-0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no position stage` | 5 | 100 | 99 | 98 | -1 | 1 | 2 |
| `push plan` | 8 | 160 | 145 | 154 | +9 | 9 | 0 |
| `press plan` | 6 | 120 | 120 | 120 | +0 | 0 | 0 |
| `linear plan` | 4 | 80 | 58 | 63 | +5 | 12 | 7 |
| `rotate plan` | 4 | 80 | 80 | 80 | +0 | 0 | 0 |

### Per-task breakdown (`20` registered BED layouts per task)

| Plan | Task | Gen-0 (`api`/`kiro`) | Gen-1 (`api`/`kiro`) | `d_t` | Only Gen-1 | Only Gen-0 |
|---|---|---:|---:|---:|---:|---:|
| `no position stage` | `reach-wall` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `no position stage` | `bin-picking` | 19/20 (20/0) | 18/20 (20/0) | -1 | 1 | 2 |
| `no position stage` | `shelf-place` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `no position stage` | `pick-out-of-hole` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `no position stage` | `peg-insert-side` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `push-back` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `sweep` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `sweep-into` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `plate-slide` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `plate-slide-back` | 8/20 (20/0) | 15/20 (20/0) | +7 | 7 | 0 |
| `push plan` | `plate-slide-side` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `push plan` | `plate-slide-back-side` | 19/20 (20/0) | 20/20 (20/0) | +1 | 1 | 0 |
| `push plan` | `coffee-push` | 18/20 (20/0) | 19/20 (20/0) | +1 | 1 | 0 |
| `press plan` | `button-press` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `press plan` | `button-press-topdown-wall` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `press plan` | `button-press-wall` | 20/20 (11/9) | 20/20 (20/0) | +0 | 0 | 0 |
| `press plan` | `coffee-button` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `press plan` | `handle-press` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `press plan` | `handle-press-side` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `linear plan` | `window-open` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `linear plan` | `window-close` | 19/20 (20/0) | 19/20 (20/0) | +0 | 0 | 0 |
| `linear plan` | `handle-pull` | 12/20 (1/19) | 12/20 (8/12) | +0 | 3 | 3 |
| `linear plan` | `handle-pull-side` | 7/20 (10/10) | 12/20 (12/8) | +5 | 9 | 4 |
| `rotate plan` | `door-close` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `rotate plan` | `door-lock` | 20/20 (18/2) | 20/20 (20/0) | +0 | 0 | 0 |
| `rotate plan` | `faucet-open` | 20/20 (20/0) | 20/20 (20/0) | +0 | 0 | 0 |
| `rotate plan` | `faucet-close` | 20/20 (7/13) | 20/20 (20/0) | +0 | 0 | 0 |
| **all** | **27 tasks** | **502/540 (487/53)** | **515/540 (520/20)** | **+13** | **22** | **9** |

Exact CSV outputs: [`claude_opus55_per_task.csv`](claude_opus55_per_task.csv), [`claude_opus55_tests.csv`](claude_opus55_tests.csv), [`claude_opus55_usage.csv`](claude_opus55_usage.csv), and [`claude_opus55_sensitivity.csv`](claude_opus55_sensitivity.csv).

---

## Verification and scope caveats

- **Independent blind recomputation:** Two independent agents (without access to `summarize_claude.py`, `summarize_newtasks.py`, or any CSV output) recomputed every per-task count, discordant pair, T1/T2/T3 p-value, reading, pure-API sensitivity check (`22` tasks / `487` pairs), reply/arithmetic audit, and ledger total directly from `runs_api_records.tgz` (sha256 `2173246395ff6e6fa85af824accd23345f357c9a3765e9c8a030eae4ee91d819`). Both agreed with all four CSVs with **`0` mismatches**.
- **Scope caveats (per `CLAUDE-OPUS55.md`):**
  1. Do not rank these counts against the open-weight models (`max_tokens=8192`, adaptive thinking, non-greedy sampled replies, and `SYSTEM` image/no-explanation differences).
  2. The `73` Kiro-CLI episodes (`53` Gen-0, `20` Gen-1) ran via `kiro-cli` agent `llf-eval-opus55` rather than the direct Anthropic SDK, creating backend asymmetry on the `5` mixed tasks (`button-press-wall`, `door-lock`, `faucet-close` all `20/20` on both; `handle-pull` `12/20` vs `12/20`; `handle-pull-side` `7/20` vs `12/20`). Pure direct-API sensitivity checks confirm the same ceiling behavior without Kiro (`423` vs `431` of `440`).
  3. One run per episode with sampled replies, `facts` level only, `20` registered layouts only, no tool-plan task.
