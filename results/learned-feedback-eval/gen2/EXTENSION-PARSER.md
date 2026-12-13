# Extension 3: Gen-0 against Gen-1 for two models under a corrected action parser (sensitivity analysis)

Written on 2026-12-12 and 2026-12-13 (Taipei), before any run below was submitted: first draft on 12-12; step 2 of
the rule was revised twice on 12-13 after two readings of the stored replies ("How step 2 was fixed"). The commit
that adds this file is the `CODE_COMMIT` recorded in every job of this extension. Results will go into a separate
file in this folder.

**What this is.** A post-hoc sensitivity analysis, written after the results of all five models had been read
(`README.md` and `EXTENSION-MODELS-RESULTS.md` in this folder). It re-runs Gen-0 and Gen-1 for two models with
another action parser. "Corrected" is the working name of that parser; it names the rule below and is not a claim
that the rule reads every reply as the model meant it. Before the first draft of the rule, the association between
misread replies and failure had been looked at for Qwen4-35B-A3B-FP8: under Gen-1, 42 of the 117 episodes with a
clipped reply (a reply in which the registered parser reads a value beyond 1 or -1; the count of
`summarize_models.py`, 294 replies; `EXTENSION-MODELS-RESULTS.md` gives 121 episodes next to an independent count of
316 replies) were solved, against 143 of the 171 episodes without one. For Gemma-4-E4B-it, the 12 misread
first replies are all under Gen-1, and the counts after removing those 12 pairs (69 and 76 of 276) were published in
the "Notes on the evaluator" of `README.md`. So the direction in which the misreadings were expected to work was
known before the first draft. The drafts and the two revisions of the rule used the reply text, the stored actions,
the invalid flags and the token counts of the stored replies, and no success field.

**How close the registered values are to 0.05.** For Qwen4-35B-A3B-FP8 the registered McNemar test has 58 and 37
discordant pairs, p = 0.0396; with 57 and 38 it would be 0.0642. One episode decides the side. Each arm was run
once, so run-to-run variation is not measured, and no re-run with the flag off is made here. A change of side of
0.05 between the registered runs and the re-runs can therefore come from run-to-run variation alone and is not
read as an effect of the parser.

**Relation to `PROTOCOL.md`.** `PROTOCOL.md` says: "After F-0 and F-1 start, no program is changed on the basis of
fresh-seed results. Any later version needs layouts outside both seed sets." `EXTENSION-MODELS.md` treats the parser
like the program ("It changes no program, prompt, parser, task, seed or setting, so the rule of `PROTOCOL.md` ... is
not touched"). This extension changes the parser after the fresh-layout results were read and runs on the same 32
layouts, so it departs from that rule; for that reason it has no confirmatory standing. The statements "the parser
is unchanged" of the earlier registrations remain true for their jobs, which ran the registered parser.

**What stands.** The registered results of `README.md` and `EXTENSION-MODELS-RESULTS.md` stand whatever this
extension shows. No p-value of this analysis enters a Holm family, replaces a registered value or upgrades a
registered reading. This file changes no program, prompt, task, seed, setting or server configuration; it changes
the action parser, behind a flag that is off by default.

## Question

The evaluator reads a model's reply with `parse_action`. Two kinds of misreading were found after the results were
read.

- **Arithmetic inside the action.** Gemma-4-E4B-it under Gen-1 wrote arithmetic inside the action in 12 first replies,
  for example `[0.006, 0.58, 0.14 - 0.05, 0.0]`. The parser takes the first four numbers, so z = 0.14 and gripper =
  0.05. One Qwen3-14B reply under Gen-0 has the same form.
- **Text around the action.** Qwen4-35B-A3B-FP8 writes text around the action in about 28% of its replies (a line
  such as `**Step 9**`, an analysis with coordinates, then `**[0.127, 0.599, 0.05, 1.0]**`). A reply without an
  `Action:` label is read as its first four numbers, so the step number becomes x.

Question, for each of the two models: if every reply is read with the corrected parser below and both programs are
run again, how many episodes does Gen-1 solve against Gen-0 on the same 32 fresh layouts of the nine tasks, and
what do the two registered tests give?

The registered values are Gemma-4-E4B-it 82 (Gen-1) and 72 (Gen-0) of 288, McNemar p = 0.2750, sign-flip p = 0.1345;
Qwen4-35B-A3B-FP8 185 and 164 of 288, McNemar p = 0.0396, sign-flip p = 0.0677.

## The corrected parser

`scripts/learned-feedback-eval/action_parser.py` holds `parse_action(text, corrected=False, cut=False)`. With
`corrected=False` the body is the registered `parse_action` of `run_vllm_meta.py` (`098bf0e319d6`), moved without a
change, and `cut` is ignored. `cut` is true when the reply reached the token limit: the completion tokens that the
server reports for the reply are at or above `max_tokens` (256 in every run). This stands in for the finish reason
"length", which the records do not hold; a complete reply of exactly 256 tokens also counts as cut, and a reply for
which the server reports no token count counts as not cut. With `corrected=True`:

0. In the reply, the character U+2212 (typographic minus) is replaced by the ASCII minus.
1. **Label step**, as registered: the lines that start with an `Action:` label (the registered pattern) are tried
   from the last to the first. A label line gives the first bracketed group on that line, or else the rest of the
   line (the next non-empty line when the rest is empty). If that gives exactly four numbers, they are the action;
   otherwise the next earlier label line is tried. Added: if the bracketed group has exactly four comma-separated
   elements, every element is a valid arithmetic expression of the grammar below and at least one is not a plain
   number, the four values of the expressions are the action (this is tried before the count of numbers; no stored
   reply has both readings).
2. If no label line gives an action: the **candidates** are the bracketed groups without a nested bracket whose
   content is either exactly four numbers separated by one or more commas and white-space characters (white space,
   but no comma, may stand before the first and after the last number), or four comma-separated elements accepted
   by the arithmetic grammar with at least one element that is not a plain number.
   A candidate **ends its line** when nothing but white space (Python `str.isspace`) and the marks
   ``* _ ` ] } ) " ' > . , ;`` stands between its closing bracket and the next line feed (the character `\n`; a
   carriage return alone is white space, not a line end) or the end of the reply. The **last candidate that ends
   its line** is the action. If no candidate ends its line: when `cut` is true the reply is invalid; otherwise the
   last candidate in the reply is the action.
3. If there is no candidate: the numbers of the reply are counted with the pattern of the registered fallback,
   `-?\d+\.?\d*(?:e-?\d+)?`. Exactly four numbers are the action (the registered fallback reads the same four).
   Fewer than four: invalid, as registered. Five or more: invalid. This is where the rule departs most from the
   registered fallback, which reads the first four numbers of any reply with four or more.

A **plain number** is an element that, without surrounding white space, is a full match of the registered number
pattern `[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`. Values of a plain list are clipped to [-1, 1] and formatted
exactly as the registered parser formats them (a plain number too large for a float is clipped, as registered). In
a list with an arithmetic element, all four values are rounded with Python `round(x, 6)` and then clipped, and
every value must be finite, so a number too large for a float makes such a list no candidate. An
invalid reply is handled as before (the hand holds its position, and the next prompt says that the reply was not a
valid action).

Arithmetic grammar, evaluated without `eval`:

    element := expr
    expr    := term (('+' | '-') term)*
    term    := factor (('*' | '/') factor)*
    factor  := ('+' | '-') factor | NUMBER | '(' expr ')'
    NUMBER  := (digits ['.' [digits]] | '.' digits) [('e' | 'E') ['+' | '-'] digits]

NUMBER is unsigned; digits are the characters matched by `\d`. White space is allowed between tokens. An element is
not accepted when a division by zero occurs, when its final value is not finite (an infinite intermediate value is
allowed), when it holds a letter or any other symbol, or when more than 32 parentheses and unary signs are nested
(counted together; a chain of 32 is accepted, 33 is not).

With the flag off, `parse_action` is the registered function.

`parse_changes(text, cut)` returns the registered parse, the corrected parse and the rule that makes them differ:
`minus` (step 0 alone gives the corrected parse), `arithmetic`, `list` (a candidate is read instead of the first
four numbers), `no action` (the corrected parse is invalid: step 3 with five or more numbers, or step 2 at the
token limit), or none when they agree.

### How step 2 was fixed

Step 2 was fixed in three passes over the stored Qwen4-35B-A3B-FP8 replies, all before this file was committed and
before any job was submitted. Reply text, stored actions and token counts were read, and no success field. The counts below are for Gen-0 and Gen-1 and are those of the final rule (lists are
counted after step 0).

*First draft (12-12): the last candidate.* The stored replies with two or more differing four-number lists were then
read: 48 and 33, of which the label step reads 17 and 6 and step 2 handles 31 and 27. In 8 of these 58 (4 and 4) the
list stated as the action ends its line near the top of the reply and the last list stands inside a later sentence:
in 7 it quotes an earlier action ("In step 13 I mistakenly used ...") and in 1 it proposes the action of the
following step. The draft read the quoted list.

*Second pass (12-13): the last candidate that ends its line*, where the marks allowed after the list were white
space, `*`, `_`, the backtick and one full stop. With that set, 36 and 38 replies had no candidate that ends its
line, and an independent review of them found two groups.

- In 26 and 23 the list is followed only by the closing marks of a wrapper: `[[...]]`, `[{"action": [...]}]`,
  `"[...]"`, `<function=[...]>`. The list is the stated action. The marks `] } ) " ' > , ;` and further full stops
  were therefore added to the set. On every stored reply that had a candidate ending its line under the narrow set,
  the wider set gives the same action.
- In 10 and 15 every list stands inside a sentence or is followed by other text. Of these, 7 and 11 reached the
  token limit: in 6 and 9 the only complete lists quote an earlier action (or, once, the example list of the prompt)
  and the reply is cut off before it has stated an action, in some of them while the list of the action is being
  written; in 1 and 2 the list is the stated action and what follows it (a remark, or further keys of a JSON
  record) is cut off. The other 3 and 4 did not reach the limit, and in all 7 the list is the stated action,
  followed by a remark, wrapped in tags, or inside a JSON object with further keys.

*Final rule: a reply with no candidate that ends its line is invalid when it reached the token limit and is read
as its last candidate otherwise.* A reply cut off at the limit with only quoted lists is thus treated like a reply
cut off without any list (the hand is held), where the second pass would have executed the quoted action again.

What the final rule does on the stored replies where its reading is open to question (lower bounds for the cases
found by search and by reading):

- The 8 replies of the first pass: the list stated as the action is read. In 2 and 3 of them this is also what the
  registered parser reads.
- 15 replies (6 and 9) cut off with quoted lists only: invalid. 3 replies (1 and 2) cut off after a stated action
  that does not end its line: invalid as well, although an action is stated.
- At least 12 replies (8 and 4) state a list that ends its line, withdraw it ("let me reconsider", "Wait — that's
  wrong") and state another list that ends its line. The later list is read. In 1 of them (Gen-1, push) the later
  list stands on a line `Target: [...]` and the reply goes on after it up to the token limit.
- 5 replies (4 and 1) read by the label step hold a later list that ends its line and differs from the list on the
  label line (for example under "Corrected action:"). The label line is read, as registered.
- At least 9 replies (4 and 5) repeat an earlier action as a record and state no new action: 8 (3 and 5) echo the
  record of an earlier step in the format of the prompt, for example `[Step 25] Your action: [...]` in the reply of
  step 26, and 1 (Gen-0) writes `Previous Action: [...]`. The echoed list ends its line and is read; 8 of the 9
  reached the token limit. At least 1 further reply (Gen-0) echoes the example list of the prompt in the same way. (A record
  of the current step, `[Step 13] Your action: [...]` in the reply of step 13, is the stated action and is read.)
- At least 13 replies (4 and 9) state an action in a form that is not a candidate and become invalid: 8 (4 and 4)
  end at the token limit inside the list with all four numbers written and the closing bracket missing, and at
  least 5 (Gen-1) carry markup inside the brackets or no brackets (`[**-0.047, 0.877, 0.348, 1.0**]`,
  `[$-0.069, 0.663, 0.05, -1.0$]`). Further replies end at the limit earlier inside a list.

No stored reply of the other four models has two differing four-number lists, and none reached the token limit
(for Gemma-4-E4B-it and Qwen3.5-9B this was checked on the cluster records, which hold the token counts).

## Census of the stored replies (reply text only, no success field)

Qwen4-35B-A3B-FP8, Gen-0 / Gen-1, 5,067 / 4,560 replies. The census was made before the rule was written, on the
replies as stored (without step 0); every reply falls in exactly one of the first six unindented rows.

| Structure of the reply | Gen-0 | Gen-1 |
|---|---:|---:|
| label line that yields four numbers | 486 | 434 |
| no such label line; the last bracketed four-number list equals the first four numbers of the reply | 3,930 | 3,494 |
| no such label line; the last bracketed four-number list differs from the first four numbers | 409 | 386 |
| &nbsp;&nbsp;of these, two or more differing four-number lists | 30 | 25 |
| exactly four numbers and no bracketed four-number list | 9 | 10 |
| fewer than four numbers (invalid under the registered parser) | 15 | 24 |
| more than four numbers and no bracketed four-number list | 218 | 212 |
| contains U+2212 (any row) | 52 | 78 |

Replies with two or more differing four-number lists number 47 and 31 over all rows on the replies as stored (48
and 33 after step 0, the count used in the rest of this file); the indented row counts the 30 and 25 of the 47 and
31 that fall in its parent row.

The replies of the other four models hold no text around the action, except the 12 Gemma-4-E4B-it replies above and
one Qwen3-14B Gen-0 reply with arithmetic.

## Result of `check_parse_corpus.py` on the ten stored arms (2026-12-13, local copies of the stored records)

With the flag off, the registered parser reproduces the stored action of every reply (and `None` for every reply
stored as invalid) in all ten arms: 0 differences in 57,718 replies. With the flag on, replies whose parse changes:

| Arm | Replies | At the token limit | Changed | minus | arithmetic | list | no action | Episodes with no changed reply | Replies with two or more differing lists |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-E4B-it Gen-0 | 7,202 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Gemma-4-E4B-it Gen-1 | 6,773 | 0 | 12 | 0 | 12 | 0 | 0 | 276 of 288 | 0 |
| Qwen3.5-9B Gen-0 | 6,004 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Qwen3.5-9B Gen-1 | 5,657 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Qwen3-14B Gen-0 | 7,151 | 0 | 1 | 0 | 1 | 0 | 0 | 287 of 288 | 0 |
| Qwen3-14B Gen-1 | 6,069 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Qwen3.8-27B-FP8 Gen-0 | 5,280 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Qwen3.8-27B-FP8 Gen-1 | 3,955 | 0 | 0 | 0 | 0 | 0 | 0 | 288 of 288 | 0 |
| Qwen4-35B-A3B-FP8 Gen-0 | 5,067 | 434 | 636 | 8 | 0 | 409 | 219 | 95 of 288 | 48 (29 changed) |
| Qwen4-35B-A3B-FP8 Gen-1 | 4,560 | 405 | 604 | 4 | 0 | 379 | 221 | 139 of 288 | 33 (24 changed) |

The local copies of the Gemma-4-E4B-it and Qwen3.5-9B records were made without the token count of each reply. For
such a record the script takes the reply as not at the limit and prints the length of the longest reply (28 to 32
characters in these four arms). The records on the cluster hold the token counts, and the check there gives 0
replies at the limit for these four arms. For the two Qwen4 arms the script also prints:

- replies that become invalid: 219 and 221, of which 201 and 203 reached the token limit and 18 and 18 did not;
- replies in which no four-number list ends its line: read as the last list 3 and 4, invalid at the token limit 7
  and 11 (these are counted in the line above);
- of the replies with two or more differing lists, handled by step 2: 31 and 27; the list read is not the last
  list: 4 and 4; no list ends its line: 0 and 2.

With the 15 and 24 replies that are invalid under both parsers, 234 of 5,067 stored Gen-0 replies (4.6%) and 245 of
4,560 stored Gen-1 replies (5.4%) of Qwen4-35B-A3B-FP8 are invalid under the corrected rule; the registered runs
had 0.30% and 0.53%. No reply of the other models becomes invalid.

Of the `no action` replies, 212 and 210 come from step 3 (five or more numbers and no candidate) and 7 and 11 from
the token-limit rule of step 2. The `no action` and `list` counts are not the census rows "more than four numbers
and no bracketed list" (218 and 212) and "differs from the first four numbers" (409 and 386), for three reasons.
Step 0 makes lists out of some groups that hold U+2212. The replies cut off with lists inside sentences only (7 and
11) are `no action`. And a reply whose list that ends its line holds the first four numbers of the reply is not
changed, whatever its later lists are.

The check is repeated on the cluster copies of the stored records, with the files of this commit copied to the
cluster, before this file is committed and before any job is submitted; its result is the last line of this file.

## What is held fixed

- **Programs.** Gen-0 `feedback_mw.py` (`88c72993b4fc`) and Gen-1 `feedback_mw_gen1.py` (`5356fb6a3d51`), the same as
  the stored runs.
- **Evaluator.** `run_vllm_meta.py` changes in these respects only: it imports `parse_action` and `parse_changes`
  from `action_parser.py`, has the option `--parse_corrected` (default on when the environment variable
  `PARSE_CORRECTED` is exactly `1`), and passes `cut` (completion tokens of the reply at or above `--max_tokens`) to
  the parser. With the flag on it prints one line at start (`parse_corrected=1 evaluator_sha=... parser_sha=...`),
  adds `"parse_corrected": true`, `"evaluator_sha"` and `"parser_sha"` (sha256, first 12, of the two files as read at
  start) to `meta.json`, and adds `"parse_changed"` (true or false) to every step record that has a reply. With the
  flag off it writes the same files, keys and values as the registered version (`098bf0e319d6`). Job scripts
  unchanged: `run_vllm_eval.sbatch` (`ba2e4daae4c8`) for Gemma-4-E4B-it, `run_vllm_eval_ext.sbatch` (`0d4ce0543efb`)
  for Qwen4-35B-A3B-FP8. `mw_env.py` (`f7477fd3bf02`) is unchanged.
- **Tasks.** reach, hand-insert, assembly, push, button-press-topdown, drawer-open, door-open, stick-push,
  drawer-close.
- **Seeds.** The 32 fresh-layout seeds of `EXTENSION-MODELS.md`.
- **Settings.** Facts level, at most 30 steps, temperature 0, `max_tokens` 256, thinking off through
  `TEMPLATE_KWARGS='{"enable_thinking":false}'`, the `vllm serve` arguments of the job scripts, one run per arm, one
  GPU per job.
- **Gemma server.** As in the stored runs (jobs `8395` and `8396`, read from their server logs on 2026-12-13): vLLM
  0.34.0, model `google/gemma-4-E4B-it`, conda environment `vllm`, non-default server arguments
  `default_chat_template_kwargs {'enable_thinking': False}`, `max_model_len 32768`, `gpu_memory_utilization 0.88`,
  `max_num_seqs 16`.
- **Qwen4 server.** The configuration F2 of `EXTENSION-MODELS.md` (conda environment `vllm-qwen4`, vLLM
  `0.35.0rc1.dev290+gf8d351340`, Rust front end, `--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1
  --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --language-model-only`,
  same snapshot), for both arms, as in the stored runs (jobs `8408` and `8409`).
- **Node.** `gpu-1-vm` for all four jobs, because the stored runs of both models ran there. Both arms of a model run
  on the same node.

Besides the parser flag, a job differs from the stored run of its arm in the run root, the `CODE_COMMIT`, the job
name and the `MODEL_TAG` (the served-model name, `<tag>-gen0-parsefix` or `<tag>-gen1-parsefix` in place of
`...-fresh32`); every other item of the submit line is the same string.

A re-run is not a re-scoring. After the first reply that the corrected parser reads differently, the episode takes
another path, so its later replies are new model outputs.

**The shared working directory.** The jobs run in `/u701/x366li/llf/team-learned-feedback`, the directory of the
other extensions. `run_vllm_meta.py` there is replaced by the version of this commit and `action_parser.py` is
added only after all four jobs of `EXTENSION-NEWTASKS.md` (`8415` to `8418`) have finished; they ended by
2026-12-12 14:58 UTC and ran the registered evaluator. Before the replacement `squeue` is read: no job of the
account may be queued or running, and while the replaced file is in place no job other than the four of this
extension is submitted in the directory. In that time `submit_newtasks_jobs.sh` refuses to submit,
because it checks the evaluator hash `098bf0e319d6`; the submit script of `EXTENSION-MODELS.md` has no such check,
and all its jobs are finished. A job reads the evaluator and the parser once, at start. The registered
`run_vllm_meta.py` is put back after the fourth job has started and passed its flag check, and its hash
(`098bf0e319d6`) is then recorded in the results file; `action_parser.py` stays and is not read by the registered
file. A resubmission after that needs the replaced file again, and `submit_parser_jobs.sh` refuses until it is in
place.

## Arms and jobs

All jobs are submitted through `submit_parser_jobs.sh` with `PARSE_CORRECTED=1`, into new run roots that did not
exist when this file was written.

| Job | Name | Model | Program | Job script | `MODEL_TAG` | Run root | Node | Expected hours |
|---|---|---|---|---|---|---|---|---|
| P0-g | `tlf-parse-gemma-gen0` | Gemma-4-E4B-it | Gen-0 | `run_vllm_eval.sbatch` | `gemma-4-e4b-gen0-parsefix` | `runs_fresh32_parsefix/gemma-4-e4b-gen0` | gpu-1-vm | 0.75 |
| P1-g | `tlf-parse-gemma-gen1` | Gemma-4-E4B-it | Gen-1 | `run_vllm_eval.sbatch` | `gemma-4-e4b-gen1-parsefix` | `runs_fresh32_parsefix/gemma-4-e4b-gen1` | gpu-1-vm | 0.75 |
| P0-q | `tlf-parse-q4-gen0` | Qwen4-35B-A3B-FP8 | Gen-0 | `run_vllm_eval_ext.sbatch` | `qwen4-35b-gen0-parsefix` | `runs_fresh32_parsefix/qwen4-35b-gen0` | gpu-1-vm | 1.05 |
| P1-q | `tlf-parse-q4-gen1` | Qwen4-35B-A3B-FP8 | Gen-1 | `run_vllm_eval_ext.sbatch` | `qwen4-35b-gen1-parsefix` | `runs_fresh32_parsefix/qwen4-35b-gen1` | gpu-1-vm | 0.95 |

Every job needs a yes from the team member who owns the cluster account, per job list and per node. The submit
script refuses to submit while `COMMIT`, the evaluator hash or the parser hash is a placeholder, when
`run_vllm_meta.py`, `action_parser.py` or `mw_env.py` in the cluster directory has another hash, when a program or
job-script hash differs, when `COMMIT` is not 40 hexadecimal digits, when a variable that a job script reads
(`MAX_STEPS`, `MAX_TOKENS`, `EVAL_STYLE`, `N_RUNS`, `SEED_START`, `VLLM_ENV`, `VLLM_SERVE_ARGS`,
`VLLM_USE_RUST_FRONTEND`, `PARSE_CORRECTED`) is set in the submitting shell, when a job of the same name is queued
or running or `squeue` fails, and when the run root already holds a `facts` folder (`RESUME=1` lifts the last
refusal for a resubmission). Other variables of the submitting shell reach the job through `--export=ALL`, as in
the stored runs; `submit_parser_jobs.sh hashes` prints those that start with `VLLM`, `CUDA`, `HF_`, `PYTHON` or
`PARSE`, and its output is given in the results file. `submit_parser_jobs.sh` holds the cluster
paths and the commit and is not in the repository; its sha256 is given in the results file with the job ids.

P0-g is a special case: no stored Gemma-4-E4B-it reply under Gen-0 changes under the corrected parser, so P0-g is a
second run of the stored arm in which every reply is expected to be read as before.

## Analysis steps

`scripts/learned-feedback-eval/summarize_parser_sensitivity.py`, run with `--models` (no default) and with
`--expect-evaluator`, `--expect-parser` and `--expect-commit` set to the hashes recorded at the end of this file and
to the commit that adds this file. It imports `FRESH_SEEDS`, `SHA`, `TASKS`, `load`, `mcnemar` and `sign_flip` from
`summarize_gen2.py`, which is not changed. `--models` lists the models whose two re-run arms are finished,
determined from the Slurm state and the checks of "Stop rules" only. If the script reports PROBLEMS for a listed
model, the output is reported, the arm concerned is void ("Stop rules"), and after the repeat, or when no repeat is
left, the list is written again without a model that has no two finished arms. PROBLEMS that come from an error of
the analysis script and not of the run are reported, and the script is corrected in a commit made before any success
count is read. Per model, in this order:

1. **Completeness.** Both re-run arms and both stored arms hold the 288 expected episodes, each finished and written
   by the expected program (`load`). Every re-run episode has `parse_corrected` true and the expected
   `evaluator_sha`, `parser_sha` and `code_commit` and `max_tokens` 256 in `meta.json`, and every re-run step with a
   reply has a `completion_tokens` count, at least 1 unless the reply is empty. Replay: for every re-run step with a reply, the corrected parser
   applied to the stored reply (with `cut` from the step's `completion_tokens` and the episode's `max_tokens`) gives
   the stored action, or no action when the step is stored as invalid, and `parse_changed` is what `parse_changes`
   gives. Otherwise the script prints PROBLEMS, exits with status 1 and prints no result.
2. **Determinism.** For each arm, take the episodes in which no stored reply changes under the corrected parser
   (for Qwen4, 95 and 139 of 288; for Gemma-4-E4B-it, 288 and 276). For these the sequence of executed actions of
   the re-run is compared with the stored run: the number identical, the number that differ and the first differing
   step of each. k is the number of such episodes, over both arms, that differ. The prompts carry the executed
   actions (an invalid reply executes the hold action and is marked as invalid in the prompt), so an episode with
   the same executed actions is taken to have received the same prompts. Steps 1 and 2 are run first with
   `--determinism-only`, which prints and writes nothing that depends on a success field: the counts and every
   first differing step, also written to `parser_sensitivity_determinism.csv` (with `--out <folder>`). k is written, with the time,
   into the first lines of the results file before the full run is started. The full run prints the same block first and adds, in the model section, the number of these episodes
   whose success flag differs (also written to `parser_sensitivity_determinism_flags.csv`).
3. **Changed episodes** (table, no sentence). The episodes in which at least one stored reply changes: how many, by
   rule, the successes in the stored run and in the re-run, and how many are solved in both, only in the stored
   run and only in the re-run.
4. **Pair comparison under the corrected parser.** Re-run Gen-1 against re-run Gen-0: successes per task and in total,
   discordant pairs, the exact McNemar test (288 pairs) and the layout-level exact sign-flip test, raw p-values only,
   printed next to the registered values above.
5. **Re-run against stored** (table, no sentence). For each arm, the successes in the stored and in the re-run arm
   and the discordant pairs. For Gemma-4-E4B-it Gen-0 this compares two runs of one configuration.
6. **Invalid replies.** The share of invalid steps per re-run arm (sum of `invalid_replies` over sum of `steps`), next
   to the stored arm.
7. **Sentences** of the next section.

`--selftest` builds fake re-runs from the stored arms in a temporary folder and checks: the reference case (k = 0,
no episode whose outcome changes, the registered values above); that a changed action gives k = 1 and the k > 0
sentence, word for word; that a missing flag, a wrong hash, commit or `max_tokens`, a missing token count, an action
that the replay does not reproduce and a wrong `parse_changed` are reported as PROBLEMS; that a flipped success flag
of a re-run episode moves the count of the pair comparison; and that `--determinism-only` gives the same output and
the same CSV whether or not a success flag of the fake re-run is flipped.

## Reading rules (fixed before the re-runs, after the stored results were read)

Applied in this order, per model. X is the number of episodes solved under Gen-1 and Y under Gen-0 in the re-run.
The value 0.05 is used because it is the line of the registered tests; no significance level is claimed for this
analysis.

**A model with fewer than two finished re-run arms.** "Not tested (void or unfinished)", with the reason. This
includes a model whose arm was void and whose repeat was void or unfinished.

**Determinism first.** The script prints the sentence after the name of the model and a colon.

- k = 0. Sentence: "In all N episodes in which no stored reply changes under the corrected parser, the re-run executed
  the same actions as the stored run. This subset is selected by reply style and does not cover the changed
  episodes."
- k > 0. Sentence: "In k of N episodes in which no stored reply changes under the corrected parser, the re-run
  executed other actions than the stored run. Episodes with the same executed actions up to that step can
  therefore differ between two runs. This can come from the server itself or from server state left by other
  episodes that took another path; the design cannot separate the two. No difference between the re-run and the
  registered counts is attributed to the parser for this model."

k > 0 would not be a surprise for Qwen4-35B-A3B-FP8: G8 of `EXTENSION-MODELS.md` states that the fp8 caches of its
configuration can change replies at temperature 0. k = 0 says that the executed actions of N episodes were
reproduced; it does not say that the pipeline is deterministic for the changed episodes. With k > 0 the pair
sentence below is still written; the determinism sentence stands above it and is part of the reading.

**Then the pair comparison.** Sentence: "Under the corrected parser the model solves X of 288 episodes under Gen-1 and Y
under Gen-0 (McNemar p = a, sign-flip p = b); registered: x and y (McNemar p = a0, sign-flip p = b0)." followed by
exactly one of:

- both p-values at or above 0.05: "Both p-values are at or above 0.05: no difference between Gen-1 and Gen-0 is shown
  under the corrected parser."
- both below 0.05: "Both p-values are below 0.05 and Gen-1 solved more episodes than Gen-0; they are raw values, are
  not Holm-adjusted and enter no family." (with "fewer" when X is below Y)
- the two disagree: "The two tests disagree at 0.05, so a difference is not established (A4)."

Each of these ends with: "This is a sensitivity analysis added after the results were read; the registered result
stands."

**Invalid replies.** The shares of step 6 are reported next to the sentences. No threshold applies: holding the
hand on a reply without a readable action is part of the rule, and on the stored replies the rule makes 4.6% and
5.4% of the Qwen4 replies invalid. The rule R0 of `EXTENSION-MODELS.md` (more than 5% invalid replies) is not used
here.

"No difference shown" is not written as "no effect". The re-run counts are not compared with the registered counts by a
test, and no sentence says that the corrected parser changed or did not change the result beyond the numbers. Steps
3 and 5 are tables; no sentence is written about them. The script also prints headings, notes under its tables, the
line "k = ... of ... episodes differ" and a paragraph above the determinism table that says what is compared; these
are not sentences of the reading.

## What will not be claimed

- That the corrected parser is the right evaluator in general, or better than the registered one.
- That the registered result was wrong.
- A significance level for this analysis: it is one analysis of two models chosen after the results were read, and
  its p-values are raw.
- A cause for any difference between the re-run and the registered runs (the parser, the server, run-to-run
  variation). For Qwen4-35B-A3B-FP8 one episode decides the side of 0.05 of the registered McNemar test, and no
  replicate exists; a change of side is not read as an effect of the parser.
- Anything about the other three models, or about any other server configuration. No reply of Qwen3.5-9B, Qwen3-14B
  (apart from one) or Qwen3.8-27B-FP8 changes under the corrected parser, and they are not re-run.
- That every reply is now read as the model meant it. The cases of "How step 2 was fixed" in which the reading is
  open to question are counted there for the stored replies: 18 replies invalid at the token limit (15 with quoted
  lists only, 3 with a stated action), at least 10 echoed lists that are read, at least 13 stated actions in a form
  that is not read, at least 12 lists read after a withdrawn one and 5 label lines that win over a later list. The same kinds of reply will
  occur in the re-runs; the flag-on counts of `check_parse_corpus.py` on the re-run roots are reported for them as
  they are for the stored arms. (On a re-run root the script's flag-off line and its exit status 1 are expected,
  because the stored actions there are the corrected ones; they are not read.)
- That holding the hand is what the model would have done. Replies without a readable action (219 and 221 stored
  Qwen4 replies that the registered parser read as numbers) become invalid, the hand is held and the next prompt
  says so; the number is reported.

## Stop rules

- No rule, program, option, task list, seed list or setting is changed after the first job is submitted. One run per
  arm. A job that stops early or exits at start because the GPU is in use is resubmitted with the same arguments and
  the same run root (`RESUME=1`); a run root with missing or unexpected seeds, or a program hash other than those
  above, is reported and not used.
- **Checks before reading.** Before all four jobs have finished, checks read only: the job state and exit code; the
  log lines for start, server ready, `parse_corrected=1 ...` and finish; the server log (vLLM version,
  `enable_thinking`); and, per arm, the totals of `finished_normally`, `invalid_replies`, `steps` and `wall_s`, the
  `meta.json` fields `parse_corrected`, `evaluator_sha`, `parser_sha`, `code_commit` and the program hash, the
  number of `parse_changed` steps and the raw replies (for `<think>`). The per-arm fields are printed by
  `scripts/learned-feedback-eval/parser_precheck.py`, which prints these fields, counts of episodes, replies,
  seeds, tasks and unreadable files, the model tag, and no success or reward field; the job state and the log lines
  are read with `sacct` and `grep` for those lines. Success lines of the job logs, `aggregate.json` and `summary_*.tsv`
  files are not opened. An arm's step total falls with the number of episodes that end early, so these checks are
  blind to single episodes, not to the rough level of an arm; step totals were allowed in the same way in the other
  extensions.
- **Flag check.** After each job has started, once its server is ready and `meta.json` of its first episode exists,
  `parser_precheck.py` is run on its run root: `parse_corrected` must be true and `evaluator_sha`, `parser_sha` and
  `code_commit` must equal the two hashes of the table below and the commit that adds this file. An empty output is
  not a pass. A job that fails this check is cancelled and is not a run of this extension.
- **A fault of the code of this commit.** The evaluator of this commit was run once on the cluster with the
  simulator and a stand-in for the model server before this file was committed ("The code change"). If a job still
  fails the flag check or stops because of an error in the code of this commit, the fix is a new commit with new
  hashes and an amendment of this file made before any success count is read; the run roots written so far are
  moved to `<run root>_void` and are not read; the rule itself is not changed.
- **Hashes.** The sha256 and the modification time of `run_vllm_meta.py`, `action_parser.py`, `mw_env.py`, the two
  programs and the two job scripts in the cluster directory are recorded at submission and after the last job has
  started and passed its flag check (`submit_parser_jobs.sh hashes`), before the registered evaluator is put back,
  and are given in the results file. An arm in which any episode has an `evaluator_sha`, `parser_sha` or
  `code_commit` other than those recorded in this file and its commit, or that fails the replay of analysis step 1,
  is void; so is an arm that started after a change of `mw_env.py`, a program or a job script between the two
  records. This includes an arm completed by a resubmission that ran other files.
- **Order of reading.** Nothing that contains a success count is read before all four jobs have finished or
  2026-12-16 24:00 Taipei has passed (the checks above are the only exception). Then `--determinism-only` is run
  first and k is written down; then the full run. An arm not finished by then is reported as unfinished, and a model
  with fewer than two finished arms is not tested.
- **Void runs.** A run whose raw replies contain `<think>` or `</think>`, or whose server log lacks `enable_thinking`
  false among the default chat-template arguments, or whose server log names another vLLM version than the stored
  runs of the same model (0.34.0 for Gemma-4-E4B-it, `0.35.0rc1.dev290+gf8d351340` for Qwen4-35B-A3B-FP8), is void, as
  is an arm that is void under "Hashes". A void run is moved to `<run root>_void`, is not read, and is repeated
  once. If the repeat is void or not finished by the cut-off, the model is not tested.
- If the corpus check on the cluster does not reproduce the counts of the table above, or its flag-off check exits
  with status 1, no job is submitted.
- All results are reported whatever the outcome, with every job id, resubmission and void run.

## The code change

- `action_parser.py` (new): `_NUM`, `_LABEL` and `parse_action` moved out of `run_vllm_meta.py`; the corrected rule;
  `parse_changes`; `list_candidates` and `parse_corrected_step` (used only for counting).
- `run_vllm_meta.py`: the changes listed under "What is held fixed".
- `tests/test_action_parser.py`, `tests/test_run_vllm_meta_stub.py`, `check_parse_corpus.py`,
  `summarize_parser_sensitivity.py`, `parser_precheck.py`, `README.md` rows.
- Checks made on the local copies: the unit tests of the parser; an offline run of the evaluator loop with stand-ins
  for the simulator and the server, in both modes (`tests/test_run_vllm_meta_stub.py`: with the flag off the keys
  written are those of the registered version and the registered parse is executed; with the flag on the corrected
  parse is executed and the new fields are written); `check_parse_corpus.py` on the ten stored arms (above);
  `summarize_parser_sensitivity.py --selftest`; `python -m py_compile` on every file.
- Check made on the cluster without a GPU, before this file was committed: on 2026-12-12 18:11 UTC, on a compute node (gpu-8-vm, Python
  3.10.22), the registered evaluator of the working directory (`098bf0e319d6`) and the evaluator of this commit were
  each run with the simulator, the Gen-1 program at the facts level and a stand-in for the model server that returns
  eight scripted replies (reach and drawer-close, seed 201, eight steps). With the flag off the evaluator of this
  commit wrote the same files as the registered one, with the same keys and, apart from the time fields, the same
  values (`meta.json`, `steps.jsonl`, `summary.json`, `aggregate.json`). With `PARSE_CORRECTED=1` it printed the start
  line, wrote the three fields to `meta.json` and `parse_changed` to every step with a reply, executed the corrected
  parse in every step (replay without a mismatch) and held the hand on the three replies without a readable action.
  The unit tests of the parser and the offline test of the evaluator loop passed under the same Python.
- The rule was re-implemented from this text, twice, by reviewers who had not seen the code, and compared with
  `action_parser.py` on the 57,718 stored replies (with the stored token counts and with `cut` forced on and off)
  and on generated strings. The second comparison found no difference; the places where the text was not exact are
  fixed above.

Hashes (sha256, first 12) of the files of this commit, as committed (line ends LF; `git show <commit>:<path> |
sha256sum`); the copies on the cluster are checked against them before submission:

| File | Hash |
|---|---|
| `run_vllm_meta.py` (evaluator with the flag) | `72965e530af4` |
| `action_parser.py` | `26b04168ef41` |
| `summarize_parser_sensitivity.py` | `aa41c020cfec` |
| `check_parse_corpus.py` | `c0664e15aed9` |
| `parser_precheck.py` | `a9a717b7c624` |
| `summarize_gen2.py` (unchanged) | `02238a9749c8` |

Corpus check on the cluster: 2026-12-12 17:42 UTC, on a compute node without a GPU, `check_parse_corpus.py` of this
commit on the ten arms in `runs_fresh32/` and `runs_models32/` of the working directory: exit status 0, 0 differences
with the flag off in 57,718 replies, and every count equal to the table and the lines above.
