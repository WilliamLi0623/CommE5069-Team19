# Three follow-up experiments: the text for a trained student, a model as the teacher, one program per model

Written on 2026-12-14 UTC, before any job below is submitted. The commit that adds this file is the `CODE_COMMIT`
recorded in every new episode. Results will go into `FOLLOWUPS-RESULTS.md` in this folder. The three experiments are
read separately; none of them changes a program, a checkpoint or a result that exists today.

## Questions

All three use the 27 tasks of [`EXTENSION-NEWTASKS.md`](EXTENSION-NEWTASKS.md) ("the 27 tasks") and the two small
models, `Gemma-4-E4B-it` and `Qwen3.5-9B`. Each model is read on its own; models are never pooled.

- **F-A, the text for a trained student.** [`DISTILL-MATCHED-RESULTS.md`](DISTILL-MATCHED-RESULTS.md) compared the
  feedback text and training as alternatives: the students trained on the program's demonstrations ran without any
  text. Does such a student solve a different number of episodes when the Gen-1 facts text is added to every turn?
- **F-B, a model as the teacher.** Those students learned from demonstrations that `feedback_mw.py` produced by
  following its own suggested action. How do students do that are trained, in the same way and on the same
  (task, layout) pairs, on the successful episodes of the strongest in-context configuration we have,
  `Qwen3.8-27B-FP8` reading the Gen-1 facts text? Two comparisons: against the program-taught student (B1) and
  against the untrained model (B2).
- **F-C, one program per model.** On the 27 tasks, Gen-3 against Gen-1 went in different directions for different
  plan families and models ([`GEN3-NEWTASKS-RESULTS.md`](GEN3-NEWTASKS-RESULTS.md)). Gen-4 is a per-model choice
  between the two programs, made per plan family from those results. Does Gen-4 solve more episodes than Gen-1 on
  layout indices that were not used for the choice (with the start-state exceptions noted below)?

## What was known when this was written

- Stored results on the 27 tasks and the 20 bed layouts (seeds 401, 403-421; successes of 540):

  | Arm | Gemma-4-E4B-it | Qwen3.5-9B | Source |
  |---|---:|---:|---|
  | untrained, no text | 145 | 146 | `runs_distill_matched/*-none-stay27` |
  | untrained, Gen-1 facts | 165 | 235 | `runs_newtasks/*-gen1` |
  | untrained, Gen-3 facts | 163 | 267 | `runs_newtasks/*-gen3` |
  | program-taught student (32 tasks), no text | 399 | 433 | `runs_distill_matched/*-m32-stay27` |

  `Qwen3.8-27B-FP8` with the Gen-1 facts text solved 350 of 540 (`runs_newtasks/qwen3.8-27b-gen1`).
- No episode of F-A, F-B or F-C exists. A trained student has never been run with a feedback text, and the 27B model
  has never been run on the training pairs or on the Original 8 tasks.
- **How Gen-4 was chosen (F-C).** From `gen3_newtasks_per_task.csv`, on the 17 tasks whose plan has a position
  stage, Gen-3 minus Gen-1 successes on the 20 bed layouts, summed per plan family:

  | Plan family (tasks) | Gemma-4-E4B-it | Qwen3.5-9B |
  |---|---:|---:|
  | push (plate-slide, plate-slide-side, coffee-push) | 10 -> 7 of 60 (-3) | 20 -> 31 of 60 (+11) |
  | press (button-press, button-press-topdown-wall, button-press-wall, coffee-button, handle-press, handle-press-side) | 37 -> 54 of 120 (+17) | 73 -> 83 of 120 (+10) |
  | linear (window-open, window-close, handle-pull, handle-pull-side) | 36 -> 24 of 80 (-12) | 16 -> 43 of 80 (+27) |
  | rotate (door-close, door-lock, faucet-open, faucet-close) | 13 -> 9 of 80 (-4) | 41 -> 25 of 80 (-16) |

  Rule: a family takes Gen-3's position line for a model when its sum is above zero, and Gen-1's otherwise. This
  gives `{press}` for Gemma-4-E4B-it and `{push, press, linear}` for Qwen3.5-9B. On the other 10 tasks the two
  programs write the same text. On the bed layouts the chosen programs would have 182 (Gemma, Gen-1: 165) and 283
  (Qwen, Gen-1: 235) successes of 540. These two numbers are not evidence: the choice was made on the same episodes.
  The rule was applied once; no other rule or family grouping was tried.
- The 20 new-layout seeds of F-C (1, 2, 6, 8, 9, 11, 12, 14, 16, 18, 19, 20, 21, 25, 26, 28, 29, 30, 31, 32) are
  the first 20 of `fresh_seeds(BED_SEEDS, 1)`: 20 different layout indices, none of them a bed layout index (6 of the
  20 overlap `DEV_SEEDS` 101-130 layout indices used on the earlier 8-9 tasks). Seeds 1-100 were the planner's
  benchmark seeds without an LLM, so these layout indices are new to the choice of Gen-4 and to every LLM result on
  the 27 tasks, except for start-observation collisions: `plate-slide-side` has 1 constant start state across all 50
  seeds (so all 20 episodes repeat the bed start state), `window-close` has 3 start-observation collisions with
  `BED_SEEDS` plus 1 duplicate within `FRESH_SEEDS`, and `plate-slide` has 1 duplicate within `FRESH_SEEDS`. The same
  seeds are training seeds of the program-taught students; F-C uses no student.

## What is held fixed

- **Evaluator and server:** `run_vllm_meta.py` (`098bf0e319d6`), `run_vllm_eval.sbatch` (`ba2e4daae4c8`), vLLM
  `0.34.0`, `enable_thinking = False`, `temperature = 0`, `max_tokens = 256`, `max_steps = 30`, the whole history,
  the registered action parser, an invalid reply holds the hand in place. `mw_env.py` `f7477fd3bf02`; planner and
  knowledge tree `248deefa5ea5`.
- **F-A.** Checkpoints `ckpt/gemma-4-e4b-matched32-lora` and `ckpt/qwen3.5-9b-matched32-lora`, unchanged. New arm:
  `eval_style = multiturn_sft`, level `facts`, program `feedback_mw_gen1.py` (`5356fb6a3d51`). In this style the
  system message is the environment's instruction plus the format hint, as in training, and each user turn is
  `Feedback: <text>` followed by `Observation: <observation>` on the next line; the program's own task instruction is
  not shown. Compared arm: the stored runs of the same checkpoints without text (`multiturn_sft`, level `none`).
  The only difference between the arms is the `Feedback:` part of the user turns. The students never saw such a
  part in training.
- **F-B.** Teacher: `Qwen3.8-27B-FP8`, `eval_style = team`, level `facts`, `feedback_mw_gen1.py`, the configuration
  of the stored 350 of 540. It is run on the 640 (task, seed) pairs of `sft_matched/sft_matched_32tasks.jsonl`
  (`bb458a8de268`: 24 of the 27 tasks and the Original 8 tasks, 20 seeds each, no bed layout on the 24 STAY tasks, no
  development layout on the Original 8 tasks, and no start observation of an evaluated episode). `build_teacher_sft.py`
  keeps an episode when it ended in success and holds no invalid reply, and writes it in the format of that file: system = environment instruction + format hint, user
  = `Observation: <observation>`, assistant = `Action: [x, y, z, g]` with the executed action at three decimals.
  Nothing of the teacher's prompt, of the feedback text or of the teacher's reply enters the dataset. Training:
  `run_lora_train.sbatch` (`2deed15c9861`), `distill_lora.py` (`6df90c22f550`), the hyperparameters of the
  program-taught students (`r = 16`, `alpha = 32`, 2 epochs, `lr = 1e-4`, batch 1, accumulation 16,
  `max_len = 4096`, validation split by start observation). Evaluation of the new students: as the stored
  program-taught students (`multiturn_sft`, level `none`, the 27 tasks, the 20 bed layouts).
- **F-C.** `feedback_mw_gen4_e4b.py` (`8d003cfdb967`, families `{press}`) and `feedback_mw_gen4_q9b.py` (`eed2e580d5c6`,
  families `{push, press, linear}`). Each file calls `feedback_mw_gen3.py` (`3450d61bfd17`) for a task whose plan
  family is in its list and `feedback_mw_gen1.py` otherwise, and refuses to load on other versions of the two
  files. No text was written or changed. Both arms of a model are new runs on the same node: `eval_style = team`,
  level `facts`, the 27 tasks, the 20 new-layout seeds. Text differs from Gen-1 on 6 tasks (Gemma) and 13 tasks
  (Qwen).

## Jobs

Approved on 2026-12-14: at most 20 GPU-hours, nodes `gpu-1-vm` and `gpu-8-vm` only. The time limits below add up to
19.83 hours (1190 minutes), so the approved total cannot be exceeded. A job that reaches its limit is not run again
without a new approval.

| Job | Slurm name | Node | What | Run root or output | Episodes | Est. GPUh | Limit |
|---|---|---|---|---|---:|---:|---:|
| `T1` | `tlf-fu-t27-stay` | `gpu-1-vm` | teacher, 24 tasks x 24 seeds | `runs_followups/teacher27b-stay24` | 576 | 1.85 | 2:10 |
| `T2` | `tlf-fu-t27-orig` | `gpu-1-vm` | teacher, Original 8 x 22 seeds | `runs_followups/teacher27b-orig8` | 176 | 0.75 | 0:55 |
| `B` | `tlf-fu-build` | CPU | dataset + tokenizer check | `sft_teacher27b/sft_teacher27b_32tasks.jsonl` | - | 0 | 0:30 |
| `D1` | `tlf-fu-sft-e4b` | `gpu-1-vm` | train Gemma-4-E4B-it | `ckpt/gemma-4-e4b-teacher27b-lora` | - | 0.9 | 1:20 |
| `D2` | `tlf-fu-sft-q9b` | `gpu-1-vm` | train Qwen3.5-9B | `ckpt/qwen3.5-9b-teacher27b-lora` | - | 1.65 | 2:30 |
| `G1` | `tlf-fu-c-e4b-g1` | `gpu-1-vm` | F-C Gemma, Gen-1 | `runs_followups/gemma-4-e4b-gen1-fresh` | 540 | 1.26 | 1:30 |
| `G4` | `tlf-fu-c-e4b-g4` | `gpu-1-vm` | F-C Gemma, Gen-4 | `runs_followups/gemma-4-e4b-gen4-fresh` | 540 | 1.26 | 1:30 |
| `A1` | `tlf-fu-a-e4b` | `gpu-8-vm` | F-A Gemma student + text | `runs_followups/gemma-4-e4b-m32-gen1facts` | 540 | 1.0 | 1:30 |
| `A2` | `tlf-fu-a-q9b` | `gpu-8-vm` | F-A Qwen student + text | `runs_followups/qwen3.5-9b-m32-gen1facts` | 540 | 1.1 | 1:55 |
| `Q1` | `tlf-fu-c-q9b-g1` | `gpu-8-vm` | F-C Qwen, Gen-1 | `runs_followups/qwen3.5-9b-gen1-fresh` | 540 | 1.33 | 1:35 |
| `Q4` | `tlf-fu-c-q9b-g4` | `gpu-8-vm` | F-C Qwen, Gen-4 | `runs_followups/qwen3.5-9b-gen4-fresh` | 540 | 1.25 | 1:35 |
| `E1` | `tlf-fu-b-e4b` | `gpu-8-vm` | F-B Gemma 27B-taught student | `runs_followups/gemma-4-e4b-t27b-stay27` | 540 | 1.0 | 1:25 |
| `E2` | `tlf-fu-b-q9b` | `gpu-8-vm` | F-B Qwen 27B-taught student | `runs_followups/qwen3.5-9b-t27b-stay27` | 540 | 1.2 | 1:55 |

Estimated use: about 14.6 GPU-hours. Order on `gpu-1-vm`: `T1`, `T2`, (`B`), `D1`, `D2`, `G1`, `G4`; on `gpu-8-vm`:
`A1`, `A2`, `Q1`, `Q4`, `E1`, `E2`. `T2` starts only if `T1` succeeded, `B` only if both did, `D1` and `D2` only if
`B` did, `E1` only if `D1` did and `E2` only if `D2` did; a job whose condition cannot be met is cancelled. The
other links only fix the order. The teacher jobs use one seed list for all their tasks (the evaluator takes one
list per job): the union of the training seeds, 24 seeds for the 24 tasks and 22 for the Original 8. The 112
episodes outside the 640 pairs are not used.

`B` stops, and the training jobs are then not run, if the teacher solved fewer than 100 of the 640 pairs without an
invalid reply, if any pair has no finished episode or does not carry this commit, the Gen-1 program hash and the
`team` style, or if the dataset would cost more than 1.2 times the training of the program-taught students
(characters read by the trainer, one example per assistant turn; at 1.2 times the training of `Qwen3.5-9B` still
fits its time limit). `B` prints how many pairs the teacher solved per task. These are outcomes on training pairs,
not on an evaluated episode.

## Tests, multiplicity and reading rules

For a pair of arms, per model: `T1` is the exact two-sided sign-flip test over the 27 per-task differences in
successes, `T2` the same test over the 20 per-layout differences, `T3` the exact two-sided McNemar test over the 540
paired episodes. Holm's adjustment is taken over the two models, separately for each comparison and for `T1` and `T2`
(`T3` stays raw). These are the definitions of `summarize_distill_matched.py`; `summarize_followups.py` will import
them.

- **F-A, F-B1 and F-B2** (27 tasks, 20 bed layouts): the reading rule of `DISTILL-MATCHED.md`, unchanged. Fewer than
  6 tasks with a difference: no reading (floor rule). More than 5% invalid replies in an arm: no reading. All three
  raw p-values at or above 0.05: "no difference shown". `T1` and `T2` below 0.05 raw and after Holm, `T3` below
  0.05, and the three differences of the same sign: "established", with the direction. Otherwise: "not
  established". For F-B the 24 tasks with training pairs in `sft_matched_32tasks.jsonl` (noting that any task where
  the 27B teacher solves 0 pairs has 0 training demonstrations) and the 3 constant-start tasks that have no training
  pair are also listed separately, without a test. Note that B2 compares the new `multiturn_sft` students against the
  stored untrained `eval_style = team` baseline (`runs_distill_matched/*-none-stay27`).
- **F-C** (27 tasks, 20 new layouts): the two programs differ on 6 or 13 tasks only, so a test over tasks has almost
  no room for Gemma. The reading uses `T2` and `T3` in this fixed precedence: (1) fewer than 6 layouts with a
  difference: no reading; (2) more than 5% invalid replies in an arm: no reading; (3) on the tasks where the two
  programs write the same text for the model (21 for Gemma, 14 for Qwen), if more than 2% of these paired episodes
  end with differing binary success (or if any same-text pair shows a prompt-first difference), the runs are not
  repeatable and that model gets no reading for F-C; (4) both raw p-values at or above 0.05: "no difference shown";
  (5) `T2` below 0.05 raw and after Holm, `T3` below 0.05 and both differences of the same sign: "established";
  otherwise "not established". The `m = 2` Holm family fixed in Step 3 is retained even if one model receives no
  reading in Step 4. `T1` is listed without a reading.
- Described without a test: the new students against the stored 27B Gen-1 arm on the 27 tasks and 20 bed layouts (350
  of 540) and against the untrained model with the Gen-1 text; F-C per plan family and excluding `plate-slide-side`
  (and excluding the 3 constant-start tasks); tokens and wall time of every new arm; the teacher's solved pairs per
  task, the size of the dataset, examples dropped for length and the validation loss before and after training.
- The stored arms of F-A and F-B are not run again. They ran on `gpu-8-vm` with the same files and server version as
  the new arms. Episodes of the 27 tasks have not been repeated in the student style before, so equality of a
  repeated run is assumed for these two comparisons, not shown.

## Order of reading and stop rules

1. While jobs run, only the Slurm state, the logs, the number of `summary.json` files, the identity fields of
   `meta.json` and the training loss are looked at, plus the output of `B`. No success flag of an evaluated episode
   is read.
2. `summarize_followups.py` and its tests are written and committed while the jobs run, before step 3. An
   independent recomputation script is written before step 4.
3. Check without success counts: every job `COMPLETED 0:0` on its node; vLLM `0.34.0`; `enable_thinking: False`;
   no `<think>` in a reply; every expected (task, seed) episode finished normally, once; this commit, the registered
   program hash (`feedback_program_sha` for `facts` arms and `null` for `none` arms), style and level in every new
   `meta.json`; for the trainings the validation loss lower after than before, and the number of dropped examples.
   The result is committed as Part 1 of `FOLLOWUPS-RESULTS.md` together with the list of comparisons and models that
   can be read. A comparison of a model whose arm is incomplete is not read; if one model of a comparison is
   missing, the other is read with its raw p-values and the Holm column is the raw value.
4. `summarize_followups.py` is run once with that list.
5. The independent recomputation must agree with every number before Part 2 is written.

## What will not be claimed

- F-A is about these two checkpoints (one training run each) and the Gen-1 facts text given at test time only. It
  does not say what a student trained with the text in its turns would do.
- F-B compares teachers as they are: the program solved all 640 pairs and the model will solve fewer, so the two
  datasets differ in size as well as in behaviour, and the sizes are stated next to the result. The teacher read
  the program's text while it acted, so its demonstrations are not independent of the program. One teacher model,
  one training run per student.
- F-C tests a choice on new layout indices of the same 27 tasks, not on new tasks, and only for the two models the
  choice was made for, and does not require consistency across tasks (`T1` is descriptive only). The in-sample
  numbers above are not a result. Nothing is said about the two larger models.
- No program is changed on the basis of these results.

## Files

| File | sha256 (first 12) |
|---|---|
| `feedback_mw_gen4_e4b.py` | `8d003cfdb967` |
| `feedback_mw_gen4_q9b.py` | `eed2e580d5c6` |
| `feedback_mw_gen1.py` | `5356fb6a3d51` |
| `feedback_mw_gen3.py` | `3450d61bfd17` |
| `build_teacher_sft.py` | `7d0a0aad715d` |
| `tests/test_build_teacher_sft.py` | `ad9ab3d8fc06` |
| `followups_build.sbatch` | `839a34ead9df` |
| `followups_replay_check.py` | `233d02ae286d` |
| `run_vllm_meta.py` (cluster copy, file of commit `6909491`) | `098bf0e319d6` |
| `run_vllm_eval.sbatch` | `ba2e4daae4c8` |
| `run_lora_train.sbatch` | `2deed15c9861` |
| `distill_lora.py` | `6df90c22f550` |
| `sft_matched_32tasks.jsonl` | `bb458a8de268` |
| `fresh_layout_seeds.py` | `79f4e4216518` |
| `ckpt/gemma-4-e4b-matched32-lora/sft_info.json` | `cd013c1d77ac` |
| `ckpt/qwen3.5-9b-matched32-lora/sft_info.json` | `2277c928c9b2` |

No-GPU checks run before submission (Slurm job, node and date are recorded in the submission notes): each Gen-4
file reproduces Gen-3's text on its families and Gen-1's text elsewhere on every step of the stored Gen-1 and Gen-3
records of both models; the planner under each Gen-4 file solves the same bed episodes as before; the converter's
tests pass and its output on stored 27B records is rendered by both tokenizers; the evaluator, with a stand-in
server, shows the model the turns described above in each new configuration.
