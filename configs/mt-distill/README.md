# Multi-task distillation baseline: configuration

Settings of the finished multi-task distillation baseline: one Qwen3-1.7B student fine-tuned on
demonstrations of a scripted expert, compared with the same Qwen3-1.7B without training on
LLF-Bench MetaWorld tasks. Results: [../../results/mt-distill/README.md](../../results/mt-distill/README.md).
Script: [../../scripts/mt-distill](../../scripts/mt-distill).

Every value below was read from the job records of the experiment (training summary, job status and
provenance files), from `sft_info.json`, from the operator notes, or from the code that ran. The job
records, `sft_info.json`, the demonstration statistics file, the cell run configs and the operator notes
are not in this repository, and neither is the "verified write-up" (an unpublished internal write-up of
the experiment); they are available from the author. The split file below is a byte-identical copy of
the original and is listed in the code manifest (see "Code manifest"). The code files themselves are not
copied (see "Files that are described but not copied"). Cluster paths, account names and device
identifiers are left out on purpose.

## Files here

| File | What it is |
|---|---|
| `mt_distill_split.json` | Byte-identical copy of the split file: the 8 training tasks, the 10 held-out tasks (5 near, 5 far), the stage-2 tasks, the make seeds, the number of instances per cell and the two episodes the report leaves out. sha256 `8830bc74a6b47037985170b71401d66e6bced036d2f40e450ae2c56c3804f0d2`. |

The training script, the data builder and the registered analysis script are not in this repository
(they need torch or modules of the experiment tree); see "Code manifest".

## Tasks, seeds and cells

| Role | Tasks | Make seed | Instances per task | Used for |
|---|---|---|---|---|
| train | reach, button-press-topdown, faucet-open, window-open, door-lock, plate-slide, coffee-push, basketball | 66100 + task index | 40 expert demonstrations each (plate-slide: 35 kept) | training data only |
| heldout (near) | push, faucet-close, window-close, door-unlock, button-press | 66200 + j (j = 0..4) | 30 | registered primary analysis |
| heldout (far) | pick-place, box-close, dial-turn, peg-unplug-side, drawer-close | 66200 + j (j = 5..9) | 30 | registered primary analysis |
| intask | the 8 training tasks | 66300 + task index | 10 | new instances of training tasks (descriptive) |
| stage2 | pick-place, push | 44040 | 50 | same instances as stage 2 of the G1 batch (descriptive) |
| dev | coffee-pull, hand-insert, plate-slide-back-side | 66400 + k | 20 | tuning tasks, not evaluated in this round |

Per-cell episode seeds are the first n reset seeds from the make seed that select n different instances of the
same task (the runner's `--distinct-tasks` rule). Held-out tasks were not used in training or model selection. The split file
states that the training and held-out tasks were chosen among tasks on which the scripted expert succeeded
in at least 49 of 50 instances in an earlier census, with no interface error.

Two intask episodes are left out of the analysis (plate-slide, seeds 66309 and 66315): their first
observation is identical, as a string, to the first observation of a training demonstration. No other
intask or held-out instance shared an instance or a first observation with training data (checked by the
data builder and by the verification).

## Training recipe (job 8310)

| Item | Value | Source |
|---|---|---|
| Base model | Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `sft_info.json` |
| Chat template | `enable_thinking` false; the prompt is rendered as the serving software renders it at evaluation time, with a generation prompt | `sft_info.json`, `sft.py` |
| Demonstrations | 320 episodes of the scripted expert (a hand-written program that reads simulator internals) on the 8 training tasks, 40 per task | `sft_expert_mt.jsonl.stats.json` |
| Removed before training | 5 episodes with a transcript identical to another one (all plate-slide), kept once: 315 conversations, 1,813 assistant turns. No episode was rejected by the format checks. Nothing was dropped for length (`dropped_too_long` 0, limit 4096 tokens) | stats file, `sft_info.json` |
| Reply format | one line `Action: [x, y, z, g]`, no reasoning text | `build_demo_sft.py`, verified write-up |
| Train / validation split | by instance (the instance sha256 is the grouping key; the sorted groups are shuffled with seed 0 and 10% of them go to validation), validation share 0.1, seed 0 (both `sft.py` defaults, not overridden by the Slurm script): 283 training and 32 validation conversations; 1,617 training and 196 validation examples (one example per assistant turn) | `sft_info.json` (counts), `sft.py` (share and seed) |
| Loss | cross-entropy on the target tokens (the reply and the end-of-turn text) only; 51,744 target tokens in the training set | `sft.py`, `sft_info.json` |
| Sequence length | median 595 tokens, maximum 1,681 | `sft_info.json` |
| Method | full fine-tuning, fp32 weights, bf16 autocast, gradient checkpointing | `sft.py` |
| Optimiser | AdamW, betas (0.9, 0.95), weight decay 0, gradient clipping at 1.0 | `sft.py` |
| Learning rate | 1e-5 peak, linear warm-up over 10 steps (5% of the steps) multiplied by a cosine decay to 0 over all 204 steps (highest logged value about 9.95e-6) | `sft.py`, `sft_info.json` log |
| Batch | batch size 4 examples, gradient accumulation 4 (16 examples per update) | `sft_info.json` |
| Epochs and steps | 2 epochs, 204 optimizer steps (102 per epoch) | `sft_info.json` |
| Validation loss | 1.8129 before training, 0.0267 after | `sft_info.json` |
| Final training loss | 5.107e-05 (the loss of the last batch, not an average) | `sft_info.json` |
| Time | 683 s of training in the script; 737 s for the whole job (status 0, ended 2026-12-05 21:51:32Z) | `sft_info.json`, `job-status.txt` |
| Seed | 0 (the `sft.py` default; the Slurm script passes no `--seed` or `--val-frac`, so the job ran with the defaults); one training run only | `sft.py`, Slurm script |
| Checkpoint identity | sha256 of `sft_info.json`: `5d29cdb214531b91572fb754637d06eb0c302988ec9c396b80864b9e15a23d01` (the evaluation job recorded it; recomputed from the local copy with the same value). `model.safetensors` is 3,441,185,608 bytes; its content hash was not computed (unverified) | job records |

The training job ran on a half-card slice of one GPU; the job record has the host and device (omitted here).
Python 3.10, MuJoCo 2.3.7, MetaWorld 2.0.0, NumPy 1.23.5, vLLM 0.34.0 (job provenance records).

## Evaluation settings (jobs 8311 student, 8312 untrained)

| Item | Value | Source |
|---|---|---|
| Condition | `none`: the plain LLF-Bench MetaWorld prompt, no hint and no feedback program | cell run configs |
| Prompt | one system prompt per task, identical for both arms (checked on all 480 pairs): it asks for at most two sentences of reasoning and then a final line `Action: [x, y, z, g]` | transcripts in the records |
| Decoding | temperature 0, at most 512 reply tokens, thinking disabled | summary files, job settings |
| Episode | at most 30 steps, the episode stops at the first success | summary files |
| Invalid reply | the format is retried once; if no usable `Action:` line is found, the step executes a random action (random fallback) | operator notes, registered report |
| Instances | the same episode seeds for both arms, `--distinct-tasks`; the 20 cells hold 480 episodes per arm | cell lists |
| Serving | vLLM 0.34.0, maximum model length 32768, GPU memory utilisation 0.85, at most 16 sequences, seed 0 (the last three from the server logs, read by the verification, not opened here) | job provenance, verified write-up |
| Parallelism | one runner at a time (PAR = 1); the two evaluation jobs ran one after the other on the same device | job provenance |
| Job 8311 (student) | ended 2026-12-05 22:45:03Z, 3,129 s elapsed, status 0, 20 of 20 cells accepted | job records |
| Job 8312 (untrained) | ended 2026-12-06 00:30:56Z, 6,352 s elapsed, status 0, 20 of 20 cells accepted | job records |

Elapsed seconds are the values in the job status files, counted from the start of the job script; the job
provenance start times (about 21:52:59Z and 22:45:08Z) are a few seconds later, so end time minus start time
does not equal the elapsed value exactly (differences of 4 to 6 s).

A cell is accepted when its summary says complete with no stop reason, its rows carry exactly the expected
episode seeds, and no row is an infrastructure error. All 40 cells were accepted, with no model-side error
episode and no infrastructure error row.

## Code manifest

The jobs refused to start when the code tree differed from its manifest. All three jobs ran the tree
whose manifest file has sha256

`b132b727ae6a0508c74c293036ee89cf27a7b2151572dbd879f808a2b2997c02`

(105 files). Four files of that tree matter for this repository. Only the split file is copied here; the three
code files are not (they are not standard-library only: `sft.py` needs torch and transformers, `build_demo_sft.py`
and `mt_distill_report.py` import modules of the experiment tree). Their sha256 lines were compared with the
copies that ran:

| File of the experiment tree | In this repository | sha256 (equal to the manifest line) |
|---|---|---|
| `sft.py`: supervised fine-tuning of the student (full fine-tuning, loss on reply tokens only) | no | `21d88c329a59f55750f757020c40da83f1ff6b32ee87dac9a0f3d237ce78ce00` |
| `build_demo_sft.py`: builds the training conversations from the demonstration shards, with the leakage checks | no | `149f989101d0ca032e586ba76b6a3926cfae6071579de1cd32d6567e7281cac1` |
| `mt_distill_report.py`: the registered analysis (inclusion rules, Wilson intervals, exact McNemar, task-level sign test, Newcombe-style interval) | no | `fdcdf55de61e5d512d7fdc4f9066d92de451e98a5a63ff0b24322564358a1d1c` |
| `mt_distill_split.json` | `configs/mt-distill/mt_distill_split.json` | `8830bc74a6b47037985170b71401d66e6bced036d2f40e450ae2c56c3804f0d2` |

`../../scripts/mt-distill/summarize.py` re-implements the statistics and inclusion rules of
`mt_distill_report.py` with the standard library only and compares its output with the numbers that the
registered report printed.

## Files that are described but not copied

The Slurm scripts (`mt_distill_train.sbatch`, `mt_distill_eval.sbatch`) and the shell helper contain
cluster account names and home-directory paths, so they are not copied. What they set:

- Training job: one GPU, 8 CPUs, 64 GB host memory, 1.5 h limit; builds the training file from the
  verified demonstration shards with `build_demo_sft.py` (`--eval-roles heldout dev`, so no
  training instance or first observation may appear in a held-out or dev shard), checks that 315
  conversations were kept, then runs `sft.py` with its defaults (listed above) and the template argument
  `{"enable_thinking": false}`. It fails when `dropped_too_long` is above 0.
- Evaluation job: one GPU, 8 CPUs, 48 GB host memory, 4 h limit; starts the vLLM server for the arm, then
  runs one cell after another (`--condition none --temperature 0 --max-tokens 512 --agent llm
  --distinct-tasks`, make seed and episode count from the split file), checks every cell for acceptance,
  and compares the stage-2 first observations with the stage-2 records of the G1 batch.

The demonstrations (29 shards of scripted-expert episodes, 2,609,662 bytes) are not in this repository.
