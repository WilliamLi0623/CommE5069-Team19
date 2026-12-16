# Learned-Feedback Evaluation & LoRA Distillation Scripts

Headless Slurm + `vllm` evaluation runner and LoRA supervised fine-tuning (SFT) scripts used to evaluate `feedback_mw.py` (from `waitingweng/initial` under `scripts/learned-feedback/`), its Gen-1 and Gen-2 variants in this folder, and matched-size scripted-expert distillation baselines on MetaWorld tasks.

## Files

| File | Purpose |
|---|---|
| `run_vllm_meta.py` | Headless `vllm` OpenAI-compatible evaluator for MetaWorld across `none`, `original`, `facts`, `direction`, and `action` feedback levels (`--eval_style team` or `multiturn_sft`, `--seed_start 101`, `--n_runs 30`, `--max_steps 30`). `--seeds 201,202,...` runs an explicit seed list instead of a range, `--feedback_program` selects the program file, and `--code_commit` is recorded in `meta.json`. `--parse_corrected` (default on when the environment variable `PARSE_CORRECTED` is `1`) reads replies with the corrected parser of `action_parser.py`, prints one line with the hashes of the two files at start, adds `parse_corrected`, `evaluator_sha` and `parser_sha` to `meta.json` and `parse_changed` to every step record with a reply; without it the files are the same as before. It imports `action_parser.py`, which must sit next to it. |
| `run_vllm_eval.sbatch` | Slurm batch script starting `vllm serve` (`--max-model-len 32768`, `--gpu-memory-utilization 0.88`, `--seed 0`) and running `run_vllm_meta.py` with `TEMPLATE_KWARGS` (e.g. `{"enable_thinking":false}`). Optional: `FEEDBACK_PROGRAM` (default `feedback_mw.py`), `SEEDS` (`+`-joined list, overrides `SEED_START` and `N_RUNS`; default seeds 101-130) and `CODE_COMMIT`. A reused `RUNS_ROOT` must keep the same seeds: a finished episode that holds a different seed stops the run. |
| `distill_lora.py` | BF16 LoRA SFT script (`peft` `r=16`, `alpha=32`) for `Qwen3.5` and `Gemma-4` checkpoints on multi-turn scripted-expert trajectories, saving merged BF16 weights + `sft_info.json`. Supports `--render-only` and `--smoke` checks. |
| `run_lora_train.sbatch` | Slurm batch wrapper invoking `distill_lora.py` with `enable_thinking=false` and `sft_expert_mt.jsonl`. |
| `summarize_runs.py` | Aggregates per-task Oracle results (`mw_results/bench_all_seeds101-130.txt`, `runs/oracle/bench_orig8_seeds101-130.txt`) and `runs/<model>/<level>/<env>/aggregate.json` into Original 8 and Cleaned 8 Markdown tables. |
| `analyze_failures.py` | Read-only trajectory diagnostic over `runs/<model>/{original,facts}/<env>/run_*/steps.jsonl` exporting `original_leakage.csv` and `facts_failure_modes.csv`. |
| `make_figures.py` | Generates `generalization_split.csv`, `pareto_cost.csv`, and the SVG plots under `results/learned-feedback-eval/figures/`. |
| `feedback_mw_gen1.py` | Gen-1 feedback program: `feedback_mw.py` with four changes to the feedback text (signed per-axis gaps, contact-point format, low-z clearance note, repeated-action note). Planner and knowledge files unchanged. |
| `feedback_mw_gen2a.py`, `feedback_mw_gen2b.py` | Gen-2 candidates: Gen-1 with the sign direction of the signed gaps reversed, on the approach line only (`gen2a`) or on every signed state line (`gen2b`). Run on seeds 101-130 only. |
| `feedback_mw_gen3.py` | Gen-3: Gen-1 with the state line of the position stage written from the hand's side (the position line of `gen2b`); every other line is Gen-1's. Registered in `results/learned-feedback-eval/gen2/GEN3-GATE.md`. |
| `fresh_layout_seeds.py` | Lists one seed per start layout that seeds 101-130 never select (32 seeds from 201); the last output line is the `+`-joined list for `SEEDS`. |
| `replay_feedback.py` | Replays recorded episodes through a reference and a candidate program, without an LLM or the simulator, and checks that the candidate changes only the signed state lines, on the stages named by `--expect` (`all`, `approach`, `position`, `none`). |
| `summarize_gen2.py` | Tables, candidate choice and tests of `results/learned-feedback-eval/gen2/PROTOCOL.md`, from `summary.json` and `meta.json`. |
| `summarize_gen3_gate.py` | Development-seed scores of Gen-3 and the gate of `GEN3-GATE.md` (layout scores, raw-count version), with a comparison of every Gen-3 episode with the stored Gen-1 episode on the same seed (first difference in the prompt or in the reply). Needs `--expect-commit`. Makes no gate (exit 1) when a run is incomplete, records another program hash or commit, lacks a readable `steps.jsonl`, or when a task whose text is Gen-1's differs first in the prompt. `--references-only` checks the stored Gen-0 and Gen-1 values and opens no Gen-3 run. Imports from `summarize_gen2.py`. |
| `tests/test_summarize_gen3_gate.py` | Tests of `summarize_gen3_gate.py` on made-up run trees, runnable with pytest or as `python tests/test_summarize_gen3_gate.py`. |
| `run_vllm_eval_ext.sbatch` | Copy of `run_vllm_eval.sbatch` with two more optional variables: `VLLM_ENV` (conda environment of the model server, default `vllm`) and `VLLM_SERVE_ARGS` (extra `vllm serve` arguments, default none). With neither set it builds the same commands. Used for a model that needs another vLLM version (`results/learned-feedback-eval/gen2/EXTENSION-MODELS.md`, Amendment 2). |
| `summarize_models.py` | Tables and tests of `results/learned-feedback-eval/gen2/EXTENSION-MODELS.md` (Gen-0 against Gen-1 on the fresh-layout seeds for added models); imports the tests of `summarize_gen2.py`. `--check <stored runs>` must reproduce the published values first. |
| `action_parser.py` | `parse_action(text, corrected=False, cut=False)`: the registered action parser (moved out of `run_vllm_meta.py` unchanged) and, with `corrected=True`, the rule of `results/learned-feedback-eval/gen2/EXTENSION-PARSER.md` (`cut`: the reply reached the token limit); `parse_changes(text, cut)` returns the registered parse, the corrected parse and the step that makes them differ. Standard library only. |
| `tests/test_action_parser.py` | Tests of `action_parser.py`, runnable with pytest or as `python tests/test_action_parser.py`. |
| `tests/test_run_vllm_meta_stub.py` | Offline run of the episode loop of `run_vllm_meta.py` with stand-ins for the simulator and the server, with the flag off (keys and actions of the registered version) and on. Runnable with pytest or as `python tests/test_run_vllm_meta_stub.py`. |
| `check_parse_corpus.py` | Over stored run roots (`<root>/facts/<task>/run_XX/steps.jsonl`): checks that the registered parser reproduces every stored action (exit 1 if not) and counts, per arm, the replies the corrected parser reads differently, by rule, and the replies at the token limit. `--list` prints them. Reads no success field. |
| `parser_precheck.py` | The checks of a parser re-run root that `EXTENSION-PARSER.md` allows before the results are read: finished-normally, invalid-reply, step and wall-time totals, the `meta.json` fields `parse_corrected`, `evaluator_sha`, `parser_sha`, `code_commit`, the program hash, the number of `parse_changed` steps and of replies with a think tag. Prints no success count. |
| `summarize_parser_sensitivity.py` | Analysis of `EXTENSION-PARSER.md`: completeness with a replay of the corrected parse, determinism check, changed episodes, Gen-1 against Gen-0 under the corrected parser, re-run against stored arms. Needs `--expect-evaluator`, `--expect-parser` and `--expect-commit`. `--determinism-only` runs steps 1 and 2 only and prints nothing that depends on a success field; `--selftest` needs no re-run. Imports from `summarize_gen2.py`. |
| `newtasks_bed.py` | The test bed of `results/learned-feedback-eval/gen2/EXTENSION-NEWTASKS.md`: 28 Meta-World tasks grouped by plan, seeds 401 and 403-421 (one per layout), the model tags. `python newtasks_bed.py` prints the tasks and the seeds `+`-joined, then the layout of every seed and whether it is a development, fresh or other layout; `--verify-bench <file>` re-derives the task list from `bench_all_seeds101-130.txt`. |
| `newtasks_readiness.py`, `newtasks_readiness.sbatch` | No-GPU, no-LLM readiness check on the cluster: for both programs and every bed task the planner follows its own suggested action on the 20 bed seeds (`bench_programs.run`), the three levels are rendered at every step and the invariants of `check_levels.py` are checked. Prints the tasks that stay and those that are removed, with reasons; exit code 1 on an error it cannot classify. Needs the files of `scripts/learned-feedback/` at commit `f3e39d1` next to it. |
| `summarize_newtasks.py` | Tables and tests T1 (task level), T2 (layout level) and T3 (McNemar) of `EXTENSION-NEWTASKS.md`, Holm over the models, the floor rule, tables by plan group and reply counts. `--models` has no default; `--tasks` names the bed after the readiness check; `--selftest <stored runs_fresh32>` checks the routines without a cluster. Imports from `summarize_gen2.py` and `summarize_models.py`. |
| `summarize_gen3_newtasks.py` | Analysis of `results/learned-feedback-eval/gen2/GEN3-NEWTASKS.md`: Gen-3 against stored Gen-1 (and descriptively against Gen-0) across the 27 STAY tasks, with same-text defect check on the 10 hold/reach/grasp/insert tasks (`exit 1` if prompt differs first), T1/T2/T3 + Holm, and `17` position vs. `10` same-text subtotals. Needs `--expect-commit` unless `--references-only`. |
| `tests/test_summarize_gen3_newtasks.py` | Tests of `summarize_gen3_newtasks.py` on synthetic run trees, runnable with pytest or as `python tests/test_summarize_gen3_newtasks.py`. |
| `summarize_newtasks_larger.py` | Analysis of `results/learned-feedback-eval/gen2/NEWTASKS-LARGER-MODELS.md`: Gen-0, Gen-1, and Gen-3 across the 27 STAY tasks on `Qwen3.8-27B-FP8` and `Qwen4-35B-A3B-FP8`, testing Q1 (`Gen-1 vs. Gen-0`) and Q2 (`Gen-3 vs. Gen-1`) with Holm control, checking `code_commit` across all 3 arms and recording same-text `reply_first` variation. |
| `tests/test_summarize_newtasks_larger.py` | Tests of `summarize_newtasks_larger.py` on synthetic run trees, runnable with pytest or as `python tests/test_summarize_newtasks_larger.py`. |
| `synthesize_27tasks_4models.py` | Generates the unified 4-model 27-task synthesis CSV tables (`tables/four_models_27tasks_*.csv`) and SVG figures (`figures/four_models_*.svg`) from committed `gen2/` artifacts with built-in assertion checks. |
| `collect_matched_sft.py` | Collects `sft_matched_32tasks.jsonl` using `feedback_mw.py` self-play Oracle trajectories across 32 tasks (`8` ORIG8 + `24` STAY27, excluding 3 constant-start tasks) on disjoint layouts with strict `eval_overlap == 0` checks. |
| `summarize_qwen4_replicates.py` | 3-replicate analysis of `Qwen4-35B-A3B-FP8` across `Gen-0`, `Gen-1`, and `Gen-3` on the 27 STAY tasks (`results/learned-feedback-eval/gen2/QWEN4-REPLICATES.md`), including within-arm vs. cross-arm same-text determinism tests. |
| `tests/test_summarize_qwen4_replicates.py` | Synthetic run-tree unit tests for `summarize_qwen4_replicates.py`. |
| `summarize_distill_matched.py` | Matched-coverage 32-task LoRA SFT evaluation against unmatched 8-task SFT, base `none`, and stored `facts` arms (`results/learned-feedback-eval/gen2/DISTILL-MATCHED.md`). |
| `tests/test_summarize_distill_matched.py` | Synthetic run-tree unit tests for `summarize_distill_matched.py`. |
| `run_open_vs_closed_ablation.py` | 50-task CPU ablation (`20` `BED_SEEDS` / task, clean & noisy) comparing $t=0$ open-loop geometric step-slicing (`OL_Direct`) and $t=0$ 30-step surrogate rollout (`OL_InternalSim`) against closed-loop history-stripped (`CL_NoRecovery`) and full closed-loop `feedback_mw.py` (`CL_Full`). |
| `generate_oneshot_scripts.py`, `eval_oneshot_scripts.py`, `oneshot_policies_all50/` | Blind one-shot `Claude Opus 5.5` Python controller synthesis (`OneShot_Universal` + 50 `OneShot_PerTask` modules from non-eval `seed=1` `t=0` specs) and 50-task clean/noisy CPU evaluator (`results/learned-feedback-eval/gen2/PROF-ABLATIONS-RESULTS.md`). |
| `tests/test_prof_ablations.py` | Offline unit tests executing all 51 one-shot Python policy modules on all 50 `seed=1` observations and verifying the committed 50-task ablation tables. |

## Prerequisites

- `watgpu` cluster environment with `vllm` and `llf` conda environments, offline HuggingFace cache (`HF_HUB_OFFLINE=1`), and `MUJOCO_GL=egl`.
- `feedback_mw.py`, `mw_env.py`, `mw_feedback/`, `knowledge_mw/`, and `mw_results/bench_all_seeds101-130.txt` from `waitingweng/initial` (`scripts/learned-feedback/`) present in the working directory when running. The Gen-1 and Gen-2 program files from this folder go in the same working directory when `FEEDBACK_PROGRAM` names them.
- Scripted-expert multi-turn SFT dataset (`sft_expert_mt.jsonl`) for `distill_lora.py` / `run_lora_train.sbatch`.

## Example Usage (watgpu Slurm)

Note: the `.sbatch` scripts reference the cluster scratch root `/u701/x366li/llf/team-learned-feedback` and `/u701/x366li/llf/mt-distill/sft/sft_expert_mt.jsonl`.

```bash
# Evaluate feedback levels on Original 8 tasks (thinking disabled)
sbatch --job-name=tlf-qwen35-orig --export=ALL,\
MODEL_ID="Qwen/Qwen3.5-9B",MODEL_TAG="qwen3.5-9b",\
RUNS_ROOT="/u701/x366li/llf/team-learned-feedback/runs/qwen3.5-9b",\
TASKS="reach+hand-insert+assembly+push+button-press-topdown+drawer-open+door-open+stick-push",\
LEVELS="action+direction+facts",\
TEMPLATE_KWARGS='{"enable_thinking":false}' \
run_vllm_eval.sbatch

# Train and merge LoRA SFT checkpoint (204 steps / 2 epochs)
sbatch --job-name=tlf-gemma4-sft --export=ALL,\
MODEL_ID="google/gemma-4-E4B-it",\
OUT_DIR="/u701/x366li/llf/team-learned-feedback/ckpt/gemma-4-e4b-mt-lora" \
run_lora_train.sbatch

# Evaluate distilled checkpoint under condition 'none'
sbatch --job-name=tlf-gemma4-distill-eval --export=ALL,\
MODEL_ID="/u701/x366li/llf/team-learned-feedback/ckpt/gemma-4-e4b-mt-lora",\
MODEL_TAG="gemma-4-e4b-distill",\
EVAL_STYLE="multiturn_sft",\
RUNS_ROOT="/u701/x366li/llf/team-learned-feedback/runs/gemma-4-e4b-distill",\
TASKS="reach+hand-insert+assembly+push+button-press-topdown+drawer-open+door-open+stick-push+box-close+drawer-close+door-unlock+hammer",\
LEVELS="none",\
TEMPLATE_KWARGS='{"enable_thinking":false}' \
run_vllm_eval.sbatch

# Recompute Original 8 & Cleaned 8 Markdown tables from local runs/
python3 summarize_runs.py

# Evaluate another feedback program on an explicit seed list (Gen-1 on the 32 fresh-layout seeds)
sbatch --job-name=tlf-qwen35-gen1-fresh32 --export=ALL,\
MODEL_ID="Qwen/Qwen3.5-9B",MODEL_TAG="qwen3.5-9b-gen1-fresh32",\
RUNS_ROOT="/u701/x366li/llf/team-learned-feedback/runs_fresh32/qwen3.5-9b-gen1",\
TASKS="reach+hand-insert+assembly+push+button-press-topdown+drawer-open+door-open+stick-push+drawer-close",\
LEVELS="facts",\
FEEDBACK_PROGRAM="feedback_mw_gen1.py",\
SEEDS="$(python3 fresh_layout_seeds.py | tail -n 1)",\
CODE_COMMIT="$(git rev-parse HEAD)",\
TEMPLATE_KWARGS='{"enable_thinking":false}' \
run_vllm_eval.sbatch

# Gen-2 tables and tests from runs/ (seeds 101-130) and runs_fresh32/ (fresh layouts)
python3 summarize_gen2.py --runs runs --fresh runs_fresh32 --out gen2_out
```

Results and CSV exports from jobs `8367–8372` and `8377–8384` are in [../../results/learned-feedback-eval/README.md](../../results/learned-feedback-eval/README.md). Gen-2 and the fresh-layout retest of Gen-0 against Gen-1 (jobs `8389–8396`) are in [../../results/learned-feedback-eval/gen2/README.md](../../results/learned-feedback-eval/gen2/README.md).
