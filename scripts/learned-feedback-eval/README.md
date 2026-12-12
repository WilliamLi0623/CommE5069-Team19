# Learned-Feedback Evaluation & LoRA Distillation Scripts

Headless Slurm + `vllm` evaluation runner and LoRA supervised fine-tuning (SFT) scripts used to evaluate `feedback_mw.py` (from `waitingweng/initial` under `scripts/learned-feedback/`), its Gen-1 and Gen-2 variants in this folder, and matched-size scripted-expert distillation baselines on MetaWorld tasks.

## Files

| File | Purpose |
|---|---|
| `run_vllm_meta.py` | Headless `vllm` OpenAI-compatible evaluator for MetaWorld across `none`, `original`, `facts`, `direction`, and `action` feedback levels (`--eval_style team` or `multiturn_sft`, `--seed_start 101`, `--n_runs 30`, `--max_steps 30`). `--seeds 201,202,...` runs an explicit seed list instead of a range, `--feedback_program` selects the program file, and `--code_commit` is recorded in `meta.json`. `--parse_arithmetic` (off by default) is for the parser sensitivity analysis only: it turns on the arithmetic rule of `action_parser.py`, writes `parse_arithmetic: true` to `meta.json` and `parse_changed` to every step record. Without it the registered parser runs and no key is added. |
| `run_vllm_eval.sbatch` | Slurm batch script starting `vllm serve` (`--max-model-len 32768`, `--gpu-memory-utilization 0.88`, `--seed 0`) and running `run_vllm_meta.py` with `TEMPLATE_KWARGS` (e.g. `{"enable_thinking":false}`). Optional: `FEEDBACK_PROGRAM` (default `feedback_mw.py`), `SEEDS` (`+`-joined list, overrides `SEED_START` and `N_RUNS`; default seeds 101-130), `CODE_COMMIT` and `PARSE_ARITHMETIC=1` (adds `--parse_arithmetic`; unset leaves the command line as it was). A reused `RUNS_ROOT` must keep the same seeds: a finished episode that holds a different seed stops the run. |
| `distill_lora.py` | BF16 LoRA SFT script (`peft` `r=16`, `alpha=32`) for `Qwen3.5` and `Gemma-4` checkpoints on multi-turn scripted-expert trajectories, saving merged BF16 weights + `sft_info.json`. Supports `--render-only` and `--smoke` checks. |
| `run_lora_train.sbatch` | Slurm batch wrapper invoking `distill_lora.py` with `enable_thinking=false` and `sft_expert_mt.jsonl`. |
| `summarize_runs.py` | Aggregates per-task Oracle results (`mw_results/bench_all_seeds101-130.txt`, `runs/oracle/bench_orig8_seeds101-130.txt`) and `runs/<model>/<level>/<env>/aggregate.json` into Original 8 and Cleaned 8 Markdown tables. |
| `analyze_failures.py` | Read-only trajectory diagnostic over `runs/<model>/{original,facts}/<env>/run_*/steps.jsonl` exporting `original_leakage.csv` and `facts_failure_modes.csv`. |
| `make_figures.py` | Generates `generalization_split.csv`, `pareto_cost.csv`, and the SVG plots under `results/learned-feedback-eval/figures/`. |
| `feedback_mw_gen1.py` | Gen-1 feedback program: `feedback_mw.py` with four changes to the feedback text (signed per-axis gaps, contact-point format, low-z clearance note, repeated-action note). Planner and knowledge files unchanged. |
| `feedback_mw_gen2a.py`, `feedback_mw_gen2b.py` | Gen-2 candidates: Gen-1 with the sign direction of the signed gaps reversed, on the approach line only (`gen2a`) or on every signed state line (`gen2b`). Run on seeds 101-130 only. |
| `fresh_layout_seeds.py` | Lists one seed per start layout that seeds 101-130 never select (32 seeds from 201); the last output line is the `+`-joined list for `SEEDS`. |
| `replay_feedback.py` | Replays recorded episodes through a reference and a candidate program, without an LLM or the simulator, and checks that the candidate changes only the signed state lines. |
| `summarize_gen2.py` | Tables, candidate choice and tests of `results/learned-feedback-eval/gen2/PROTOCOL.md`, from `summary.json` and `meta.json`. |
| `action_parser.py` | The reply parser of `run_vllm_meta.py`. `parse_action(text)` is the registered parser, moved unchanged. `parse_action(text, arithmetic=True)` also evaluates a bracketed list of exactly four comma-separated elements when at least one element is an arithmetic expression (`+ - * /`, parentheses, no `eval`); everything else is read by the registered code. |
| `check_parse_corpus.py` | Replays the parser over stored `steps.jsonl` files, without the simulator or an LLM: checks that the stored action of every reply is reproduced, and lists the replies whose parse the arithmetic rule changes. |
| `summarize_parser_sensitivity.py` | Parser sensitivity analysis: determinism check of the re-runs against the stored runs, the 12 episodes with an arithmetic first reply, and the Gen-1 against Gen-0 tests under the arithmetic rule (functions of `summarize_gen2.py`), next to the registered numbers. |
| `tests/` | Unit tests for the parser, the two scripts above and the `--parse_arithmetic` / `PARSE_ARITHMETIC` switches. They use a fake environment and synthetic run trees, so they need neither MetaWorld nor a GPU: `python -m pytest tests`. |

## Prerequisites

- `watgpu` cluster environment with `vllm` and `llf` conda environments, offline HuggingFace cache (`HF_HUB_OFFLINE=1`), and `MUJOCO_GL=egl`.
- `feedback_mw.py`, `mw_env.py`, `mw_feedback/`, `knowledge_mw/`, and `mw_results/bench_all_seeds101-130.txt` from `waitingweng/initial` (`scripts/learned-feedback/`) present in the working directory when running. The Gen-1 and Gen-2 program files from this folder go in the same working directory when `FEEDBACK_PROGRAM` names them. `action_parser.py` must be in the working directory next to `run_vllm_meta.py`.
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

# Parser sensitivity analysis, CPU only: unit tests, then the replay over the stored fresh-layout runs
python3 -m pytest tests
python3 check_parse_corpus.py runs_fresh32 --expect-changes 12

# Parser sensitivity re-run (Gemma-4-E4B-it, Gen-1; the Gen-0 arm is the same with FEEDBACK_PROGRAM unset
# and gen0 in the names). New run root; the stored runs under runs_fresh32/ are not touched.
sbatch --job-name=tlf-gemma4-gen1-fresh32-parsefix --export=ALL,\
MODEL_ID="google/gemma-4-E4B-it",MODEL_TAG="gemma-4-e4b-gen1-fresh32-parsefix",\
RUNS_ROOT="/u701/x366li/llf/team-learned-feedback/runs_fresh32_parserfix/gemma-4-e4b-gen1",\
TASKS="reach+hand-insert+assembly+push+button-press-topdown+drawer-open+door-open+stick-push+drawer-close",\
LEVELS="facts",\
FEEDBACK_PROGRAM="feedback_mw_gen1.py",\
SEEDS="$(python3 fresh_layout_seeds.py | tail -n 1)",\
CODE_COMMIT="$(git rev-parse HEAD)",\
PARSE_ARITHMETIC=1,\
TEMPLATE_KWARGS='{"enable_thinking":false}' \
run_vllm_eval.sbatch

# Tables and reading of the parser sensitivity analysis
python3 summarize_parser_sensitivity.py --stored runs_fresh32 --rerun runs_fresh32_parserfix --out parser_out
```

Results and CSV exports from jobs `8367–8372` and `8377–8384` are in [../../results/learned-feedback-eval/README.md](../../results/learned-feedback-eval/README.md). Gen-2 and the fresh-layout retest of Gen-0 against Gen-1 (jobs `8389–8396`) are in [../../results/learned-feedback-eval/gen2/README.md](../../results/learned-feedback-eval/gen2/README.md).
