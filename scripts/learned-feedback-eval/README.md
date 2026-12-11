# Learned-Feedback Evaluation & LoRA Distillation Scripts

Headless Slurm + `vllm` evaluation runner and LoRA supervised fine-tuning (SFT) scripts used to evaluate `feedback_mw.py` (from `waitingweng/initial` under `scripts/learned-feedback/`) and matched-size scripted-expert distillation baselines on MetaWorld tasks.

## Files

| File | Purpose |
|---|---|
| `run_vllm_meta.py` | Headless `vllm` OpenAI-compatible evaluator for MetaWorld across `none`, `original`, `facts`, `direction`, and `action` feedback levels (`--eval_style team` or `multiturn_sft`, `--seed_start 101`, `--n_runs 30`, `--max_steps 30`). |
| `run_vllm_eval.sbatch` | Slurm batch script starting `vllm serve` (`--max-model-len 32768`, `--gpu-memory-utilization 0.88`, `--seed 0`) and running `run_vllm_meta.py` with `TEMPLATE_KWARGS` (e.g. `{"enable_thinking":false}`). |
| `distill_lora.py` | BF16 LoRA SFT script (`peft` `r=16`, `alpha=32`) for `Qwen3.5` and `Gemma-4` checkpoints on multi-turn scripted-expert trajectories, saving merged BF16 weights + `sft_info.json`. Supports `--render-only` and `--smoke` checks. |
| `run_lora_train.sbatch` | Slurm batch wrapper invoking `distill_lora.py` with `enable_thinking=false` and `sft_expert_mt.jsonl`. |
| `summarize_runs.py` | Aggregates per-task Oracle results (`mw_results/bench_all_seeds101-130.txt`, `runs/oracle/bench_orig8_seeds101-130.txt`) and `runs/<model>/<level>/<env>/aggregate.json` into Original 8 and Cleaned 8 Markdown tables. |
| `analyze_failures.py` | Read-only trajectory diagnostic over `runs/<model>/{original,facts}/<env>/run_*/steps.jsonl` exporting `original_leakage.csv` and `facts_failure_modes.csv`. |
| `make_figures.py` | Generates `generalization_split.csv`, `pareto_cost.csv`, and the SVG plots under `results/learned-feedback-eval/figures/`. |

## Prerequisites

- `watgpu` cluster environment with `vllm` and `llf` conda environments, offline HuggingFace cache (`HF_HUB_OFFLINE=1`), and `MUJOCO_GL=egl`.
- `feedback_mw.py`, `mw_env.py`, `knowledge_mw/`, and `mw_results/bench_all_seeds101-130.txt` from `waitingweng/initial` (`scripts/learned-feedback/`) present in the working directory when running.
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
```

Results and CSV exports from jobs `8367–8372` and `8377–8384` are in [../../results/learned-feedback-eval/README.md](../../results/learned-feedback-eval/README.md).
