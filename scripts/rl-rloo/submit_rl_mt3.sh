#!/bin/bash
# Submit paired Old-Env vs New-Env vLLM + LoRA GRPO/RLOO experiments on watgpu.
#
# Default: MT3 (reach, push, pick-place) with Gemma-4-E4B-it, 8 RL iterations (iter 0..8).
# Examples:
#   bash submit_rl_mt3.sh                                    # MT3 Gemma-4-E4B-it: old(none) vs new(facts)
#   INCLUDE_HN=1 bash submit_rl_mt3.sh                       # Also include LLF-Bench non-oracle ['r','hp','hn'] arm
#   SUITE=mt10 N_ITERS=8 TIME_LIMIT=06:00:00 bash submit_rl_mt3.sh   # Scale to MT10
#   MODEL_KEY=q17 bash submit_rl_mt3.sh                      # Run with Qwen3-1.7B

set -euo pipefail

ROOT=/u701/x366li/llf/team-learned-feedback
RL_DIR="$ROOT/gen3_check/rl_rloo"
RUNS_RL_ROOT="${RUNS_RL_ROOT:-$ROOT/runs_rl}"

SUITE="${SUITE:-mt3}"
MODEL_KEY="${MODEL_KEY:-e4b}"
ALGO="${ALGO:-grpo}"
N_ITERS="${N_ITERS:-8}"
TRAIN_SEEDS_PER_TASK="${TRAIN_SEEDS_PER_TASK:-6}"
GROUP_SIZE="${GROUP_SIZE:-6}"
LR="${LR:-3e-5}"
KL_BETA="${KL_BETA:-0.02}"
INCLUDE_HN="${INCLUDE_HN:-0}"

if [ "$SUITE" = "mt10" ]; then
  TIME_LIMIT="${TIME_LIMIT:-06:00:00}"
  MAX_TRANSITIONS="${MAX_TRANSITIONS:-768}"
else
  TIME_LIMIT="${TIME_LIMIT:-02:30:00}"
  MAX_TRANSITIONS="${MAX_TRANSITIONS:-512}"
fi

case "$MODEL_KEY" in
  e4b)
    BASE_MODEL="/u701/x366li/hf_cache/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    ;;
  q17)
    BASE_MODEL="/u701/x366li/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    ;;
  q4b)
    BASE_MODEL="/u701/x366li/hf_cache/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
    ;;
  q9b)
    BASE_MODEL="/u701/x366li/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    ;;
  *)
    echo "Unknown MODEL_KEY=$MODEL_KEY (use e4b | q17 | q4b | q9b)" >&2
    exit 1
    ;;
esac

if [ ! -d "$BASE_MODEL" ]; then
  echo "Cached model snapshot missing: $BASE_MODEL" >&2
  exit 1
fi

MODES=("none" "facts")
if [ "$INCLUDE_HN" = "1" ]; then
  MODES=("none" "hn" "facts")
fi

mkdir -p "$RUNS_RL_ROOT"

for mode in "${MODES[@]}"; do
  case "$mode" in
    none)  label="old-none" ;;
    hn)    label="old-hn" ;;
    facts) label="new-facts" ;;
  esac
  run_name="${SUITE}-${MODEL_KEY}-${ALGO}-${label}"
  job_name="tlf-rl-${SUITE}-${MODEL_KEY}-${mode}"

  jid=$(sbatch --parsable \
    --job-name="$job_name" \
    --time="$TIME_LIMIT" \
    --export=ALL,RUNS_RL_ROOT="$RUNS_RL_ROOT",RUN_NAME="$run_name",BASE_MODEL="$BASE_MODEL",MODEL_TAG="$run_name",SUITE="$SUITE",ENV_MODE="$mode",ALGO="$ALGO",N_ITERS="$N_ITERS",TRAIN_SEEDS_PER_TASK="$TRAIN_SEEDS_PER_TASK",GROUP_SIZE="$GROUP_SIZE",LR="$LR",KL_BETA="$KL_BETA",MAX_TRANSITIONS="$MAX_TRANSITIONS" \
    "$RL_DIR/run_rl_rloo.sbatch")

  echo "Submitted $job_name -> job_id=$jid (run_dir=$RUNS_RL_ROOT/$run_name)"
done
