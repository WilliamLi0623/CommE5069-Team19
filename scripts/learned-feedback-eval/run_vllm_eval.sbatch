#!/bin/bash
#SBATCH --job-name=tlf-eval
#SBATCH --partition=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=gpu-6-vm
#SBATCH --signal=B:TERM@120
#SBATCH -o /u701/x366li/llf/team-learned-feedback/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/logs/%x-%j.err

set -uo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/u701/x366li/hf_cache
export HF_HUB_OFFLINE=1
export MUJOCO_GL=egl

ROOT=/u701/x366li/llf/team-learned-feedback
cd "$ROOT" || exit 2
mkdir -p "$ROOT/logs" "$RUNS_ROOT"

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
used=$(gpu_used_mib)
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ); GPU used: ${used} MiB"
if [ "${used:-0}" -ge 4000 ]; then
  echo "GPU busy (${used} MiB >= 4000 MiB); aborting"
  nvidia-smi
  exit 2
fi

PORT=$((8100 + (SLURM_JOB_ID % 900)))
VPID=""

stop_serve() {
  local pid=${VPID:-} pgid
  [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 1 )) || return 0
  if ! pgid=$(ps -o pgid= -p "$pid" 2>/dev/null) || [[ "${pgid//[[:space:]]/}" != "$pid" ]]; then
    VPID=""
    return 0
  fi
  kill -TERM -- "-$pid" 2>/dev/null || :
  for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$pid" 2>/dev/null || :
  wait "$pid" 2>/dev/null || :
  VPID=""
  echo "vllm stopped; GPU memory in use: $(gpu_used_mib 2>/dev/null || echo unknown) MiB"
}
trap stop_serve EXIT TERM INT

VLOG="$ROOT/logs/vllm-${SLURM_JOB_NAME}-${SLURM_JOB_ID}.log"
EXTRA_ARGS=()
if [ -n "${TEMPLATE_KWARGS:-}" ]; then
  EXTRA_ARGS+=(--default-chat-template-kwargs "$TEMPLATE_KWARGS")
fi

conda activate vllm
setsid vllm serve "$MODEL_ID" --served-model-name "$MODEL_TAG" --port "$PORT" \
  --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 16 --seed 0 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} > "$VLOG" 2>&1 &
VPID=$!
conda deactivate

UP=0
for _ in $(seq 1 240); do
  if curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
    UP=1
    echo "vllm $MODEL_TAG up on port $PORT at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    break
  fi
  if ! kill -0 "$VPID" 2>/dev/null; then
    echo "vllm $MODEL_TAG died during startup:"
    tail -40 "$VLOG"
    exit 1
  fi
  sleep 5
done
if [ "$UP" -ne 1 ]; then
  echo "vllm $MODEL_TAG timed out during startup:"
  tail -40 "$VLOG"
  exit 1
fi

TASKS_SPACED="${TASKS//+/ }"
LEVELS_SPACED="${LEVELS//+/ }"

conda activate llf
cd "$ROOT"
# SEEDS="201+202+204" runs exactly those seeds ('+' because sbatch --export splits on commas)
SEED_ARGS=(--seed_start "${SEED_START:-101}" --n_runs "${N_RUNS:-30}")
if [ -n "${SEEDS:-}" ]; then
  SEED_ARGS=(--seeds "${SEEDS//+/,}")
fi
COMMIT_ARGS=()
if [ -n "${CODE_COMMIT:-}" ]; then
  COMMIT_ARGS=(--code_commit "$CODE_COMMIT")
fi
# PARSE_ARITHMETIC=1 is for the parser sensitivity analysis only; unset is the registered parser
PARSE_ARGS=()
if [ "${PARSE_ARITHMETIC:-}" = 1 ]; then
  PARSE_ARGS=(--parse_arithmetic)
fi
python run_vllm_meta.py \
  --env_names $TASKS_SPACED \
  --levels $LEVELS_SPACED \
  --eval_style "${EVAL_STYLE:-team}" \
  "${SEED_ARGS[@]}" \
  ${COMMIT_ARGS[@]+"${COMMIT_ARGS[@]}"} \
  ${PARSE_ARGS[@]+"${PARSE_ARGS[@]}"} \
  --max_steps "${MAX_STEPS:-30}" \
  --max_tokens "${MAX_TOKENS:-256}" \
  --feedback_program "${FEEDBACK_PROGRAM:-feedback_mw.py}" \
  --instruction program \
  --runs_root "$RUNS_ROOT" \
  --base_url "http://localhost:$PORT/v1" \
  --model "$MODEL_TAG"
rc=$?
echo "Finished with rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$rc"
