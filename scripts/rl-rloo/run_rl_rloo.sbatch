#!/bin/bash
#SBATCH --job-name=tlf-rl
#SBATCH --partition=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --exclude=gpu-6-vm
#SBATCH --signal=B:TERM@120
#SBATCH -o /u701/x366li/llf/team-learned-feedback/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/logs/%x-%j.err

set -uo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/u701/x366li/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl

ROOT=/u701/x366li/llf/team-learned-feedback
RL_DIR="$ROOT/gen3_check/rl_rloo"
RUNS_RL_ROOT="${RUNS_RL_ROOT:-$ROOT/runs_rl}"
RUN_NAME="${RUN_NAME:?RUN_NAME required}"
RUN_DIR="$RUNS_RL_ROOT/$RUN_NAME"

BASE_MODEL="${BASE_MODEL:?BASE_MODEL required}"
MODEL_TAG="${MODEL_TAG:-rl-policy}"
SUITE="${SUITE:-mt3}"
ENV_MODE="${ENV_MODE:?ENV_MODE required}"
REWARD_MODE="${REWARD_MODE:-shaped}"
ALGO="${ALGO:-grpo}"
N_ITERS="${N_ITERS:-8}"
TRAIN_SEEDS_PER_TASK="${TRAIN_SEEDS_PER_TASK:-6}"
GROUP_SIZE="${GROUP_SIZE:-6}"
ROLLOUT_TEMP="${ROLLOUT_TEMP:-0.7}"
LR="${LR:-3e-5}"
KL_BETA="${KL_BETA:-0.02}"
CLIP_EPS="${CLIP_EPS:-0.2}"
STEPS_PER_EP="${STEPS_PER_EP:-8}"
MAX_TRANSITIONS="${MAX_TRANSITIONS:-512}"
WORKERS="${WORKERS:-18}"
FEEDBACK_PROGRAM="${FEEDBACK_PROGRAM:-$ROOT/feedback_mw_gen1.py}"
if [ -z "${TEMPLATE_KWARGS:-}" ]; then
  TEMPLATE_KWARGS='{"enable_thinking":false}'
fi

mkdir -p "$ROOT/logs" "$RUN_DIR"

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
used=$(gpu_used_mib)
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ); GPU used: ${used} MiB"
if [ "${used:-0}" -ge 4000 ]; then
  echo "GPU busy (${used} MiB >= 4000 MiB); aborting"
  nvidia-smi
  exit 2
fi

PORT=$((8200 + (SLURM_JOB_ID % 700)))
VPID=""

stop_serve() {
  local pid=${VPID:-} pgid
  [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 1 )) || return 0
  if pgid=$(ps -o pgid= -p "$pid" 2>/dev/null) && [[ "${pgid//[[:space:]]/}" == "$pid" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || :
    for _ in $(seq 1 25); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$pid" 2>/dev/null || :
    wait "$pid" 2>/dev/null || :
  fi
  VPID=""
  for _ in $(seq 1 15); do
    local cur
    cur=$(gpu_used_mib 2>/dev/null || echo 0)
    [ "${cur:-0}" -lt 2500 ] && break
    sleep 2
  done
  echo "vllm stopped; GPU memory in use: $(gpu_used_mib 2>/dev/null || echo unknown) MiB"
}
trap stop_serve EXIT TERM INT

start_serve() {
  local serve_ckpt="$1"
  local iter_tag="$2"
  local vlog="$RUN_DIR/vllm_iter_${iter_tag}.log"
  local extra_args=()
  if [ -n "${TEMPLATE_KWARGS:-}" ]; then
    extra_args+=(--default-chat-template-kwargs "$TEMPLATE_KWARGS")
  fi

  conda activate vllm
  setsid vllm serve "$serve_ckpt" --served-model-name "$MODEL_TAG" --port "$PORT" \
    --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-seqs 24 \
    ${extra_args[@]+"${extra_args[@]}"} > "$vlog" 2>&1 &
  VPID=$!
  conda deactivate

  local up=0
  for _ in $(seq 1 180); do
    if curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
      up=1
      echo "vllm ($serve_ckpt) up on port $PORT at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      break
    fi
    if ! kill -0 "$VPID" 2>/dev/null; then
      echo "vllm died during startup (iter $iter_tag):"
      tail -50 "$vlog"
      return 1
    fi
    sleep 3
  done
  if [ "$up" -ne 1 ]; then
    echo "vllm timed out during startup (iter $iter_tag):"
    tail -50 "$vlog"
    return 1
  fi
  return 0
}

LORA_STATE="$RUN_DIR/lora_state.pt"
CUR_CKPT_DIR="$RUN_DIR/current_vllm_ckpt"

for iter in $(seq 0 "$N_ITERS"); do
   printf -v itag "%02d" "$iter"
  ITER_DIR="$RUN_DIR/iter_${itag}"
  mkdir -p "$ITER_DIR"

  EVAL_SUM="$ITER_DIR/eval_summary.json"
  EVAL_JSONL="$ITER_DIR/eval_episodes.jsonl"
  ROLL_SUM="$ITER_DIR/rollout_summary.json"
  ROLL_JSONL="$ITER_DIR/rollouts.jsonl"
  UPD_JSON="$ITER_DIR/train_update.json"
  ADAP_PT="$ITER_DIR/lora_adapter.pt"

  NEED_EVAL=1
  [ -f "$EVAL_SUM" ] && NEED_EVAL=0
  NEED_ROLL=1
  if [ "$iter" -eq "$N_ITERS" ] || [ -f "$ROLL_SUM" ]; then
    NEED_ROLL=0
  fi
  NEED_UPD=1
  if [ "$iter" -eq "$N_ITERS" ] || [ -f "$UPD_JSON" ]; then
    NEED_UPD=0
  fi

  if [ "$NEED_EVAL" -eq 0 ] && [ "$NEED_ROLL" -eq 0 ] && [ "$NEED_UPD" -eq 0 ]; then
    echo "=== [ITER $itag/$N_ITERS] already completed; skipping ==="
    continue
  fi

  echo "=== [ITER $itag/$N_ITERS] suite=$SUITE env_mode=$ENV_MODE algo=$ALGO start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

  if [ "$NEED_EVAL" -eq 1 ] || [ "$NEED_ROLL" -eq 1 ]; then
    if [ "$iter" -eq 0 ] || [ ! -f "$CUR_CKPT_DIR/config.json" ]; then
      SERVE_TARGET="$BASE_MODEL"
    else
      SERVE_TARGET="$CUR_CKPT_DIR"
    fi
    start_serve "$SERVE_TARGET" "$itag" || exit 1

    conda activate llf
    cd "$ROOT" || exit 2

    if [ "$NEED_EVAL" -eq 1 ]; then
      python "$RL_DIR/rl_rollout.py" \
        --root-dir "$ROOT" \
        --suite "$SUITE" \
        --env-mode "$ENV_MODE" \
        --reward-mode "$REWARD_MODE" \
        --mode eval \
        --iter "$iter" \
        --workers "$WORKERS" \
        --feedback-program "$FEEDBACK_PROGRAM" \
        --base-url "http://localhost:$PORT/v1" \
        --model "$MODEL_TAG" \
        --out-jsonl "$EVAL_JSONL" \
        --out-summary "$EVAL_SUM" || exit 1
    fi

    if [ "$NEED_ROLL" -eq 1 ]; then
      python "$RL_DIR/rl_rollout.py" \
        --root-dir "$ROOT" \
        --suite "$SUITE" \
        --env-mode "$ENV_MODE" \
        --reward-mode "$REWARD_MODE" \
        --mode rollout \
        --iter "$iter" \
        --train-seeds-per-task "$TRAIN_SEEDS_PER_TASK" \
        --group-size "$GROUP_SIZE" \
        --temperature "$ROLLOUT_TEMP" \
        --workers "$WORKERS" \
        --feedback-program "$FEEDBACK_PROGRAM" \
        --base-url "http://localhost:$PORT/v1" \
        --model "$MODEL_TAG" \
        --out-jsonl "$ROLL_JSONL" \
        --out-summary "$ROLL_SUM" || exit 1
    fi

    conda deactivate
    stop_serve
  fi

  if [ "$NEED_UPD" -eq 1 ]; then
    conda activate vllm
    cd "$ROOT" || exit 2
    python "$RL_DIR/rl_update_lora.py" \
      --base-model "$BASE_MODEL" \
      --rollouts-jsonl "$ROLL_JSONL" \
      --lora-state "$LORA_STATE" \
      --out-ckpt "$CUR_CKPT_DIR" \
      --out-info "$UPD_JSON" \
      --save-iter-adapter "$ADAP_PT" \
      --algo "$ALGO" \
      --iter "$iter" \
      --template-kwargs "$TEMPLATE_KWARGS" \
      --lr "$LR" \
      --kl-beta "$KL_BETA" \
      --clip-eps "$CLIP_EPS" \
      --steps-per-episode "$STEPS_PER_EP" \
      --max-transitions "$MAX_TRANSITIONS" || exit 1
    conda deactivate
  fi
done

conda activate vllm
python "$RL_DIR/summarize_rl_curves.py" --runs-root "$RUNS_RL_ROOT" || :
conda deactivate

echo "=== RL RUN $RUN_NAME COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
