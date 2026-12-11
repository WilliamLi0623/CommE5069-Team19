#!/bin/bash
#SBATCH --job-name=tlf-sft
#SBATCH --partition=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu-6-vm
#SBATCH --signal=B:TERM@120
#SBATCH -o /u701/x366li/llf/team-learned-feedback/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/logs/%x-%j.err

set -uo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/u701/x366li/hf_cache
export HF_HUB_OFFLINE=1

ROOT=/u701/x366li/llf/team-learned-feedback
cd "$ROOT" || exit 2
mkdir -p "$ROOT/logs" "$(dirname "$OUT_DIR")"

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ); GPU used: ${used} MiB"
if [ "${used:-0}" -ge 4000 ]; then
  echo "GPU busy (${used} MiB >= 4000 MiB); aborting"
  nvidia-smi
  exit 2
fi

TKW_ARG="${TEMPLATE_KWARGS:-}"
if [ -z "$TKW_ARG" ]; then
  TKW_ARG='{"enable_thinking":false}'
fi

conda activate vllm
python distill_lora.py \
  --model "$MODEL_ID" \
  --data "${DATA_FILE:-/u701/x366li/llf/mt-distill/sft/sft_expert_mt.jsonl}" \
  --out "$OUT_DIR" \
  --epochs "${EPOCHS:-2.0}" \
  --lr "${LR:-1e-4}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --grad-accum "${GRAD_ACCUM:-16}" \
  --max-len "${MAX_LEN:-4096}" \
  --lora-r "${LORA_R:-16}" \
  --lora-alpha "${LORA_ALPHA:-32}" \
  --template-kwargs "$TKW_ARG"
rc=$?
echo "Finished LoRA SFT with rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$rc"
