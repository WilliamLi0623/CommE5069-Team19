#!/bin/bash
#SBATCH --job-name=tlf-fu-build
#SBATCH --partition=ALL
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=gpu-6-vm
#SBATCH -o /u701/x366li/llf/team-learned-feedback/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/logs/%x-%j.err

# CPU job (no GPU): builds the dataset of the model-taught students from the finished teacher runs and checks that
# both tokenizers render it. Registered in results/learned-feedback-eval/gen2/FOLLOWUPS.md.
# Needs: TEACHER_RUNS ('+'-joined run roots), OUT_FILE, CODE_COMMIT, MODELS ('+'-joined tokenizer paths).
# Exits non-zero when the converter refuses the dataset or a tokenizer does not render it, so that the training jobs
# that depend on this job (afterok) do not start.

set -uo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/u701/x366li/hf_cache
export HF_HUB_OFFLINE=1

ROOT=/u701/x366li/llf/team-learned-feedback
cd "$ROOT" || exit 2
: "${TEACHER_RUNS:?}" "${OUT_FILE:?}" "${CODE_COMMIT:?}" "${MODELS:?}"
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ)"

conda activate llf
IFS='+' read -ra RUN_LIST <<<"$TEACHER_RUNS"
python build_teacher_sft.py \
  --runs "${RUN_LIST[@]}" \
  --pairs-from "${PAIRS_FROM:-sft_matched/sft_matched_32tasks.jsonl}" \
  --out "$OUT_FILE" \
  --expect-program-sha "${PROGRAM_SHA:-5356fb6a3d51}" \
  --expect-commit "$CODE_COMMIT" \
  --min-conversations "${MIN_CONVERSATIONS:-100}" \
  --max-cost-ratio "${MAX_COST_RATIO:-1.2}" \
  --work-dir "$ROOT"
rc=$?
conda deactivate
if [ "$rc" -ne 0 ]; then
  echo "build_teacher_sft.py refused the dataset (rc=$rc)"
  exit 1
fi

TKW="${TEMPLATE_KWARGS:-}"
if [ -z "$TKW" ]; then
  TKW='{"enable_thinking":false}'
fi
conda activate vllm
IFS='+' read -ra MODEL_LIST <<<"$MODELS"
for model in "${MODEL_LIST[@]}"; do
  out=$(python distill_lora.py --model "$model" --data "$OUT_FILE" --render-only \
          --max-len "${MAX_LEN:-4096}" --template-kwargs "$TKW" 2>&1)
  rc=$?
  echo "$out" | grep -E "^(model=|RENDER_OK)" || echo "$out" | tail -20
  if [ "$rc" -ne 0 ] || ! grep -q "^RENDER_OK" <<<"$out"; then
    echo "render check failed for $model (rc=$rc)"
    exit 1
  fi
done
sha256sum "$OUT_FILE" "$OUT_FILE.stats.json"
echo "Finished build with rc=0 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
