#!/bin/bash
# One arm of the Claude evaluation registered in results/learned-feedback-eval/gen2/CLAUDE-OPUS55.md.
# No GPU: the model runs at the Anthropic API, this node only steps the simulator.
# Required (sbatch --export): RUNS_ROOT TASKS SEEDS FEEDBACK_PROGRAM CODE_COMMIT BUDGET_USD BUDGET_ROOT
#   TASKS and SEEDS are '+'-separated (sbatch --export splits on commas).
# Optional: WORKERS (default 6), EFFORT (default medium), MODEL (default claude-opus-5-5), FAKE=1 (dry run).
#SBATCH --job-name=tlf-claude
#SBATCH --partition=ALL
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --exclude=gpu-6-vm
#SBATCH -o /u701/x366li/llf/team-learned-feedback/claude_eval/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/claude_eval/logs/%x-%j.err

set -uo pipefail
set +x
umask 077
ulimit -c 0
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONNOUSERSITE VIRTUAL_ENV
unset CONDA_EXE CONDA_PYTHON_EXE CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
unset ANTHROPIC_LOG HTTPX_LOG_LEVEL ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN SSLKEYLOGFILE
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy BASH_ENV

ROOT=/u701/x366li/llf/team-learned-feedback
VENV=/u701/x366li/llf/venv-claude
KEYFILE="$HOME/.anthropic_api_key"
cd "$ROOT" || exit 2
mkdir -p "$ROOT/claude_eval/logs"

for v in RUNS_ROOT TASKS SEEDS FEEDBACK_PROGRAM CODE_COMMIT BUDGET_USD BUDGET_ROOT; do
  [ -n "${!v:-}" ] || { echo "missing $v"; exit 2; }
done
MODEL="${MODEL:-claude-opus-5-5}"

source /opt/anaconda3/etc/profile.d/conda.sh
export MUJOCO_GL=egl
conda activate llf || { echo "conda activate llf failed"; exit 2; }

echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
sha256sum run_vllm_meta.py claude_eval/run_claude_meta.py "$FEEDBACK_PROGRAM" mw_env.py | cut -c1-12,65-

PIDS=()
cleanup_key_and_kids() {
  unset ANTHROPIC_API_KEY
}
on_term() {
  echo "SIGTERM received at $(date -u +%Y-%m-%dT%H:%M:%SZ); stopping workers"
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap cleanup_key_and_kids EXIT
trap on_term TERM INT

FAKE_ARGS=()
if [ "${FAKE:-0}" = "1" ]; then
  FAKE_ARGS=(--fake_client)
  unset ANTHROPIC_API_KEY
else
  [ -r "$KEYFILE" ] || { echo "key file not found"; exit 5; }
  perm=$(stat -c '%u %a' "$KEYFILE")
  [ "$perm" = "$(id -u) 600" ] || { echo "key file ownership/permissions are $perm, expected $(id -u) 600"; exit 5; }
  # shellcheck disable=SC1091
  source "$VENV/bin/activate" || { echo "venv with the anthropic SDK not found"; exit 5; }
  # The key goes into this job's environment only; it is never echoed or written to a log.
  ANTHROPIC_API_KEY="$(tr -d '[:space:]' < "$KEYFILE")"
  export ANTHROPIC_API_KEY
  [ -n "$ANTHROPIC_API_KEY" ] || { echo "key file is empty"; exit 5; }
  [[ "$ANTHROPIC_API_KEY" =~ ^sk-ant-[A-Za-z0-9_-]+$ ]] || { echo "key file does not hold a valid sk-ant key"; exit 5; }
  # Free pre-flight: SDK supports required params, key is accepted, model exists, node reaches API.
  MODEL="$MODEL" python - <<'PY' || { echo "pre-flight failed; no episode was started"; exit 5; }
import inspect, os, anthropic
client = anthropic.Anthropic(
    base_url="https://api.anthropic.com",
    max_retries=2,
    http_client=anthropic.DefaultHttpxClient(trust_env=False, timeout=60.0),
)
params = inspect.signature(client.messages.create).parameters
if "output_config" not in params or "thinking" not in params:
    raise SystemExit(f"anthropic SDK {anthropic.__version__} lacks output_config/thinking support")
try:
    m = client.models.retrieve(os.environ["MODEL"])
except anthropic.APIError as e:
    raise SystemExit(f"pre-flight error: {type(e).__name__}: {getattr(e, 'message', e)}")
print("pre-flight ok: model", m.id, "| anthropic SDK", anthropic.__version__)
PY
fi
python -c "import sys; print('python', sys.version.split()[0])"

WORKERS=${WORKERS:-6}
read -r -a ALL_TASKS <<< "${TASKS//+/ }"
for w in $(seq 0 $((WORKERS - 1))); do
  GROUP=()
  for i in "${!ALL_TASKS[@]}"; do
    if [ $((i % WORKERS)) -eq "$w" ]; then GROUP+=("${ALL_TASKS[$i]}"); fi
  done
  [ "${#GROUP[@]}" -gt 0 ] || continue
  if [ "${FAKE:-0}" != "1" ] && [ "$w" -gt 0 ]; then
    sleep $((w * 2))
  fi
  LOG="$ROOT/claude_eval/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-w${w}.log"
  python claude_eval/run_claude_meta.py \
    --env_names "${GROUP[@]}" \
    --levels facts \
    --seeds "${SEEDS//+/,}" \
    --feedback_program "$FEEDBACK_PROGRAM" \
    --runs_root "$RUNS_ROOT" \
    --model "$MODEL" \
    --effort "${EFFORT:-medium}" \
    --budget_root "$BUDGET_ROOT" \
    --budget_usd "$BUDGET_USD" \
    --code_commit "$CODE_COMMIT" \
    --registered_evaluator run_vllm_meta.py \
    ${FAKE_ARGS[@]+"${FAKE_ARGS[@]}"} > "$LOG" 2>&1 &
  PIDS+=("$!")
  echo "worker $w pid $! tasks: ${GROUP[*]}"
done
[ "${#PIDS[@]}" -gt 0 ] || { echo "no workers launched"; exit 2; }

rc=0
stop_sent=0
remaining=("${PIDS[@]}")
while [ "${#remaining[@]}" -gt 0 ]; do
  if [ "${BASH_VERSINFO[0]}" -ge 5 ] || { [ "${BASH_VERSINFO[0]}" -eq 4 ] && [ "${BASH_VERSINFO[1]}" -ge 3 ]; }; then
    wait -n -p done_pid "${remaining[@]}" 2>/dev/null
    r=$?
    next=()
    for pid in "${remaining[@]}"; do
      if [ -n "${done_pid:-}" ] && [ "$pid" = "$done_pid" ]; then
        echo "worker pid $pid exit code $r"
        [ "$r" -gt "$rc" ] && rc=$r
      elif kill -0 "$pid" 2>/dev/null; then
        next+=("$pid")
      else
        wait "$pid"
        pr=$?
        echo "worker pid $pid exit code $pr"
        [ "$pr" -gt "$rc" ] && rc=$pr
      fi
    done
    remaining=("${next[@]}")
  else
    next=()
    for pid in "${remaining[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        next+=("$pid")
      else
        wait "$pid"
        pr=$?
        echo "worker pid $pid exit code $pr"
        [ "$pr" -gt "$rc" ] && rc=$pr
      fi
    done
    remaining=("${next[@]}")
    [ "${#remaining[@]}" -gt 0 ] && sleep 1
  fi
  if [ "$rc" -ge 3 ] && [ "$stop_sent" -eq 0 ] && [ "${#remaining[@]}" -gt 0 ]; then
    stop_sent=1
    echo "worker exited with rc=$rc; stopping sibling workers"
    for pid in "${remaining[@]}"; do
      kill -TERM "$pid" 2>/dev/null || true
    done
  fi
done
echo "Finished with rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$rc"
