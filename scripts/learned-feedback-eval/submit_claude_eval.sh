#!/bin/bash
# submit_claude_eval.sh - submits the CPU jobs of results/learned-feedback-eval/gen2/CLAUDE-OPUS55.md.
# Run on the login node (it only checks hashes and calls sbatch):
#   bash claude_eval/submit_claude_eval.sh check                         # checks only; submits nothing
#   bash claude_eval/submit_claude_eval.sh dry                           # fake client: no key, no network, no cost
#   CODE_COMMIT=<40 hex> bash claude_eval/submit_claude_eval.sh pilot    # 27 tasks x seed 401 x 2 programs, limit 20 USD
#   CODE_COMMIT=<40 hex> bash claude_eval/submit_claude_eval.sh full20   # the 20 seeds, limit 195 USD in total
#   CODE_COMMIT=<40 hex> bash claude_eval/submit_claude_eval.sh full5    # the first 5 seeds, limit 195 USD in total
# PRINT_ONLY=1 prints the sbatch commands instead of submitting them. PILOT_RESUME=1 finishes an interrupted pilot.
# The spending limits are fixed here on purpose: a different limit needs a change of this file and of the registration.
set -euo pipefail
ROOT=/u701/x366li/llf/team-learned-feedback
MODE="${1:-}"
cd "$ROOT"

MODEL=claude-opus-5-5
EFFORT=medium
WORKERS=6
PILOT_LIMIT_USD=20
TOTAL_LIMIT_USD=195      # the stop inside the runner; the registered ceiling is 200 USD (see the registration)
TASKS="reach-wall+bin-picking+shelf-place+pick-out-of-hole+peg-insert-side+push-back+sweep+sweep-into+plate-slide+plate-slide-back+plate-slide-side+plate-slide-back-side+coffee-push+button-press+button-press-topdown-wall+button-press-wall+coffee-button+handle-press+handle-press-side+window-open+window-close+handle-pull+handle-pull-side+door-close+door-lock+faucet-open+faucet-close"
SEEDS_20="401+403+404+405+406+407+408+409+410+411+412+413+414+415+416+417+418+419+420+421"
SEEDS_5="401+403+404+405+406"
SEEDS_1="401"

fail() { echo "REFUSED: $*" >&2; exit 1; }

# 1. the files that decide what is run
declare -A WANT=(
  [run_vllm_meta.py]=098bf0e319d6
  [feedback_mw.py]=88c72993b4fc
  [feedback_mw_gen1.py]=5356fb6a3d51
  [mw_env.py]=f7477fd3bf02
  [mw_tasks.py]=11a2c8f34839
  [claude_eval/run_claude_meta.py]=2589ba16aaf7
  [claude_eval/run_claude_eval.sbatch]=a5715d12ca8d
  [claude_eval/summarize_claude.py]=e11e38b00eea
  [claude_eval/run_kiro_meta.py]=f748980f360d
)
for f in "${!WANT[@]}"; do
  [ -f "$f" ] || fail "$f is missing"
  got=$(sha256sum "$f" | cut -c1-12)
  [ "$got" = "${WANT[$f]}" ] || fail "$f has sha256 $got, expected ${WANT[$f]}"
done
tree=$( (ls mw_feedback/*.py | LC_ALL=C sort | xargs sha256sum; find knowledge_mw -type f -name '*.json' | LC_ALL=C sort | xargs sha256sum) | sha256sum | cut -c1-12)
[ "$tree" = "248deefa5ea5" ] || fail "tree hash of mw_feedback and knowledge_mw is $tree, expected 248deefa5ea5"
[ "$(wc -w <<< "${TASKS//+/ }")" -eq 27 ] || fail "the task list does not hold 27 tasks"
echo "hashes ok: evaluator, two programs, mw_env, mw_tasks, wrapper, job script, summarizer, tree 248deefa5ea5"

# 2. nothing of this evaluation may be queued or running, and the key never comes from the submitting shell
[ -z "${ANTHROPIC_API_KEY:-}" ] || fail "ANTHROPIC_API_KEY is set in this shell; the jobs read the key file only"
q_out=$(squeue -u "${USER:-$(id -un)}" -h -o '%j')
if grep -q '^tlf-claude' <<< "$q_out"; then fail "a tlf-claude job is queued or running"; fi

case "$MODE" in
  check) echo "check only: nothing submitted"; exit 0 ;;
  dry)
    STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    BUDGET_ROOT="$ROOT/claude_eval/dryrun/$STAMP"; PREFIX="$BUDGET_ROOT/dryrun"
    SEEDS="$SEEDS_1"; LIMIT=1; FAKE=1; CODE_COMMIT="dryrun"; SUFFIX="-dry" ;;
  pilot|full20|full5)
    [[ "${CODE_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] || fail "CODE_COMMIT must be the 40-digit registration commit"
    [ -f "$HOME/.anthropic_api_key" ] || fail "key file not found"
    [ "$(stat -c '%u %a' "$HOME/.anthropic_api_key")" = "$(id -u) 600" ] || fail "key file is not owned by user with mode 600"
    [ -x /u701/x366li/llf/venv-claude/bin/python ] || fail "venv with the anthropic SDK not found"
    BUDGET_ROOT="$ROOT/runs_api"; PREFIX="$BUDGET_ROOT/$MODEL"; FAKE=0; SUFFIX=""
    if [ "$MODE" = pilot ]; then
      # PILOT_RESUME=1 finishes an interrupted pilot: finished episodes are kept, unfinished ones run again
      if [ "${PILOT_RESUME:-0}" != "1" ] && [ -e "$BUDGET_ROOT" ]; then
        fail "$BUDGET_ROOT exists: the pilot is the first real run and runs once"
      fi
      if [ "${PILOT_RESUME:-0}" = "1" ] && [ -e "$BUDGET_ROOT" ]; then
        PREFIX="$PREFIX" TASKS="$TASKS" CODE_COMMIT="$CODE_COMMIT" python3 - <<'PY' || fail "PILOT_RESUME gate failed"
import json, os, pathlib, sys
prefix, tasks = os.environ["PREFIX"], os.environ["TASKS"].split("+")
commit = os.environ["CODE_COMMIT"]
want_sha = {"gen0": "88c72993b4fc", "gen1": "5356fb6a3d51"}
for arm, psha in want_sha.items():
    facts = pathlib.Path(f"{prefix}-{arm}") / "facts"
    if not facts.is_dir():
        continue
    for d in facts.iterdir():
        if not d.is_dir():
            continue
        for run_dir in d.glob("run_*"):
            if run_dir.name != "run_01":
                sys.exit(f"unexpected {run_dir} in pilot folder")
            mp = run_dir / "meta.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if m.get("code_commit") != commit or m.get("feedback_program_sha") != psha:
                    sys.exit(f"commit/hash mismatch in {mp}")
PY
      fi
      SEEDS="$SEEDS_1"; LIMIT="$PILOT_LIMIT_USD"
    else
      PREFIX="$PREFIX" TASKS="$TASKS" CODE_COMMIT="$CODE_COMMIT" BUDGET_ROOT="$BUDGET_ROOT" MODE="$MODE" python3 - <<'PY' || fail "pilot gate failed"
import json, math, os, pathlib, sys
prefix = os.environ["PREFIX"]
tasks = os.environ["TASKS"].split("+")
commit = os.environ["CODE_COMMIT"]
budget_root = pathlib.Path(os.environ["BUDGET_ROOT"])
mode = os.environ["MODE"]
want_sha = {"gen0": "88c72993b4fc", "gen1": "5356fb6a3d51"}
want_dirs = {f"llf-metaworld-{t}-v2" for t in tasks}
for arm, psha in want_sha.items():
    facts = pathlib.Path(f"{prefix}-{arm}") / "facts"
    if not facts.is_dir():
        sys.exit(f"missing {facts}")
    actual_dirs = {d.name for d in facts.iterdir() if d.is_dir()}
    if actual_dirs != want_dirs:
        sys.exit(f"{facts}: task dirs mismatch ({len(actual_dirs)} vs {len(want_dirs)})")
    arm_calls = 0
    arm_non_end = 0
    for t in tasks:
        run_dir = facts / f"llf-metaworld-{t}-v2" / "run_01"
        try:
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            m = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            c = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
        except Exception as e:
            sys.exit(f"{run_dir}: unreadable ({e})")
        if s.get("finished_normally") is not True or s.get("seed") != 401:
            sys.exit(f"{run_dir}: pilot episode not finished on seed 401")
        if m.get("code_commit") != commit or m.get("backend") != "anthropic" or m.get("feedback_program_sha") != psha:
            sys.exit(f"{run_dir}: metadata mismatch")
        if c.get("fake") is not False:
            sys.exit(f"{run_dir}: fake client in real run")
        calls = int(c.get("calls") or 0)
        stops = c.get("stop_reasons") or {}
        arm_calls += calls
        arm_non_end += sum(int(v) for k, v in stops.items() if k != "end_turn")
    if arm_calls <= 0 or (arm_non_end / arm_calls) > 0.05:
        sys.exit(f"{arm}: non-end_turn share {arm_non_end}/{arm_calls} > 0.05")

ledger_dir = budget_root / "ledger"
if not ledger_dir.is_dir():
    sys.exit("missing ledger directory")
C = 0.0
for lf in sorted(ledger_dir.glob("*.jsonl")):
    for line in lf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("fake"):
            continue
        val = float(row.get("cost_usd", 0.0))
        if not math.isfinite(val) or val < 0:
            sys.exit(f"corrupt ledger cost in {lf}")
        C += val
if C >= 20.0:
    sys.exit(f"pilot ledger cost C={C:.2f} >= 20.00")
if mode == "full20" and 20.0 * C > 180.0:
    sys.exit(f"full20 blocked: 20*C = {20*C:.2f} > 180.00 (C={C:.2f})")
if mode == "full5" and (20.0 * C <= 180.0 or 5.0 * C > 180.0):
    sys.exit(f"full5 blocked: C={C:.2f}, 20*C={20*C:.2f}, 5*C={5*C:.2f}")
print(f"pilot gate ok: 54 finished episodes, C={C:.4f} USD, 20*C={20*C:.2f} USD")
PY
      if [ "$MODE" = full20 ]; then SEEDS="$SEEDS_20"; else SEEDS="$SEEDS_5"; fi
      LIMIT="$TOTAL_LIMIT_USD"
    fi ;;
  *) fail "usage: submit_claude_eval.sh check|dry|pilot|full20|full5" ;;
esac

mkdir -p "$ROOT/claude_eval/logs"
submitted=()
for pair in "gen0 feedback_mw.py" "gen1 feedback_mw_gen1.py"; do
  read -r arm prog <<< "$pair"
  cmd=(sbatch --parsable --job-name="tlf-claude-$arm$SUFFIX" --cpus-per-task="$WORKERS"
       --export="HOME,PATH,USER,RUNS_ROOT=$PREFIX-$arm,TASKS=$TASKS,SEEDS=$SEEDS,FEEDBACK_PROGRAM=$prog,CODE_COMMIT=$CODE_COMMIT,BUDGET_USD=$LIMIT,BUDGET_ROOT=$BUDGET_ROOT,WORKERS=$WORKERS,EFFORT=$EFFORT,MODEL=$MODEL,FAKE=$FAKE"
       claude_eval/run_claude_eval.sbatch)
  if [ "${PRINT_ONLY:-0}" = "1" ]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    if ! jid=$("${cmd[@]}"); then
      for prev in "${submitted[@]}"; do scancel "$prev" 2>/dev/null || true; done
      fail "sbatch failed for $arm; cancelled earlier submitted jobs (${submitted[*]:-none})"
    fi
    submitted+=("$jid")
    echo "submitted $arm job $jid"
  fi
done
echo "mode $MODE: 2 jobs, seeds $SEEDS, limit $LIMIT USD under $BUDGET_ROOT"
