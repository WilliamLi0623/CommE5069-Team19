#!/bin/zsh
# llm_queue.sh <gemini|qwen|ollama tag> <task> ... : the full condition grid for each task, one condition at a time, on evaluation
# seeds 101-130, into runs_<task>_mw_<mode>_<model> (mode: action, direction, facts with feedback_mw.py, and
# original = the env's own feedback and instruction). Skips finished episodes, so it can be stopped and re-launched.
#   gemini: keys from the env var GEMINI_KEYS (comma or space separated; never written to a file or printed). When a
#           condition makes no progress (daily quota) it moves to the next key; when every key fails it waits an hour.
#   qwen:   qwen2.5:7b on the local Ollama server; any other argument is an Ollama tag (e.g. qwen3.5:9b, folder suffix
#           qwen3.5-9b). Env var THINK=on|off is passed as --think (thinking models). A crashed condition is retried
#           up to 3 times.
# Log one line per condition to stdout; the runner's own output goes to logs/llm_queue_<model>.log.
cd "${0:A:h}"
PY=/opt/anaconda3/envs/LLF-Bench/bin/python
MODEL=$1; shift
N=30; SEED0=101
if [ "$MODEL" = gemini ]; then
  [ -z "$GEMINI_KEYS" ] && { echo "GEMINI_KEYS is not set"; exit 1; }
  KEYS=(${=GEMINI_KEYS//,/ }); SUF=gemini-3.5-flash-lite; MA=(--backend gemini)
else
  [ "$MODEL" = qwen ] && TAG=qwen2.5:7b || TAG=$MODEL
  SUF=${TAG//:/-}; MA=(--backend ollama --model $TAG); [ -n "$THINK" ] && MA+=(--think $THINK)
fi
mkdir -p logs; LOG=logs/llm_queue_$SUF.log
done_n(){ ls $1/*/run_*/summary.json 2>/dev/null | wc -l | tr -d ' '; }
ki=1
for t in "$@"; do
  for mode in action direction facts original; do
    R=runs_${t}_mw_${mode}_$SUF
    if [ $mode = original ]; then FA=(); else FA=(--feedback_program feedback_mw.py --fb_level $mode --instruction program); fi
    fails=0
    while [ $(done_n $R) -lt $N ]; do
      before=$(done_n $R)
      if [ "$MODEL" = gemini ]; then
        GEMINI_API_KEY=${KEYS[$ki]} $PY optimize_meta.py $MA --env_names $t --n_runs $N --seed_start $SEED0 --no_display \
          $FA --runs_root $R >> $LOG 2>&1 < /dev/null
      else
        $PY optimize_meta.py $MA --env_names $t --n_runs $N --seed_start $SEED0 --no_display $FA --runs_root $R \
          >> $LOG 2>&1 < /dev/null
      fi
      [ $(done_n $R) -gt $before ] && { fails=0; continue; }
      fails=$((fails + 1))
      if [ "$MODEL" = gemini ]; then
        ki=$(( ki % ${#KEYS} + 1 ))                       # no progress: next key
        if [ $fails -ge ${#KEYS} ]; then echo "$(date '+%m-%d %H:%M') $R: every key failed, waiting 1 h"; sleep 3600; fails=0; fi
      elif [ $fails -ge 3 ]; then
        echo "$(date '+%m-%d %H:%M') $R: no progress after 3 tries, skipped"; break
      fi
    done
    echo "$(date '+%m-%d %H:%M') $R: $(done_n $R)/$N episodes, $(grep -h '"success": true' $R/*/run_*/summary.json 2>/dev/null | wc -l | tr -d ' ') successes"
  done
done
echo "$(date '+%m-%d %H:%M') queue finished"
