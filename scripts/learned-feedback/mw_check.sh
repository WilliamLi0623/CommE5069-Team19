#!/bin/zsh
# mw_check.sh <task> : re-analyze existing play, then checks without an LLM (tuning seeds 31-100) + level check (31-50).
t=$1; PY=/opt/anaconda3/envs/LLF-Bench/bin/python; E=llf-metaworld-$t-v2; R=mw_results/${t}_check.txt
$PY analyze_mw.py --env $t > /dev/null 2>&1 || { echo "analyze failed" > $R; exit 1; }
cp knowledge_mw/${E}_report.txt mw_results/${t}_report.txt
c(){ $PY eval_feedback_oracle.py --no_expert --program feedback_mw.py --env_name $E --seeds 31-100 --noise $1 2>&1 | grep "^program\|Error:" | tail -1; }
{ echo "noise 0   : $(c 0)"; echo "noise 0.02: $(c 0.02)"
  echo "levels    : $($PY check_levels.py --program feedback_mw.py --env_name $E --seeds 31-50 2>&1 | grep -v -i warn | grep "problems\|Error" | tail -1)"; } > $R
