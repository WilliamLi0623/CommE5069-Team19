#!/bin/zsh
# mw_build.sh <task> : play -> analyze -> 2 program-guided rounds -> analyze -> checks without an LLM.
# Play seeds: explore 1000-1399, contact-pose probes (contact families) 5000-5399, push-strength probes (every contact family) 6000-6399, round1 3000-3199, round2 4000-4199,
# extra exploration 7000-8199, approach probes (grasp / insert) 9500-9799, grasp exploration (push) 9800-10199,
# hold-plan rounds (push) 10200-10399 / 10400-10599, tool contact-pose probes 10600-10999, tool strength probes 11000-11399, late strength probes 11400-11799, round 3 11800-11999, start-pose probes 15000-16199 (START_SEEDS; 1200 per task; handle-pull-side 16200, lever-pull 17400 when run by hand), near-success exploration 8200-9399 (only while the target is not learned).
# analyze_mw also reads play_data/<env>/ (older play of the same task) where it exists. Checks use tuning seeds 31-100 (never 1-30).
# Writes knowledge_mw/<env>.json, play_mw/<env>/, and mw_results/<task>.txt
t=$1; PY=/opt/anaconda3/envs/LLF-Bench/bin/python; START_SEEDS=${START_SEEDS:-15000}; E=llf-metaworld-$t-v2; R=mw_results/$t.txt
mkdir -p mw_results; : > $R
log(){ echo "$(date '+%m-%d %H:%M') $*" >> $R; }
check(){ $PY eval_feedback_oracle.py --no_expert --program feedback_mw.py --env_name $E --seeds 31-100 --noise $1 2>&1 | grep "^program\|Error:" | tail -1; }
$PY mw_play.py --env $t --episodes 400 --seed_start 1000 --tag explore >/dev/null 2>&1; log "explore done"
$PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"
# too few successes to learn the target (e.g. assembly: ~0.4% of random episodes): explore near the ones found
for k in 1 2 3; do
  $PY -c "import json,sys; sys.exit(0 if json.load(open('knowledge_mw/$E.json'))['target'].get('axes') else 1)" 2>/dev/null && break
  $PY mw_play.py --env $t --episodes 400 --seed_start $((8200+400*(k-1))) --tag near_success$k --near_success >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "near-success exploration $k done"
done
fam=$($PY -c "import mw_tasks; print(mw_tasks.TASKS['$E']['family'])")
# push: also explore grasping, so a hold-and-carry-low plan can be learned and compared with pushing in guided play
# (push-back: the puck followed open fingers only toward -y; held, it followed every way)
if [[ $fam == (push|press|linear|rotate) ]]; then
  $PY mw_play.py --env $t --explorer grasp --episodes 400 --seed_start 9800 --tag explore_grasp >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "grasp exploration done"
fi
# grasp / insert: approach probes once the target and the grasp are known (sides of the target drawn uniformly;
# play never brought basketball's ball in from above, so the side test could not see it)
fam=$($PY -c "import mw_tasks; print(mw_tasks.TASKS['$E']['family'])")
if [[ $fam == (grasp|insert) ]] && $PY -c "import json,sys; K=json.load(open('knowledge_mw/$E.json')); sys.exit(0 if K['target'].get('axes') and K['grasp'].get('best_target_dz') is not None else 1)" 2>/dev/null; then
  $PY mw_play.py --env $t --probe approach --episodes 300 --seed_start 9500 --tag approach >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "approach probes done"
fi
# contact families: uniform contact-pose probes once the target is known (exploration alone found button-press's pose
# only by luck: a 24-move cell, 0/70)
fam=$($PY -c "import mw_tasks; print(mw_tasks.TASKS['$E']['family'])")
if [[ $fam == (push|press|linear|rotate) ]] && $PY -c "import json,sys; sys.exit(0 if json.load(open('knowledge_mw/$E.json'))['target'].get('axes') else 1)" 2>/dev/null; then
  $PY mw_play.py --env $t --probe pose --episodes 400 --seed_start 5000 --tag pose >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "pose probes done"
fi
# strength probes for every contact family (only 2 command bins from the pose probes left drawer-close's push too short:
# 18/70)
if [[ $fam == (push|press|linear|rotate) ]] && $PY -c "import json,sys; sys.exit(0 if json.load(open('knowledge_mw/$E.json')).get('contact', {}).get('along') is not None else 1)" 2>/dev/null; then
  $PY mw_play.py --env $t --probe strength --episodes 400 --seed_start 6000 --tag strength >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "strength probes done"
fi
# tool: contact-pose probes with the held tool, then strength probes from the learned tool pose (stick-pull: random
# pokes with the stick reached the target once in 800 episodes; no tool pose or strength could be learned)
if [[ $fam == tool ]] && $PY -c "import json,sys; K=json.load(open('knowledge_mw/$E.json')); sys.exit(0 if K['target'].get('axes') and K['grasp'].get('best_target_dz') is not None else 1)" 2>/dev/null; then
  $PY mw_play.py --env $t --probe tool_pose --episodes 400 --seed_start 10600 --tag tool_pose >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "tool pose probes done"
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('knowledge_mw/$E.json'))['contact'].get('along') is not None else 1)" 2>/dev/null; then
    $PY mw_play.py --env $t --probe tool_strength --episodes 400 --seed_start 11000 --tag strength_tool >/dev/null 2>&1
    $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "tool strength probes done"
  fi
fi
log "check after explore: $(check 0)"
for r in 1 2; do
  if FEEDBACK_PLAN=contact $PY -c "import feedback_mw as m; m.make_spec('$E',30)" >/dev/null 2>&1; then
    FEEDBACK_PLAN=contact $PY mw_play.py --env $t --program feedback_mw.py --noise 0.02 --episodes 200 --seed_start $((r+2))000 --tag mw_round$r >/dev/null 2>&1
  else
    $PY mw_play.py --env $t --episodes 200 --seed_start $((r+2))000 --tag explore_extra$r >/dev/null 2>&1
  fi
  if [[ $fam == (push|press|linear|rotate) ]] && FEEDBACK_PLAN=hold $PY -c "import feedback_mw as m; m.make_spec('$E',30)" >/dev/null 2>&1; then
    FEEDBACK_PLAN=hold $PY mw_play.py --env $t --program feedback_mw.py --noise 0.02 --episodes 200 --seed_start $((10000+200*r)) --tag mw_hold_round$r >/dev/null 2>&1
  fi
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"
  log "round $r done"
done
# the contact pose was learned only from the rounds (window-close): the strength probes need it, so run them now
if [[ $fam == (push|press|linear|rotate) ]] && $PY -c "import json,sys; K=json.load(open('knowledge_mw/$E.json')); sys.exit(0 if K.get('contact', {}).get('along') is not None and not (K.get('strength') or {}).get('best_cmd') else 1)" 2>/dev/null; then
  $PY mw_play.py --env $t --probe strength --episodes 400 --seed_start 11400 --tag strength_late >/dev/null 2>&1
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "late strength probes done"
  if FEEDBACK_PLAN=contact $PY -c "import feedback_mw as m; m.make_spec('$E',30)" >/dev/null 2>&1; then
    FEEDBACK_PLAN=contact $PY mw_play.py --env $t --program feedback_mw.py --noise 0.02 --episodes 200 --seed_start 11800 --tag mw_round3 >/dev/null 2>&1
    $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "round 3 done"
  fi
fi
# start-pose probes (contact families, only if the program still fails clean episodes): one trial per episode from
# rest, candidates = best cells of the pose-from-moves table + uniform + baseline, then 3 rounds around the best
# neighbourhoods; analyze_mw.learn_start_pose adopts a pose only if it beats the baseline statistically
# (handle-pull 0 -> 100/100: the pose from moves landed on top of the grip bar)
c0=$(check 0)
if [[ $fam == (push|press|linear|rotate) ]] && [[ $c0 != *"success 70/70"* && $c0 != *"success 69/70"* ]]; then
  for k in 1 2 3 4; do
    $PY mw_play.py --env $t --probe start --episodes 300 --seed_start $((START_SEEDS+300*(k-1))) --tag start$k >/dev/null 2>&1
  done
  $PY analyze_mw.py --env $t > /dev/null 2>&1 || log "analyze failed"; log "start-pose probes done"
fi
log "final check noise 0: $(check 0)"
log "final check noise 0.02: $(check 0.02)"
cp knowledge_mw/${E}_report.txt mw_results/${t}_report.txt 2>/dev/null
log "DONE"
