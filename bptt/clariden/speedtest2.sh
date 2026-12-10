#!/bin/bash
# speedtest2.sh TAG: the training update alone or four at once on the node, with the engine's default sm_90 build
# (base) and with the wide Cholesky solve switched on (fast = DK_FOREST_CHOL_WIDE=1), and at 4,096 environments.
T=$HP_ROOT/runs/${1:-speedtest2}; mkdir -p $T
train() {  # train NAME GPU "VAR=VALUE ..." "config changes" [command prefix]
  local name=$1 gpu=$2 envs=$3 sets=$4 pre=$5
  ( export CUDA_VISIBLE_DEVICES=$gpu
    for kv in $envs; do export "$kv"; done
    $pre nablapo-train configs/bptt.toml --out $T/$name --set run.hours=0.012 run.updates=100000 \
      learner.window.remat=false eval.every=1000000 run.ckpt_every=1000000 run.log_every=10 \
      task.goal_angle_min=90 task.goal_angle_max=90 $sets > $T/$name.log 2>&1 < /dev/null
    python - $T/$name/log.jsonl $name <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"update"')]
us = [r["update_s"] for r in rows[len(rows) // 3:]]
print("== %s: %d logged, median update %.1f ms" % (sys.argv[2], len(rows), 1e3 * st.median(us)))
PY
  )
}
BIG="learner.num_envs=4096 learner.targets.batch=16384"
echo "--- 1 one training alone on the node"
train solo_base 0 "" ""
echo "--- 2 four at once: GPUs 0, 1 as in the rounds; GPUs 2, 3 pinned to their own CPU"
train par_base0 0 "" "" &
train par_base1 1 "" "" &
train par_bound2 2 "" "" "taskset -c 144-215" &
train par_bound3 3 "" "" "taskset -c 216-287" &
wait
echo "--- 3 four at once with the wide solve"
for g in 0 1 2 3; do train par_fast$g $g "DK_FOREST_CHOL_WIDE=1" "" & done
wait
echo "--- 4 alone with the wide solve; then 4,096 environments, base and wide (two at once)"
train solo_fast 0 "DK_FOREST_CHOL_WIDE=1" ""
train big_base 0 "" "$BIG" &
train big_fast 1 "DK_FOREST_CHOL_WIDE=1" "$BIG" &
wait
echo "SPEEDTEST2_DONE $(date +%T)"
