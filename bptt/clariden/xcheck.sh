#!/bin/bash
# xcheck.sh RUNS: checks of this branch's engine patch (forest_engine.hscale) and task options on one node with four
# GPUs, then the direct gradient check (tools/swcheck.py) on the b16_s0 runs of runs/RUNS (90 and 180 degrees).
X=$HP_ROOT/runs/xcheck; mkdir -p $X
echo "== hscale build + dump $(date +%T)"
CUDA_VISIBLE_DEVICES=0 DK_HSCALE=1 python tools/hscheck.py dump $X/hs1.npz --refine 1 2>&1 | tail -3
( CUDA_VISIBLE_DEVICES=0 DK_HSCALE=0 python tools/hscheck.py dump $X/plain1.npz --refine 1 2>&1 | tail -2 ) &
( CUDA_VISIBLE_DEVICES=1 DK_HSCALE=1 python tools/hscheck.py dump $X/hs4.npz --refine 4 2>&1 | tail -2 ) &
( CUDA_VISIBLE_DEVICES=2 DK_HSCALE=0 python tools/hscheck.py dump $X/plain4.npz --refine 4 2>&1 | tail -2 ) &
wait
echo "== compare $(date +%T)"
python tools/hscheck.py compare $X/plain1.npz $X/hs1.npz $X/hs4.npz $X/plain4.npz 2>&1 | tail -40
echo "== training smokes, 90 s each $(date +%T)"
B="learner.actor.norm=ln1p learner.critic.norm=ln1p learner.window.remat=false task.goal_angle_min=90 task.goal_angle_max=90 run.hours=0.025 eval.every=25 run.ckpt_every=25 run.log_every=10"
train() {  # gpu name sets...
  local g=$1 n=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g nablapo-train configs/bptt.toml --out $X/t_$n --set $B "$@" > $X/t_$n.log 2>&1 < /dev/null || echo "TRAIN_FAILED $n"
  echo "train $n: $(grep -c update_s $X/t_$n/log.jsonl 2>/dev/null) log rows, $(tail -1 $X/t_$n.log | cut -c1-200)"
}
( train 0 calls task.calls=true; train 0 jump3 task.jump=3 ) &
( train 1 adapt2 task.adapt=2; train 1 adapt4_jump3 task.adapt=4 task.jump=3 ) &
( train 2 adapt4 task.adapt=4; train 2 plain ) &
( train 3 jump1 task.jump=1; train 3 refine4 task.refine=4 ) &
wait
echo "== direct gradient check $(date +%T)"
for ang in 90 180; do
  run=$HP_ROOT/runs/$1/a${ang}_b16_s0
  [ -d $run ] || { echo "no run $run"; continue; }
  sw() {  # gpu tag sets...
    local g=$1 t=$2; shift 2
    CUDA_VISIBLE_DEVICES=$g python tools/swcheck.py $run $X/sw$ang --tag $t --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -2
  }
  ( sw 0 plain task.calls=false; sw 0 jump1 task.jump=1 ) &
  ( sw 1 jump3 task.jump=3; sw 1 calls task.calls=true ) &
  ( sw 2 adapt4 task.adapt=4; sw 2 refine4 task.refine=4 ) &
  ( sw 3 adapt4_jump3 task.adapt=4 task.jump=3; sw 3 adapt2 task.adapt=2 ) &
  wait
done
echo "XCHECK_DONE $(date +%T)"
