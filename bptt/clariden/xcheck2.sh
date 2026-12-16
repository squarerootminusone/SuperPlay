#!/bin/bash
# xcheck2.sh RUNS: direct gradient check (tools/swcheck.py) at 180 degree goals on runs/RUNS/a180_b16_s0, for plain,
# uniform /4, adaptive /2 and the switch-time term with its a3 settings; on GPU 3 a 60-s timing smoke of the
# switch-time term with the body frames carried through the substep scan (this commit).
X=$HP_ROOT/runs/xcheck2; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
[ -d $run ] || { echo "no run $run"; exit 1; }
sw() {  # gpu tag taylor sets...
  local g=$1 t=$2 ty=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g timeout 1500 python tools/swcheck.py $run $X/sw180 --tag $t --taylor $ty --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -2
  echo "sw $t done $(date +%T)"
}
B="learner.actor.norm=ln1p learner.critic.norm=ln1p task.goal_angle_min=180 task.goal_angle_max=180 run.hours=0.0167 eval.every=25 run.ckpt_every=1000 run.log_every=10"
train() {  # gpu name sets...
  local g=$1 n=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 600 nablapo-train configs/bptt.toml --out $X/t_$n --set $B "$@" > $X/t_$n.log 2>&1 < /dev/null || echo "TRAIN_FAILED $n"
  echo "train $n: $(grep -c update_s $X/t_$n/log.jsonl 2>/dev/null) log rows, $(grep compiled $X/t_$n.log)"
}
echo "== start $(date +%T)"
( sw 0 plain 1e-4 task.calls=false; sw 0 jump1_s01 0 task.jump=1 task.jump_scale=0.1 ) &
( sw 1 refine4 0 task.refine=4; sw 1 jump1_v02 0 task.jump=1 task.jump_vmin=0.2 ) &
( sw 2 adapt2 0 task.adapt=2; sw 2 jump1 0 task.jump=1 ) &
( train 3 jump1 task.jump=1; train 3 jump3 task.jump=3; train 3 calls task.calls=true; sw 3 jump1_v1 0 task.jump=1 task.jump_vmin=1.0 ) &
wait
echo "XCHECK2_DONE $(date +%T)"
