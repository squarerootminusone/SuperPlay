#!/bin/bash
# xcheck3.sh RUNS: checks of task.jump_local (the switch-time term dated by the gap's exact local second-order model).
# GPU 0: tools/localcheck.py (integration against MuJoCo, forward-mode derivatives against differences, a five-step
# gradient), then a 60-s training smoke. GPUs 1-3: direct gradient check (tools/swcheck.py) at 180 degree goals on
# runs/RUNS/a180_b16_s0 with the local model, uncapped, scale 0.1 and rate floor 0.2 (compare runs/xcheck2).
X=$HP_ROOT/runs/xcheck3; mkdir -p $X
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
  CUDA_VISIBLE_DEVICES=$g timeout 900 nablapo-train configs/bptt.toml --out $X/t_$n --set $B "$@" > $X/t_$n.log 2>&1 < /dev/null || echo "TRAIN_FAILED $n"
  echo "train $n: $(grep -c update_s $X/t_$n/log.jsonl 2>/dev/null) log rows, $(grep compiled $X/t_$n.log)"
}
echo "== start $(date +%T)"
( CUDA_VISIBLE_DEVICES=0 timeout 900 python tools/localcheck.py 2>&1 | tail -3; echo "localcheck done $(date +%T)"
  train 0 jl task.jump=1 task.jump_local=true; train 0 jl_s01 task.jump=1 task.jump_local=true task.jump_scale=0.1 ) &
( sw 1 jl 0 task.jump=1 task.jump_local=true ) &
( sw 2 jl_s01 0 task.jump=1 task.jump_local=true task.jump_scale=0.1 ) &
( sw 3 jl_v02 0 task.jump=1 task.jump_local=true task.jump_vmin=0.2 ) &
wait
echo "XCHECK3_DONE $(date +%T)"
