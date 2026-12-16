#!/bin/bash
# xcheck4.sh RUNS: contact-time benchmark and the switch-time term with exact times.
# GPU 0: tools/ctime.py on runs/RUNS/a180_b16_s0 (switches dated by every predictor against a 256-step re-simulation),
#   at two start steps. GPUs 1-3: direct gradient check (tools/swcheck.py) at 180 degree goals with the switch time
#   from a fine re-simulation (task.jump_fine): 64 steps with the exact local gap slope (scale 1 and 0.1), 64 steps
#   with the linear slope, 8 steps with the local slope (compare runs/xcheck2 plain / jump1 and runs/xcheck3).
X=$HP_ROOT/runs/xcheck4; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
[ -d $run ] || { echo "no run $run"; exit 1; }
sw() {  # gpu tag sets...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 2400 python tools/swcheck.py $run $X/sw180 --tag $t --taylor 0 --points 11 --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -2
  echo "sw $t done $(date +%T)"
}
ct() {  # gpu tag args...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 2400 python tools/ctime.py $run $X --tag $t "$@" 2>&1 | grep -v "^CTIME_OK" | tail -3
  echo "ctime $t done $(date +%T)"
}
echo "== start $(date +%T)"
( ct 0 t40 --t0 40; ct 0 t80 --t0 80 --seed 6 ) &
( sw 1 jf64_loc task.jump=1 task.jump_local=true task.jump_fine=64; sw 1 jf8_loc task.jump=1 task.jump_local=true task.jump_fine=8 ) &
( sw 2 jf64_lin task.jump=1 task.jump_fine=64 ) &
( sw 3 jf64_loc_s01 task.jump=1 task.jump_local=true task.jump_fine=64 task.jump_scale=0.1 ) &
wait
echo "XCHECK4_DONE $(date +%T)"
