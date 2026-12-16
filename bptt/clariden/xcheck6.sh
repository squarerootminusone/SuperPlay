#!/bin/bash
# xcheck6.sh RUNS: fidelity at matched simulated time (tools/fidelity.py, one model per process) and the gradient check
# of a contact without a force jump at onset (task.obj_solimp d0 = 0).
X=$HP_ROOT/runs/xcheck6; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
[ -d $run ] || { echo "no run $run"; exit 1; }
F="timeout 1500 python tools/fidelity.py"
rp() {  # gpu name sets...
  local g=$1 nm=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g $F replay $run $X $nm --set "$@" 2>&1 | tail -1
}
sw() {  # gpu tag sets...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 1800 python tools/swcheck.py $run $X/sw180 --tag $t --taylor 0 --points 11 --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -1 | cut -c1-1400
  echo "sw $t done $(date +%T)"
}
SOFT="task.obj_solimp=0,0.95,0.001,0.5,2"
V="task.jump=1 task.jump_value=true task.jump_onset=true"
echo "== start $(date +%T)"
CUDA_VISIBLE_DEVICES=0 $F record $run $X 2>&1 | tail -1
( rp 0 ref32 task.refine=32; rp 0 plain task.calls=false; rp 0 refine2 task.refine=2; rp 0 refine4 task.refine=4;
  rp 0 refine8 task.refine=8; rp 0 refine16 task.refine=16 ) &
( rp 1 adapt2 task.adapt=2; rp 1 adapt4 task.adapt=4; rp 1 adapt8 task.adapt=8; rp 1 soft $SOFT;
  rp 1 soft_ref32 $SOFT task.refine=32; rp 1 soft_r4 $SOFT task.refine=4 ) &
( rp 2 val_lin_on $V; rp 2 val_loc_on $V task.jump_local=true; rp 2 val_f8_on $V task.jump_local=true task.jump_fine=8;
  sw 2 soft $SOFT ) &
( sw 3 plain11 task.calls=false; sw 3 soft_r4 $SOFT task.refine=4 ) &
wait
python tools/fidelity.py compare $X plain:ref32 refine2:ref32 refine4:ref32 refine8:ref32 refine16:ref32 \
  adapt2:ref32 adapt4:ref32 adapt8:ref32 val_lin_on:ref32 val_loc_on:ref32 val_f8_on:ref32 \
  soft:soft_ref32 soft_r4:soft_ref32 soft:ref32 soft_ref32:ref32 2>&1 | tail -15
echo "XCHECK6_DONE $(date +%T)"
