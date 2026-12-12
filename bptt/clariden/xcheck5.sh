#!/bin/bash
# xcheck5.sh RUNS: fidelity at matched simulated time, and the gradient check of the value-carrying switch correction.
# GPU 0: tools/fidelity.py, uniform refinement and adaptive substeps against a 32x finer reference.
# GPU 1: tools/fidelity.py, the value-carrying correction (contact acts from its dated start) with the time from the
#   gap line, the exact local model, 8 and 64 fine steps; onset only, and with releases.
# GPUs 2-3: direct gradient check (tools/swcheck.py) at 180 degree goals of the value-carrying variants.
X=$HP_ROOT/runs/xcheck5; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
[ -d $run ] || { echo "no run $run"; exit 1; }
sw() {  # gpu tag sets...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 2400 python tools/swcheck.py $run $X/sw180 --tag $t --taylor 0 --points 11 --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -2
  echo "sw $t done $(date +%T)"
}
fid() {  # gpu tag variants...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 2400 python tools/fidelity.py $run $X --tag $t --variants "$@" 2>&1 | grep -v "^FIDELITY_OK" | tail -14
  echo "fidelity $t done $(date +%T)"
}
V="task.jump=1,task.jump_value=true"
echo "== start $(date +%T)"
( fid 0 steps refine2=task.refine=2 refine4=task.refine=4 refine8=task.refine=8 refine16=task.refine=16 \
      adapt2=task.adapt=2 adapt4=task.adapt=4 adapt8=task.adapt=8 ) &
( fid 1 value val_lin_on=$V,task.jump_onset=true val_loc_on=$V,task.jump_onset=true,task.jump_local=true \
      val_f8_on=$V,task.jump_onset=true,task.jump_local=true,task.jump_fine=8 \
      val_f64_on=$V,task.jump_onset=true,task.jump_local=true,task.jump_fine=64 \
      val_f64=$V,task.jump_local=true,task.jump_fine=64 ) &
( sw 2 val_f8_on task.jump=1 task.jump_value=true task.jump_onset=true task.jump_local=true task.jump_fine=8; \
  sw 2 val_lin_on task.jump=1 task.jump_value=true task.jump_onset=true ) &
( sw 3 val_loc_on task.jump=1 task.jump_value=true task.jump_onset=true task.jump_local=true; \
  sw 3 neu_f64_on task.jump=1 task.jump_onset=true task.jump_local=true task.jump_fine=64 ) &
wait
echo "XCHECK5_DONE $(date +%T)"
