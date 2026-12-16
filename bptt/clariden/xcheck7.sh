#!/bin/bash
# xcheck7.sh RUNS: event-split substeps (task.split): tools/splitcheck.py, fidelity against the 32x finer reference of
# runs/xcheck6 (same start and actions), direct gradient checks; gradient checks of two more soft-onset settings.
X=$HP_ROOT/runs/xcheck7; X6=$HP_ROOT/runs/xcheck6; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
sw() {  # gpu tag sets...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 1800 python tools/swcheck.py $run $X/sw180 --tag $t --taylor 0 --points 11 --set "$@" 2>&1 | grep -v "^SWCHECK_OK" | tail -1 | cut -c1-1400
  echo "sw $t done $(date +%T)"
}
rp() { local g=$1 nm=$2; shift 2; CUDA_VISIBLE_DEVICES=$g timeout 1500 python tools/fidelity.py replay $run $X6 $nm --set "$@" 2>&1 | tail -1; }
echo "== start $(date +%T)"
( CUDA_VISIBLE_DEVICES=0 timeout 900 python tools/splitcheck.py 2>&1 | tail -2; echo "splitcheck done $(date +%T)"
  rp 0 split1 task.split=1; rp 0 split3 task.split=3
  python tools/fidelity.py compare $X6 split1:ref32 split3:ref32 plain:ref32 2>&1 | tail -3 ) &
( sw 1 split1 task.split=1 ) &
( sw 2 split3 task.split=3 ) &
( sw 3 soft_w2 task.obj_solimp=0,0.95,0.002,0.5,2; sw 3 soft_d05 task.obj_solimp=0.5,0.95,0.001,0.5,2 ) &
wait
echo "XCHECK7_DONE $(date +%T)"
