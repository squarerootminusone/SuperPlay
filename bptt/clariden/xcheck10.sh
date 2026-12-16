#!/bin/bash
# xcheck10.sh RUNS: the exact saltation term (task.jump_exact: onsets only, the force jump at gap zero, no grazing cap)
# in the gradient check against the plain gradient and my earlier term, then the sign of each correction against the
# measured residual (tools/corrsign.py).
X=$HP_ROOT/runs/xcheck10; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
[ -d $run ] || { echo "no run $run"; exit 1; }
sw() {  # gpu tag sets...
  local g=$1 t=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g timeout 1500 python tools/swcheck.py $run $X --tag $t --taylor 0 --points 11 --set "$@" \
    > $X/sw_$t.log 2>&1; grep -v "^SWCHECK_OK" $X/sw_$t.log | tail -1 | cut -c1-1400
  echo "sw $t done $(date +%T)"
}
echo "== start $(date +%T)"
( sw 0 plain task.calls=false; sw 0 jump1 task.jump=1 ) &
( sw 1 onset task.jump=1 task.jump_onset=true
  # the soft-onset arm runs of round a14 scored in the default physics
  for d in $HP_ROOT/runs/a14/a180_arm_soft16_w2_s[0-9]; do
    CUDA_VISIBLE_DEVICES=1 timeout 600 python tools/evalrun.py $d --protocol configs/eval_engine.toml --set task.obj_solimp= \
      --suffix default 2>&1 | tail -1 | cut -c1-160 | sed "s|^|$(basename $d) |"
  done ) &
( sw 2 exact task.jump=1 task.jump_exact=true ) &
( DK_HSCALE=1 sw 3 exact_f64 task.jump=1 task.jump_exact=true task.jump_local=true task.jump_fine=64 ) &
wait
for t in jump1 onset exact exact_f64; do
  [ -f $X/swcheck_$t.npz ] && python tools/corrsign.py $X/swcheck_plain.npz $X/swcheck_$t.npz
done
echo "XCHECK10_DONE $(date +%T)"
