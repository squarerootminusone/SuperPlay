#!/bin/bash
# xcheck9.sh RUNS: event-split after the tracer fix: tools/splitcheck.py and the gradient check (GPU 0, logged);
# the soft-onset policies of round a9 (seeds 3-8) scored in the default physics (GPUs 1-3).
X=$HP_ROOT/runs/xcheck9; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
echo "== start $(date +%T)"
( CUDA_VISIBLE_DEVICES=0 timeout 600 python tools/splitcheck.py 2>&1 | tail -1 | cut -c1-900
  for t in 1 3; do
    CUDA_VISIBLE_DEVICES=0 timeout 1200 python tools/swcheck.py $run $X/sw180 --tag split$t --taylor 0 --points 11 \
      --set task.split=$t > $X/sw_split$t.log 2>&1; tail -1 $X/sw_split$t.log | cut -c1-1400; grep -m2 "Error" $X/sw_split$t.log | cut -c1-300
  done; echo "split done $(date +%T)" ) &
i=0
for d in $HP_ROOT/runs/a9/a180_soft*_s[0-9]; do g=$((1 + i % 3)); i=$((i + 1)); echo "$g $d"; done > $X/evals.txt
for g in 1 2 3; do
  ( awk -v g=$g '$1 == g {print $2}' $X/evals.txt | while read -r d; do
      CUDA_VISIBLE_DEVICES=$g timeout 600 python tools/evalrun.py $d --protocol configs/eval_engine.toml --set task.obj_solimp= \
        --suffix default 2>&1 | tail -1 | cut -c1-120 | sed "s|^|$(basename $d) |"
    done ) &
done
wait
echo "XCHECK9_DONE $(date +%T)"
