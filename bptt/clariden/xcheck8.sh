#!/bin/bash
# xcheck8.sh RUNS: the event-split gradient check with its full log (GPU 0), and the soft-onset policies of round a8
# scored in the default physics (task.obj_solimp empty; GPUs 1-3).
X=$HP_ROOT/runs/xcheck8; mkdir -p $X
run=$HP_ROOT/runs/$1/a180_b16_s0
echo "== start $(date +%T)"
( CUDA_VISIBLE_DEVICES=0 JAX_TRACEBACK_FILTERING=off timeout 1500 python tools/swcheck.py $run $X/sw180 --tag split1 --taylor 0 --points 11 \
    --set task.split=1 > $X/sw_split1.log 2>&1; tail -1 $X/sw_split1.log | cut -c1-1400; grep -m3 -i "error" $X/sw_split1.log | cut -c1-400;
  echo "sw split1 done $(date +%T)" ) &
i=0
for d in $HP_ROOT/runs/a8/a180_*_s[0-9]; do
  g=$((1 + i % 3)); i=$((i + 1))
  echo "$g $d"
done > $X/evals.txt
for g in 1 2 3; do
  ( awk -v g=$g '$1 == g {print $2}' $X/evals.txt | while read -r d; do
      CUDA_VISIBLE_DEVICES=$g timeout 600 python tools/evalrun.py $d --protocol configs/eval_engine.toml --set task.obj_solimp= \
        --suffix default 2>&1 | tail -1 | cut -c1-200 | sed "s|^|$(basename $d) |"
    done ) &
done
wait
echo "XCHECK8_DONE $(date +%T)"
