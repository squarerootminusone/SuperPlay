#!/bin/bash
# gradstat.sh LIST: tools/gradstat.py for the runs listed in clariden/LIST ("<gpu> <run under runs/> [arguments]"),
# the lines of one GPU in order. Output in runs/gradstat/<run name>.
R=$HP_ROOT/runs; mkdir -p $R/gradstat
for g in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$g
    grep -v "^#" clariden/$1 | awk -v g=$g '$1 == g' | while read -r _ run args; do
      o=$R/gradstat/$(basename $run)
      python tools/gradstat.py $R/$run $o $args > $o.log 2>&1 < /dev/null || echo "GRADSTAT_FAILED $run"
      echo "gradstat $run gpu $g $(date +%T) $(grep -c '"run"' $o.log) files"
    done ) &
done
wait
echo "GRADSTAT_DONE $(date +%T)"
