#!/bin/bash
# videos.sh LIST: clips of the last policies of several runs. Each line of clariden/LIST: "<gpu> <run> <out> <render
# arguments>" (run and out under runs/); the lines of one GPU run in order, and a run is rolled out once per out.
LIST=$1; R=$HP_ROOT/runs
for g in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$g
    grep -v "^#" clariden/$LIST | awk -v g=$g '$1 == g' | while read -r _ run out args; do
      mkdir -p $R/$out
      [ -f $R/$out/rollout.npz ] || python tools/render.py rollout $R/$run $R/$out --episodes 5 2>&1 < /dev/null \
        | grep -v cuda_timer | grep "success_all" | cut -c1-900
      MUJOCO_GL=egl python tools/render.py render $R/$out $args 2>&1 < /dev/null | tail -2
      echo "clip $out gpu $g $(date +%T)"
    done ) &
done
wait
echo "VIDEOS_DONE $(date +%T)"
