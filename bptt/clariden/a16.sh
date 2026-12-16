#!/bin/bash
# a16.sh: round a16 on two nodes (NODE 0 or 1), 180 deg goals, look-ahead 16, layer norm, 5 min per run.
#   NODE 0: Play2Perfect's left Sharpa hand on the KUKA arm (base 0.9 m out: the Sharpa is shorter than the Shadow
#           with its forearm), arm links touching the table; seeds 15-18.
#   NODE 1: the Shadow hand on the arm as in round a14, now with the arm touching the table, seeds 15-17 (GPUs 0-2);
#           GPU 3: tools/onsetprobe.py on a2a/a180_b16_s0 (the force at touch against the closing speed).
R=$HP_ROOT/runs/a16; mkdir -p $R
B="learner.actor.norm=ln1p learner.critic.norm=ln1p"
COMMON="learner.window.remat=false eval.every=25 run.ckpt_every=25 run.log_every=25 task.goal_angle_min=180 task.goal_angle_max=180"
train() {  # gpu name sets...
  local g=$1 nm=$2; shift 2
  local out=$R/a180_$nm
  [ -f $out/DONE ] && return
  local t0=$SECONDS
  CUDA_VISIBLE_DEVICES=$g timeout --kill-after=30 $(python -c "print(int(${MIN:-5} * 60 + 420))") nablapo-train configs/bptt.toml \
    --out $out --set run.hours=$(python -c "print(${MIN:-5} / 60)") $B $COMMON "$@" > $out.log 2>&1 < /dev/null || echo "ARM_FAILED $nm"
  echo "arm $nm gpu $g $((SECONDS - t0)) s $(date +%T)"
}
if [ "${NODE:-0}" = 0 ]; then
  for i in 0 1 2 3; do
    s=$((15 + i))
    train $i sharpa_s$s task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true run.seed=$s &
  done
else
  for i in 0 1 2; do
    s=$((15 + i))
    train $i shadow_table_s$s task.arm=iiwa14 task.arm_table=true run.seed=$s &
  done
  ( mkdir -p $R/onset; CUDA_VISIBLE_DEVICES=3 DK_HSCALE=1 timeout 900 python tools/onsetprobe.py $HP_ROOT/runs/a2a/a180_b16_s0 \
      $R/onset > $R/onset.log 2>&1 < /dev/null; tail -1 $R/onset.log | cut -c1-6000; grep -m3 "Error" $R/onset.log | cut -c1-400
    echo "onset done $(date +%T)" ) &
fi
wait
echo "NODE_DONE ${NODE:-0} $(date +%T)"
