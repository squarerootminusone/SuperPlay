#!/bin/bash
# World-model arm on the 30 degree task (10 min), then its final policy in MuJoCo C.
D=$HP_ROOT; R=$D/runs; T=${TAG:-b}
nablapo-train configs/wm.toml --out $R/wm_$T --set run.hours=$(python -c "print(${MIN:-10} / 60)") run.updates=100000 \
  learner.schedule.decay_steps=4000 eval.every=100 run.log_every=20 "$@" || echo "ARM_FAILED wm_$T"
[ -d $R/wm_$T/ckpt ] && { python tools/evalrun.py $R/wm_$T --protocol configs/eval_mujoco.toml || echo "EVAL_FAILED mujoco wm_$T"; }
echo CHAIN4_DONE
