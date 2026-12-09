#!/bin/bash
# Second set, one arm after another on one GPU: MuJoCo score of the first BPTT policy; the world-model arm and the
# SHAC update rule on the 30 degree task; BPTT and PPO on 90 degree goals; MuJoCo scores of the final policies.
D=$HP_ROOT; P=$D/NablaPO/baselines/ppo_env.py; R=$D/runs
last() { ls "$1"/ckpt/actor_*.npz | sort | tail -1 | xargs basename | tr -dc 0-9 | sed 's/^0*//;s/^$/0/'; }
hrs() { python -c "print($1 / 60)"; }
A90="task.goal_angle_min=90 task.goal_angle_max=90"
python tools/evalrun.py $R/bptt_a --protocol configs/eval_mujoco.toml || echo "EVAL_FAILED mujoco bptt_a"
nablapo-train configs/wm.toml --out $R/wm_a --set run.hours=$(hrs 8) run.updates=100000 \
  learner.schedule.decay_steps=3000 eval.every=125 || echo "ARM_FAILED wm_a"
nablapo-train configs/bptt.toml --out $R/bptt_90 --set run.hours=$(hrs 10) run.updates=2750 \
  learner.schedule.decay_steps=2750 eval.every=125 $A90 || echo "ARM_FAILED bptt_90"
python $P train configs/ppo.toml --out $R/ppo_90 --set ppo.hours=$(hrs 10) "ppo.ckpt_dense=[1.0, 1.0]" $A90 \
  || echo "ARM_FAILED ppo_90"
python $P eval $R/ppo_90 || echo "EVAL_FAILED ppo_90"
nablapo-train configs/shac.toml --out $R/shac_a --set run.hours=$(hrs 5) run.updates=100000 \
  learner.schedule.decay_steps=3000 eval.every=125 || echo "ARM_FAILED shac_a"
for r in wm_a bptt_90 shac_a; do
  [ -d $R/$r/ckpt ] && { python tools/evalrun.py $R/$r --protocol configs/eval_mujoco.toml || echo "EVAL_FAILED mujoco $r"; }
done
python $P eval $R/ppo_90 --protocol configs/eval_mujoco.toml --iters $(last $R/ppo_90) || echo "EVAL_FAILED mujoco ppo_90"
echo CHAIN2_DONE
