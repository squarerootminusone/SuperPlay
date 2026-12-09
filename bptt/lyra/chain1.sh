#!/bin/bash
# First comparison, arms one after another on one GPU so their wall-clock times are comparable:
# BPTT through the simulator (15 min), PPO (15 min), then both final policies in MuJoCo C. TAG names the runs.
D=$HP_ROOT; P=$D/NablaPO/baselines/ppo_env.py; TAG=${TAG:-a}; MIN=${MIN:-15}
H=$(python -c "print($MIN / 60)")
last() { ls "$1"/ckpt/actor_*.npz | sort | tail -1 | xargs basename | tr -dc 0-9 | sed 's/^0*//;s/^$/0/'; }
UPD=${UPD:-7500}
nablapo-train configs/bptt.toml --out $D/runs/bptt_$TAG --set run.hours=$H run.updates=$UPD \
  learner.schedule.decay_steps=$UPD eval.every=250 || echo "ARM_FAILED bptt_$TAG"
python $P train configs/ppo.toml --out $D/runs/ppo_$TAG --set ppo.hours=$H "ppo.ckpt_dense=[1.0, 1.0]" \
  || echo "ARM_FAILED ppo_$TAG"
python $P eval $D/runs/ppo_$TAG || echo "EVAL_FAILED ppo_$TAG"
nablapo-eval $D/runs/bptt_$TAG --protocol configs/eval_mujoco.toml --updates $(last $D/runs/bptt_$TAG) \
  || echo "EVAL_FAILED mujoco bptt_$TAG"
python $P eval $D/runs/ppo_$TAG --protocol configs/eval_mujoco.toml --iters $(last $D/runs/ppo_$TAG) \
  || echo "EVAL_FAILED mujoco ppo_$TAG"
echo CHAIN1_DONE
