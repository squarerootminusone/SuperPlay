#!/bin/bash
# Throughput arms of the BPTT learner on the 30 degree task, 4 min each, one after another on one GPU. The whole
# update is already one compiled XLA program (JAX), so the levers are the ones specific to this update: windows per
# update, keeping the backward pass's residuals instead of recomputing them (remat off), and how many regression and
# critic steps follow each window.
D=$HP_ROOT; R=$D/runs; H=$(python -c "print(${MIN:-4} / 60)")
arm() { name=$1; shift; nablapo-train configs/bptt.toml --out $R/$name --set run.hours=$H run.updates=100000 \
  eval.every=${EVERY:-50} run.log_every=25 "$@" || echo "ARM_FAILED $name"; }
arm fast_4096 learner.num_envs=4096 learner.targets.batch=16384
arm fast_4096_noremat learner.num_envs=4096 learner.targets.batch=16384 learner.window.remat=false
arm fast_4096_lean learner.num_envs=4096 learner.targets.batch=16384 learner.window.remat=false \
  learner.targets.steps=4 learner.critic.epochs=2
arm fast_8192_lean learner.num_envs=8192 learner.targets.batch=32768 learner.window.remat=false \
  learner.targets.steps=4 learner.critic.epochs=2
arm fast_1024_noremat learner.window.remat=false
echo CHAIN3_DONE
