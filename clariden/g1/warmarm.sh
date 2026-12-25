#!/bin/bash
# One warm-started G1 arm on GPU $1 with seed $2 (run inside the job's srun, env-m18d.sh sourced, in $HP_CODE): a
# 2-minute run of the G1 config with the actor twice as wide (the template: its config and a full checkpoint), the
# one-hand policy $SRC copied into two towers of it (tools/warmstart_g1.py: runs/$RUN/g1warm_s<seed>/ckpt/full_000000.npz at
# update 0), then training from there for $HOURS h (nablapo-train --resume). A rerun (requeue) skips the first two
# steps once warm.json exists and resumes from the newest full checkpoint.
set -uo pipefail
G=$1 SEED=$2 TPL=g1warm_tpl_s$2 NEW=g1warm_s$2
A="learner.num_envs=1024|eval.every=500|learner.window.remat=true|task.remat_names=true|%XLA=cbw|run.seed=$SEED|learner.actor.hidden=[2048,2048,1024,1024]"
if [ ! -e $RUN/$NEW/warm.json ]; then  # (the trainer keeps only its newest full checkpoint)
  CONFIG=configs/g1_play.toml ARMS="$G $TPL nm $A bench 2" TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN \
    bash $SNAP/run_arms.sh
  CUDA_VISIBLE_DEVICES=$G python tools/warmstart_g1.py --src $SRC --template $RUN/$TPL --out $RUN/$NEW > $RUN/$NEW.warm.log 2>&1
  echo "warm $NEW rc=$? $(grep -h '^G1WARM ' $RUN/$NEW.warm.log | cut -c1-900)"
  grep -m3 -E "Traceback|Error" $RUN/$NEW.warm.log | cut -c1-300
fi
t0=$SECONDS
echo "arm $NEW gpu $G start $(date +%T) resume from the warm checkpoint, $HOURS h"
env CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_scheduling_mode=CONCURRENT" \
  timeout --kill-after=30 $(python -c "print(int($HOURS * 5400 + 900))") \
  nablapo-train --out $RUN/$NEW --resume latest --set run.hours=$HOURS >> $RUN/$NEW.log 2>&1 < /dev/null
echo "arm $NEW gpu $G rc=$? $((SECONDS - t0)) s $(date +%T) $(grep -m1 'resumed from' $RUN/$NEW.log) $(grep -m1 'compiled the update' $RUN/$NEW.log)"
grep -m2 -E "Traceback|Error|error:" $RUN/$NEW.log | cut -c1-300
