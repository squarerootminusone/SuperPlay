#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=normal --time=00:45:00 --job-name=throw-train
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Smoke-checks + launches all 3 single-robot ball tasks (catch, toss, wall) + toss@2.50ms on 4 GH200 GPUs (all /capstor).
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/clariden/env-cap28.sh
RUN=$R2/runs/${RUNDIR:-throw-v4}
MINS=${MINS:-20}
mkdir -p "$RUN"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) mins=$MINS run=$RUN code=$(cat $CODE/COMMIT 2>/dev/null || echo dev)"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  echo \"=== SMOKE CHECK \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 python tools/check_throw_smoke.py configs/p2p_toss.toml > $RUN/smoke_toss.log 2>&1; echo \"smoke toss rc=\$?\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 python tools/check_throw_smoke.py configs/p2p_wall.toml > $RUN/smoke_wall.log 2>&1; echo \"smoke wall rc=\$?\") &
  wait
  cat $RUN/smoke_toss.log $RUN/smoke_wall.log
  grep -q SMOKE_OK $RUN/smoke_toss.log && grep -q SMOKE_OK $RUN/smoke_wall.log || { echo 'SMOKE FAILED'; exit 1; }

  echo \"=== TRAIN ($MINS min/arm, 4 GPUs) \$(date +%T) ===\"
  HRS=\$(python -c \"print($MINS / 60.0)\")
  (CUDA_VISIBLE_DEVICES=0 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_toss.toml --out $RUN/toss_v4_s0   --set run.hours=\$HRS run.seed=0 > $RUN/toss_v4_s0.log   2>&1; echo \"done toss_v4_s0   rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=1 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_toss.toml --out $RUN/toss_v4_high --set run.hours=\$HRS run.seed=1 task.toss_h_lo=0.25 task.toss_h_hi=0.45 > $RUN/toss_v4_high.log 2>&1; echo \"done toss_v4_high rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=2 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_wall.toml --out $RUN/wall_v4_28   --set run.hours=\$HRS run.seed=0 task.wall_x=0.28 > $RUN/wall_v4_28.log   2>&1; echo \"done wall_v4_28   rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=3 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_wall.toml --out $RUN/wall_v4_35   --set run.hours=\$HRS run.seed=1 task.wall_x=0.35 > $RUN/wall_v4_35.log   2>&1; echo \"done wall_v4_35   rc=\$? \$(date +%T)\") &
  wait
  echo \"=== EVAL SUMMARY \$(date +%T) ===\"
  for n in toss_v4_s0 toss_v4_high wall_v4_28 wall_v4_35; do
    echo \"--- \$n ---\"
    grep -E 'eval |compiled|Error|Traceback' $RUN/\$n.log | tail -n 8
  done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "THROW_TRAIN_DONE $(date +%T)"
