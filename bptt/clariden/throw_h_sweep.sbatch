#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:35:00 --job-name=throw-h4864
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Horizon sweep (H=48 and H=64) on throw-v4 toss & wall (4 GPUs in parallel, 20 min/arm, all /capstor).
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
RUN=$R2/runs/${RUNDIR:-throw-v4-h}
MINS=${MINS:-20}
mkdir -p "$RUN"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) mins=$MINS run=$RUN"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  HRS=\$(python -c \"print($MINS / 60.0)\")
  (CUDA_VISIBLE_DEVICES=0 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_toss.toml --out $RUN/toss_v4_h48 --set run.hours=\$HRS run.seed=0 learner.window.horizon=48 > $RUN/toss_v4_h48.log 2>&1; echo \"done toss_v4_h48 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=1 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_toss.toml --out $RUN/toss_v4_h64 --set run.hours=\$HRS run.seed=0 learner.window.horizon=64 > $RUN/toss_v4_h64.log 2>&1; echo \"done toss_v4_h64 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=2 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_wall.toml --out $RUN/wall_v4_h48 --set run.hours=\$HRS run.seed=0 task.wall_x=0.28 learner.window.horizon=48 > $RUN/wall_v4_h48.log 2>&1; echo \"done wall_v4_h48 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=3 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/p2p_wall.toml --out $RUN/wall_v4_h64 --set run.hours=\$HRS run.seed=0 task.wall_x=0.28 learner.window.horizon=64 > $RUN/wall_v4_h64.log 2>&1; echo \"done wall_v4_h64 rc=\$? \$(date +%T)\") &
  wait
  echo \"=== EVAL SUMMARY \$(date +%T) ===\"
  for n in toss_v4_h48 toss_v4_h64 wall_v4_h48 wall_v4_h64; do
    echo \"--- \$n ---\"
    grep -E 'eval |compiled|Error|Traceback' $RUN/\$n.log | tail -n 8
  done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "THROW_H_DONE $(date +%T)"
