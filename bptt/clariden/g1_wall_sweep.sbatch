#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:48:00 --job-name=g1-wsweep
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Unitree G1 + dual Sharpa increasing wall-distance sweep: wall_x = 0.70, 0.90, 1.15, 1.40 m
# (all well beyond G1's ~0.37 m max fingertip reach; torso_col=true, posture reg, d_arm=0.08 for far throws).
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
RUN=$R2/runs/${RUNDIR:-g1-wall-sweep}
MINS=${MINS:-25}
mkdir -p "$RUN"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) mins=$MINS run=$RUN"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  echo \"=== G1 WALL SWEEP ($MINS min/arm, 4 GPUs) \$(date +%T) ===\"
  HRS=\$(python -c \"print($MINS / 60.0)\")
  (CUDA_VISIBLE_DEVICES=0 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml --out $RUN/g1_wall_070 --set run.hours=\$HRS run.seed=0 task.wall_x=0.70 task.d_arm=0.07 > $RUN/g1_wall_070.log 2>&1; echo \"done g1_wall_070 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=1 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml --out $RUN/g1_wall_090 --set run.hours=\$HRS run.seed=1 task.wall_x=0.90 task.d_arm=0.08 > $RUN/g1_wall_090.log 2>&1; echo \"done g1_wall_090 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=2 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml --out $RUN/g1_wall_115 --set run.hours=\$HRS run.seed=2 task.wall_x=1.15 task.d_arm=0.09 learner.window.horizon=48 > $RUN/g1_wall_115.log 2>&1; echo \"done g1_wall_115 rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=3 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml --out $RUN/g1_wall_140 --set run.hours=\$HRS run.seed=3 task.wall_x=1.40 task.d_arm=0.10 learner.window.horizon=48 > $RUN/g1_wall_140.log 2>&1; echo \"done g1_wall_140 rc=\$? \$(date +%T)\") &
  wait
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "G1_WALL_SWEEP_DONE $(date +%T)"
