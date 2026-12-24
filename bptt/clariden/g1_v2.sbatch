#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:48:00 --job-name=g1-v2
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# G1 v2: torso collision ON, gentle arm posture regularizer, far wall (0.70 m, beyond max reach!),
# continuous juggle chaining (no Phase-0 parking, height cap), testing H=32 and H=48 on both tasks.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
RUN=$R2/runs/${RUNDIR:-g1-throw-v2}
MINS=${MINS:-25}
mkdir -p "$RUN"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) mins=$MINS run=$RUN"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  echo \"=== G1 v2 SMOKE CHECK \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 python tools/check_throw_smoke.py configs/g1_wall.toml   > $RUN/smoke_wall.log   2>&1; echo \"smoke g1_wall   rc=\$?\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 python tools/check_throw_smoke.py configs/g1_juggle.toml > $RUN/smoke_juggle.log 2>&1; echo \"smoke g1_juggle rc=\$?\") &
  wait
  cat $RUN/smoke_wall.log $RUN/smoke_juggle.log
  grep -q SMOKE_OK $RUN/smoke_wall.log && grep -q SMOKE_OK $RUN/smoke_juggle.log || { echo 'SMOKE FAILED'; exit 1; }

  echo \"=== G1 v2 TRAIN ($MINS min/arm, 4 GPUs) \$(date +%T) ===\"
  HRS=\$(python -c \"print($MINS / 60.0)\")
  (CUDA_VISIBLE_DEVICES=0 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml   --out $RUN/g1_wall70_h32   --set run.hours=\$HRS run.seed=0 > $RUN/g1_wall70_h32.log   2>&1; echo \"done g1_wall70_h32   rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=1 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml   --out $RUN/g1_wall70_h48   --set run.hours=\$HRS run.seed=1 learner.window.horizon=48 > $RUN/g1_wall70_h48.log   2>&1; echo \"done g1_wall70_h48   rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=2 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_juggle.toml --out $RUN/g1_juggle2_h32  --set run.hours=\$HRS run.seed=0 > $RUN/g1_juggle2_h32.log  2>&1; echo \"done g1_juggle2_h32  rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=3 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_juggle.toml --out $RUN/g1_juggle2_h48  --set run.hours=\$HRS run.seed=1 learner.window.horizon=48 > $RUN/g1_juggle2_h48.log  2>&1; echo \"done g1_juggle2_h48  rc=\$? \$(date +%T)\") &
  wait
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "G1_V2_DONE $(date +%T)"
