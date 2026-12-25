#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:45:00 --job-name=g1-throw
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Smoke-checks + trains all 4 Unitree G1 + dual Sharpa ball tasks (catch, toss, juggle, wall) on 4 GH200 GPUs.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/clariden/env-cap28.sh
RUN=$R2/runs/${RUNDIR:-g1-throw-v1}
MINS=${MINS:-20}
TRAIN=${TRAIN:-1}
mkdir -p "$RUN"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) mins=$MINS train=$TRAIN run=$RUN"

# Link G1 visual STLs if present on /capstor so renders use the full G1 meshes
STL_TGT=$CODE/handplay/assets/g1/assets
if [ ! -e "$STL_TGT" ]; then
  for cand in /capstor/scratch/cscs/paulmist/p2p-g1-cap/code*/handplay/assets/g1/assets \
              /capstor/scratch/cscs/paulmist/p2p-g1-cap/assets/g1/assets \
              /capstor/scratch/cscs/paulmist/p2p-cap28/code-g1/handplay/assets/g1/assets; do
    if [ -d "$cand" ]; then
      ln -s "$cand" "$STL_TGT"
      echo "linked G1 visual meshes: $cand -> $STL_TGT"
      break
    fi
  done
fi

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  echo \"=== G1 SMOKE CHECK (4 scenes) \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 python tools/check_throw_smoke.py configs/g1_catch.toml  > $RUN/smoke_catch.log  2>&1; echo \"smoke g1_catch  rc=\$?\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 python tools/check_throw_smoke.py configs/g1_toss.toml   > $RUN/smoke_toss.log   2>&1; echo \"smoke g1_toss   rc=\$?\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=2 python tools/check_throw_smoke.py configs/g1_juggle.toml > $RUN/smoke_juggle.log 2>&1; echo \"smoke g1_juggle rc=\$?\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=3 python tools/check_throw_smoke.py configs/g1_wall.toml   > $RUN/smoke_wall.log   2>&1; echo \"smoke g1_wall   rc=\$?\") &
  wait
  cat $RUN/smoke_catch.log $RUN/smoke_toss.log $RUN/smoke_juggle.log $RUN/smoke_wall.log
  for s in catch toss juggle wall; do
    grep -q SMOKE_OK $RUN/smoke_\$s.log || { echo \"SMOKE FAILED: \$s\"; exit 1; }
  done
  if [ \"$TRAIN\" != \"1\" ]; then
    echo 'TRAIN=0, stopping after smoke.'
    exit 0
  fi

  echo \"=== G1 TRAIN ($MINS min/arm, 4 GPUs) \$(date +%T) ===\"
  HRS=\$(python -c \"print($MINS / 60.0)\")
  (CUDA_VISIBLE_DEVICES=0 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_catch.toml  --out $RUN/g1_catch  --set run.hours=\$HRS run.seed=0 > $RUN/g1_catch.log  2>&1; echo \"done g1_catch  rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=1 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_toss.toml   --out $RUN/g1_toss   --set run.hours=\$HRS run.seed=0 > $RUN/g1_toss.log   2>&1; echo \"done g1_toss   rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=2 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_juggle.toml --out $RUN/g1_juggle --set run.hours=\$HRS run.seed=0 > $RUN/g1_juggle.log 2>&1; echo \"done g1_juggle rc=\$? \$(date +%T)\") &
  sleep 3
  (CUDA_VISIBLE_DEVICES=3 XLA_FLAGS=\"$XLA_CBW\" nablapo-train configs/g1_wall.toml   --out $RUN/g1_wall   --set run.hours=\$HRS run.seed=0 > $RUN/g1_wall.log   2>&1; echo \"done g1_wall   rc=\$? \$(date +%T)\") &
  wait
  echo \"=== G1 EVAL SUMMARY \$(date +%T) ===\"
  for n in g1_catch g1_toss g1_juggle g1_wall; do
    echo \"--- \$n ---\"
    grep -E 'eval |compiled|Error|Traceback' $RUN/\$n.log | tail -n 8
  done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "G1_THROW_DONE $(date +%T)"
