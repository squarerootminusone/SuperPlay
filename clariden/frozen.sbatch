#!/bin/bash
#SBATCH --job-name=p2p-frozen
#SBATCH --account=ab037
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:05:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-20261209/logs/%x-%j.out
# tools/frozen_grip.py on the released play policy (one GPU): the joint targets held after the policy phase.
#   NUM_ENVS (256), PRE (420 control steps of policy), HOLD (360 steps held)
set -uo pipefail
source "${P2P_REPRO_DIR:-/iopsstor/scratch/cscs/paulmist/p2p-20261209/repro}/clariden/env.sh"
OUT=$P2P_ROOT/runs/frozen_grip; mkdir -p "$OUT"
echo "job $SLURM_JOB_ID node $(hostname) $(date -u +%FT%TZ)"
CUDA_VISIBLE_DEVICES=0 p2p_run timeout -s KILL 280 $P2P_PY -u "$P2P_ROOT/repro/tools/frozen_grip.py" --out "$OUT" \
  --num-envs ${NUM_ENVS:-256} --pre ${PRE:-420} --hold ${HOLD:-360} --assets-per-type ${ASSETS:-8} > "$OUT/frozen-$SLURM_JOB_ID.log" 2>&1
echo "rc=$? $(date -u +%FT%TZ)"
grep -a "scene_utils\|READY\|policy phase\|RESULT\|ALL_DONE\|Traceback\|Error" "$OUT/frozen-$SLURM_JOB_ID.log" | cut -c1-1800 | tail -12
