#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --qos=debug
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=00:55:00
#SBATCH --output=/scratch/misterka/p2p-time-20261213/logs/%x-%j.out
# Timing runs on Lyra: WHAT=isaac|nabla, ARMS_FILE (arms lines, see isaac_runs.sh / nabla_runs.sh), TAG (run folder).
set -uo pipefail
R=/scratch/misterka/p2p-time-20261213
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) what=$WHAT tag=$TAG commit=$(cat $R/repro/COMMIT)"
nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm --format=csv,noheader; lscpu | grep -m1 "Model name"
( while sleep 60; do echo "MON $(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
export ARMS=$(cat $ARMS_FILE)
# run private copies of the scripts: editing the repo copy must not change a running job (bash reads as it goes)
SNAP=$R/runs/$TAG/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $R/repro/timing/*.sh $R/repro/timing/*.py $SNAP/
if [ "$WHAT" = isaac ]; then
  CLUSTER=lyra ROOT=$R P2P_ROOT=/scratch/misterka/p2p-20261209 RUN=$R/runs/$TAG \
  NSYS=$(source $R/repro/timing/lyra/nabla_env.sh >/dev/null 2>&1; echo $NSYS) bash $SNAP/isaac_runs.sh
else
  source $R/repro/timing/lyra/nabla_env.sh; cd $HP_CODE; RUN=$R/runs/$TAG bash $SNAP/nabla_runs.sh
fi
echo "JOB_DONE $(date +%T)"
