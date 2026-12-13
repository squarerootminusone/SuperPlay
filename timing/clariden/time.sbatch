#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/logs/%x-%j.out
# Timing runs on one GH200 node (4 GPUs): WHAT=isaac|nabla, ARMS_FILE, TAG. Partition and time on the command line.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) what=$WHAT tag=$TAG commit=$(cat $R/repro/COMMIT)"
nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm --format=csv,noheader
( while sleep 60; do echo "MON $(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
export ARMS=$(cat $ARMS_FILE)
# run private copies of the scripts: editing the repo copy must not change a running job (bash reads as it goes)
SNAP=$R/runs/$TAG/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $R/repro/timing/*.sh $R/repro/timing/*.py $SNAP/
if [ "$WHAT" = isaac ]; then
  CLUSTER=clariden ROOT=$R P2P_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-20261209 RUN=$R/runs/$TAG \
  NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys \
  bash $SNAP/isaac_runs.sh
else
  srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 \
    --view=default -- bash -c "source $R/repro/timing/clariden/nabla_env.sh && cd \$HP_CODE && RUN=$R/runs/$TAG bash $SNAP/nabla_runs.sh"
fi
echo "JOB_DONE $(date +%T)"
