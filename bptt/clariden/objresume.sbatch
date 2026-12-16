#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Resume a preempted training from its newest full checkpoint (OUT = the run folder, e.g. R2/runs/train6b/NAME).
# Wall time counts on from the checkpoint, so run.hours in the run's config still means the total budget; HOURS=6
# raises that total budget.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) resume $OUT code=$(cat $R2/code/COMMIT 2>/dev/null)"
( while sleep 2; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) >> $OUT.mem.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 \
  --view=default -- bash -c "source $R2/env.sh && export DK_FP64=0 && cd \$HP_CODE && CUDA_VISIBLE_DEVICES=0 \
  nablapo-train --out $OUT --resume latest ${HOURS:+--set run.hours=$HOURS} > $OUT.resume-$SLURM_JOB_ID.log 2>&1 < /dev/null"
echo "rc=$? JOB_DONE $(date +%T)"
