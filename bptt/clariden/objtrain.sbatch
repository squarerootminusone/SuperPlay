#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Trainings on Play2Perfect's objects (floating Shadow hand unless TASK_OVERRIDE), timing/nabla_runs.sh arms from
# ARMS_FILE, outputs in R2/runs/TAG; GPU memory of every GPU sampled every 2 s into RUN/mem.txt.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
RUN=$R2/runs/$TAG; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) tag=$TAG code=$(cat $R2/code/COMMIT 2>/dev/null)"
( while sleep 2; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) > $RUN/mem.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
export ARMS=$(cat $ARMS_FILE)
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $R2/code/timing/nabla_runs.sh $SNAP/
TO=${TASK_OVERRIDE:-task.objects=p2p task.invweight=per_world task.cone=pyramidal task.goal_angle_min=0 task.goal_angle_max=180}
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 \
  --view=default -- bash -c "source $R2/env.sh && export DK_FP64=0 && cd \$HP_CODE && \
  TASK_OVERRIDE='$TO' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh"
echo "JOB_DONE $(date +%T)"
