#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcol
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:40:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Hand self-collision off vs on: update time and contacts of the 2 h default, one arm per GPU (selfcol_arms.txt).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-n1; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcol; mkdir -p $RUN
ARMS_FILE=$R2/selfcol_arms.txt
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
ARMS=$(grep -v '^#' $ARMS_FILE)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "SELFCOL_DONE $(date +%T)"
