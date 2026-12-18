#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# One command (CMD) in the training environment of env-m17.sh (float32, m17), cwd = the code copy's bptt. CODE: the code copy.
set -uo pipefail
C=${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
  cd \$HP_CODE && $CMD
" < /dev/null 2>&1 | grep -v skybox
echo "CMD_DONE $(date +%T)"
