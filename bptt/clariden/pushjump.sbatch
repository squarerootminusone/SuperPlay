#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=72 --gpus-per-node=1
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/pushjump.py on the bench page clip nl10_noisy ep1 (the eraser that jumps off the table after falling).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE &&
  python tools/pushjump.py $R2/runs/absabl/nl10_noisy_s0 $R2/runs/clips/nl10_noisy_s0/type 1 1 288 372 442" < /dev/null 2>&1 | grep -v skybox
echo "PUSHJUMP_DONE $(date +%T)"
