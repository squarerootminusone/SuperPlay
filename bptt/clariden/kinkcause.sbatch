#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=32
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/kinkcause.py on the bench page clip nl10_clean ep0 (the brush), three held windows of 50 steps.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  python tools/kinkcause.py $R2/runs/clips/nl10_clean_s0/type 0 50 100 400 700" < /dev/null 2>&1 | grep -v skybox
echo "KINKCAUSE_DONE $(date +%T)"
