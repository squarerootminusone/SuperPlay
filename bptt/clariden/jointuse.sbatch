#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/jointuse.py on the 256-start recordings of NAMES (runs/absabl_rec/<name>), one process per recording.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  for n in $NAMES; do python tools/jointuse.py $R2/runs/absabl_rec/\$n & done; wait" < /dev/null 2>&1 | grep '^{'
echo "JOINTUSE_DONE $(date +%T)"
