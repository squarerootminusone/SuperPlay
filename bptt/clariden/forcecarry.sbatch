#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/rattle.py runs from LIST (clariden/forcecarry.txt: gpu, run, name, options), each GPU's in order, on ENVSH's engine:
# force and grip safety factor per tool type and mass while carried; the training stage and cone swaps behind the
# elliptic runs' higher squeeze. Outputs runs/forcecarry/<run>/rattle_<name>.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; L=$C/bptt/${LIST:-clariden/forcecarry.txt}; O=$R2/runs/forcecarry
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/${ENVSH:?} && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for g in 0 1 2 3; do
    (grep -v '^#' $L | awk -v g=\$g '\$1 == g' | while read -r gg run name opts; do o=$O/\$(basename \$run); mkdir -p \$o
       CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$run \$o \$name \$opts > \$o/\$name.log 2>&1; echo \"\$run \$name rc=\$? \$(date +%T)\"; done) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
echo "FORCECARRY_DONE $(date +%T)"
