#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bench page clips of one 1 h run as the 10 h tabs pick them (clipstype.sbatch): the first 4 starts of each tool type of
# its 256-start recording (runs/absabl_rec/NAME, seed 1), first 20 s (1,000 steps), exported for the replay viewer.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; N=${NAME:?}; C=$R2/${CODE:?}; OUT=$R2/runs/clips/$N/type; mkdir -p $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE &&
  python tools/epmodels.py $R2/runs/absabl_rec/$N 256 && python tools/subtype.py $R2/runs/absabl_rec/$N $OUT 1000 &&
  python tools/record.py export $OUT | tail -2 && rm -f $R2/runs/absabl_rec/$N/model_e*.mjb" < /dev/null 2>&1 | grep -v skybox
echo "CLIPSTYPE1_DONE $(date +%T)"
