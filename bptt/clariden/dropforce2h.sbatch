#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/dropforce.py on the 2-hour default (the 22.8 policy, runs/absabl/noise01: updates 0 and 39,000): every light checkpoint, every tool from 2 starts, 20 s, each run
# with its own config. CODE: the code copy (R3/codes/<commit> of main). Outputs runs/h2_drops/<run>/dropforce.{npz,json}.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/h2_drops; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  CUDA_VISIBLE_DEVICES=0 python tools/dropforce.py /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/absabl/noise01 $O/h2_def > $O/h2_def.log 2>&1" < /dev/null 2>&1 | grep -v skybox
for r in h2_def; do echo "== $r"; grep -a -e '^DROPFORCE' -e '^hand bodies' $O/$r.log | cut -c1-300 || tail -15 $O/$r.log; done
echo "DROPFORCE_DONE $(date +%T)"
