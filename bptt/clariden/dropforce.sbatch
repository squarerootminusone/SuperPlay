#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/dropforce.py on the four 10-hour runs (runs/h10), one per GPU: every light checkpoint, every tool from 2 starts, 20 s, each run
# with its own config. CODE: the code copy (R3/codes/<commit> of main). Outputs runs/h10_drops/<run>/dropforce.{npz,json}.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/h10_drops; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in h10_def_s0 h10_def_s1 h10_noisy_s0 h10_noisy_s1; do
    CUDA_VISIBLE_DEVICES=\$g python tools/dropforce.py $R3/runs/h10/\$r $O/\$r > $O/\$r.log 2>&1 &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in h10_def_s0 h10_def_s1 h10_noisy_s0 h10_noisy_s1; do echo "== $r"; grep -a -e '^DROPFORCE' -e '^hand bodies' $O/$r.log | cut -c1-300 || tail -15 $O/$r.log; done
echo "DROPFORCE_DONE $(date +%T)"
