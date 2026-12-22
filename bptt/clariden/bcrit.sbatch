#!/bin/bash
#SBATCH --account=ab037 --partition=debug --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:25:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Offline B_crit / half-batch cosine / antithetic K-perturbation diagnostic (tools/bcrit.py).
# Usage:
#   cbatch --export=ALL,CODE=code-wscale,ENVSH=env-m26.sh,RUNS="kinkfix6/kf7_pyr_i3_s0 kinkfix6/kf6_base_noisy_s0" \
#          bptt/clariden/bcrit.sbatch
# RUNS: space-separated run paths under R2/runs (up to 4 in parallel, one per GPU).
# Optional: UPDATES="-1", CHUNK=1024, CHUNKS=4, BURN=100, CLIPS="3 6 12 0", ANTITHETIC="2 4".
set -uo pipefail
R2=${ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214}; C=$R2/${CODE:?}; O=$R2/runs/bcrit; mkdir -p $O
UE="uenv --repo ${UENV_REPO:-/iopsstor/scratch/cscs/wkim/.uenv-images} run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/${ENVSH:-env-m26.sh} && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0
  for r in ${RUNS:?}; do
    nm=\$(basename \$r); mkdir -p $O/\$nm
    (CUDA_VISIBLE_DEVICES=\$g python tools/bcrit.py $R2/runs/\$r $O/\$nm \
      --updates ${UPDATES:--1} --chunk ${CHUNK:-1024} --chunks ${CHUNKS:-4} --burn ${BURN:-100} \
      --clips ${CLIPS:-3 6 12 0} --antithetic ${ANTITHETIC:-2 4} > $O/\$nm/bcrit.log 2>&1
     echo \"BCRIT \$r gpu=\$g rc=\$? \$(date +%T)\") &
    g=\$(( (g + 1) % 4 ))
  done; wait" < /dev/null 2>&1 | grep -v skybox
for r in ${RUNS:?}; do
  nm=$(basename $r); echo "=== $r ==="; grep -E '^\[u=|BCRIT_OK|Error|Traceback' $O/$nm/bcrit.log || tail -10 $O/$nm/bcrit.log
done
echo "BCRIT_JOB_DONE $(date +%T)"
