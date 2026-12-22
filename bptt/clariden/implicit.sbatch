#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/implicit.py (implicit penalty contact, CPU prototype) on the bench page clip nl10_clean ep0 (the brush), the held
# windows of tools/kinkcause.py. IMPL_ARGS: extra arguments (--settings, --creep); N: control steps per window.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/implicit/${TAG:-run}; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 &&
  python tools/implicit.py $R2/runs/clips/nl10_clean_s0/type 0 ${N:-50} ${T0:-100 400 700} --out $O ${IMPL_ARGS:-}" < /dev/null 2>&1 | grep -v skybox
echo "IMPLICIT_DONE $(date +%T)"
