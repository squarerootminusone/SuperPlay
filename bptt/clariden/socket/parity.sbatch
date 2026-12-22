#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# The L-peg socket scene against MuJoCo C, float64 (tools/p2pcheck.py --lpeg): the training engine of env-m17.sh with the
# parity chain's converged settings (NablaEngine parity/clariden/p2p.sbatch), Sharpa hand on the KUKA arm, Play2Perfect's
# table; the peg put into the hole (or just above it) every 10 control steps, MuJoCo driving in between. One clearance per
# GPU: CLEARS (m, default "0.0005 0.005"). CODE: the code copy. Output: runs/<OUT>/<clearance>.json and .log.
set -uo pipefail
U=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218; C=${CODE:?}; O=$U/runs/${OUT:?}; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) clears=${CLEARS:-0.0005 0.005}"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh
  export DK_FP64=1 DK_CACHE_DIR=$U/cache/sock-fp64 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
  export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1
  cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  g=0
  for c in ${CLEARS:-0.0005 0.005}; do
    ( CUDA_VISIBLE_DEVICES=\$g timeout ${TLIM:-2400} python tools/p2pcheck.py $O/c\$c.json --cube --lpeg \$c --arm --table p2p \
        --hand sharpa --per ${PER:-8} --steps ${STEPS:-60} --grad 0 --cdump 20 > $O/c\$c.log 2>&1 < /dev/null
      echo \"clear \$c rc=\$? \$(date +%T)\"; tail -2 $O/c\$c.log | cut -c1-1500 ) &
    g=\$((g + 1))
  done; wait
" < /dev/null 2>&1 | grep -v skybox
echo "PARITY_DONE $(date +%T)"
