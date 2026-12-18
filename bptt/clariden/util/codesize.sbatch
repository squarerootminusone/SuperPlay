#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# Code size of the engine's kernels on the P2P tool scene: a fresh build of ENGINE with -lineinfo whose build directory is
# kept (DK_KEEP_WORK=1), then codesize.py per kernel (SASS per source line and device function), joined with the
# srcncu run's per-instruction profile when given (NCUDIR). Optional: TAG (cache and output name), EXTRA_ENV (VAR=VALUE
# ... for the build, e.g. a code-size switch). CODE: the code copy.
set -uo pipefail
U=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218; C=${CODE:?}; E=${ENGINE:?}; T=${TAG:-base}
OUTD=$U/runs/codesize/$T; CACHE=$U/cache/dk-keep-$T; rm -rf $CACHE; mkdir -p $OUTD $CACHE
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) engine=$(head -1 $E/ENGINE_COMMIT) tag=$T env=[${EXTRA_ENV:-}]"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false HP_ENGINE=$E DK_CACHE_DIR=$CACHE
  export PYTHONPATH=$U/NablaPO-util/src:$E/src:\$HP_CODE DK_KEEP_WORK=1 DK_NVCC_EXTRA=-lineinfo ${EXTRA_ENV:-}
  cd \$HP_CODE && t0=\$SECONDS && CUDA_VISIBLE_DEVICES=0 python tools/bitcheck.py configs/p2p_tools.toml --out $OUTD/bit.npz --n 1024 > $OUTD/bit.log 2>&1
  echo \"build+bitcheck rc=\$? \$((SECONDS - t0)) s\"; grep 'kept the build' $OUTD/bit.log | tail -3
  W=\$(ls -td $CACHE/build_* | head -1); echo work \$W; ls \$W | head -30
  for k in k_adjoint k_pre k_post; do
    for u in \$(cd \$W && grep -l \"__global__ void [A-Z_( )]*\$k(\" *.cu); do
      echo \"== \$k in \$u\"; python $C/bptt/clariden/util/codesize.py \$W \$u \$k \${NCUDIR:+--ncu \$NCUDIR/src_\$(echo \${k#k_} | sed s/adjoint/adj/)_sass.csv} > $OUTD/\${k}_\${u%.cu}.txt 2>&1; head -3 $OUTD/\${k}_\${u%.cu}.txt
    done
  done
  for so in $CACHE/*.so; do cuobjdump -res-usage \$so 2>&1 | grep -A1 -E 'k_(adjoint|post|pre)[^a-z_]'; done > $OUTD/resusage.txt
" < /dev/null 2>&1 | grep -v skybox
echo "CODESIZE_DONE $(date +%T)"
