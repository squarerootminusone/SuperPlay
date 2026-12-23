#!/bin/bash
# Before training on a newer engine: tools/bitcheck.py of the default config on ENVF against m25's saved run
# (runs/kinkfix6/precheck-4246423/m25.npz, the round's baselines' engine). Exit 1 (stop) unless bitwise equal.
set -uo pipefail
O=$RUN/precheck-$SLURM_JOB_ID; mkdir -p $O
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=0 && cd \$HP_CODE &&
  python tools/bitcheck.py configs/p2p_tools.toml --out $O/new.npz > $O/new.log 2>&1 && python tools/bitcheck.py --compare $R2/runs/kinkfix6/precheck-4246423/m25.npz $O/new.npz" < /dev/null 2>&1 | grep -v skybox
rc=${PIPESTATUS[0]}; echo "PRECHECK bitcheck vs m25 rc=$rc"; exit $rc
