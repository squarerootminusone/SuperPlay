#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Is ellfix's float32 gradient difference with and without the cooperative adjoint (elliptic) rounding? GPU 0: the
# default (pyramidal) without it, against ellfix's pyramidal run with it; GPUs 1, 2: elliptic impratio 3 in float64
# (256 worlds), with and without it.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/env-ellfix.sh
P=$R2/runs/ellfix/${PREV:?}; O=$R2/runs/ellfix/$SLURM_JOB_ID; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
ELL="--set task.cone=elliptic task.impratio=3"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && cd \$HP_CODE
  (CUDA_VISIBLE_DEVICES=0 DK_FP64=0 DK_FOREST_CONTACT_COOP=0 python tools/bitcheck.py configs/p2p_tools.toml --out $O/pyr_nocoop.npz > $O/pyr_nocoop.log 2>&1; echo \"pyr_nocoop rc=\$?\") &
  (CUDA_VISIBLE_DEVICES=1 DK_FP64=1 python tools/bitcheck.py configs/p2p_tools.toml --n 256 --out $O/ell64_coop.npz $ELL > $O/ell64_coop.log 2>&1; echo \"ell64_coop rc=\$?\") &
  (CUDA_VISIBLE_DEVICES=2 DK_FP64=1 DK_FOREST_CONTACT_COOP=0 python tools/bitcheck.py configs/p2p_tools.toml --n 256 --out $O/ell64_nocoop.npz $ELL > $O/ell64_nocoop.log 2>&1; echo \"ell64_nocoop rc=\$?\") &
  wait
  echo '== pyramidal coop vs nocoop (float32)'; python tools/bitcheck.py --compare $P/pyr.npz $O/pyr_nocoop.npz
  echo '== elliptic coop vs nocoop (float64)'; python tools/bitcheck.py --compare $O/ell64_coop.npz $O/ell64_nocoop.npz
  python -c \"
import numpy as np
for a, b, n in (('$P/ell_coop.npz', '$P/ell_nocoop.npz', 'elliptic f32'), ('$P/pyr.npz', '$O/pyr_nocoop.npz', 'pyramidal f32'), ('$O/ell64_coop.npz', '$O/ell64_nocoop.npz', 'elliptic f64')):
    x, y = np.load(a)['grad'], np.load(b)['grad']
    print('ELLFIX2', n, 'grad max |diff| %.2e, max |grad| %.2e, relative to the largest %.2e, differing %.3f' % (np.abs(x - y).max(), np.abs(y).max(), np.abs(x - y).max() / np.abs(y).max(), (x != y).mean()))
\"" < /dev/null 2>&1 | grep -v skybox
echo "ELLFIX2_DONE $(date +%T)"
