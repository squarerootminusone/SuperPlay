# As env-mem.sh (the learner copy NablaPO-mem), on NablaEngine main at m17 (b964795) with its speed switches, which are
# off by default and bitwise the same as without (NablaEngine parity/report/status.py), and the code copy this file lies in.
# An arm also needs learner.window.remat=true|task.remat_names=true|%XLA=cbw (timing/nabla_runs.sh) for the full speed.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-b964795 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=${NABLAPO_SRC:-$R2/NablaPO-mem/src}:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-b964795 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m17 NABLAPO_JAX_CACHE=$R2/cache/jax-m17
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
