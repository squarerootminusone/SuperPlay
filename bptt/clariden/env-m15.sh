# As env-mem.sh (the learner copy NablaPO-mem), on NablaEngine main at m15 (f158abe) with its speed switches, which are
# off by default and bitwise the same as without (NablaEngine parity/report/status.py), and the code copy this file lies in.
# An arm also needs learner.window.remat=true|task.remat_names=true|%XLA=cbw (timing/nabla_runs.sh) for the full speed.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-f158abe1c72d HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-f158abe1c72d JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m15 NABLAPO_JAX_CACHE=$R2/cache/jax-m15
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
