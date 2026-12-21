# env-m25d.sh's settings on NablaEngine feat/elliptic-cypool (1209e45, main 35f03c3 + the elliptic rows in cy_pool's
# pre pass): the build that checks the fix before it merges.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-1209e45 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-1209e45 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-ellfix NABLAPO_JAX_CACHE=$R2/cache/jax-ellfix
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CONTACT_ROLL=1 DK_DEFER_BOX=1
