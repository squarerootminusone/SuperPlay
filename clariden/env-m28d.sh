# env-m25d.sh's settings on NablaEngine m28 (7fee353, 21 Dec 2026): m26 fixed contact order and m27 ring modes (opt-in),
# the patches-to-ifs refactor (byte-identical), and m28's fix of the elliptic cone with the cylinder job pool
# (DK_CY_POOL=1), so task.cone=elliptic runs with every speed switch. Pyramidal P2P is bitwise equal to m25 (bitcheck,
# 21 Dec). The P2P engine from 21 Dec 2026 (Paul). Arms also set learner.window.remat=true|task.remat_names=true|%XLA=cbw.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-7fee353 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-7fee353 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m28 NABLAPO_JAX_CACHE=$R2/cache/jax-m28
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CONTACT_ROLL=1 DK_DEFER_BOX=1
