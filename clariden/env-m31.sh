# NablaEngine main past m31 (32ea3a8, 24 Dec 2026): m31 P2P defaults (DK_FFI_CMDBUF, DK_IW_HOIST, DK_CY_POOL,
# DK_DEFER_CYL, DK_SORT_CONTACTS, DK_CONTACT_ROLL=3, DK_CCD_DOUBLE built in) plus pooled box-box / capsule-box
# contact-geometry adjoints (DK_ADJ_GEOM_POOL=1) and deferred box collisions (DK_DEFER_BOX=1).
# Arms also set learner.window.remat=true|task.remat_names=true|%XLA=cbw.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export DK_FP64=${DK_FP64:-0}
export HP_ENGINE=$R2/engines/ne-32ea3a8 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-32ea3a8 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m31 NABLAPO_JAX_CACHE=$R2/cache/jax-m31
unset DK_CONTACT_ROLL DK_FOREST_CHOL_WIDE DK_FOREST_CCD_COOP DK_FOREST_FREE_GYRO DK_CCD_DOUBLE
export DK_ADJ_GEOM_POOL=1 DK_DEFER_BOX=1 DK_CCD_NT=2 DK_RF_DIV_OOL=1
