# NablaEngine feat/adj-geom-pool with env-m26.sh's switches; callers set DK_ADJ_GEOM_POOL=0|1 (and optionally
# DK_SM90_FOREST_ADJ_CAP=1 DK_SM90_ADJ_CAP=128|168). AGP_ENGINE names the engine folder under $R2/engines/.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/${AGP_ENGINE:-ne-adjpool} HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-${AGP_ENGINE:-ne-adjpool}
export JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-${AGP_ENGINE:-ne-adjpool} NABLAPO_JAX_CACHE=$R2/cache/jax-${AGP_ENGINE:-ne-adjpool}
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_DEFER_BOX=1 DK_CONTACT_ROLL=3 DK_RF_DIV_OOL=1
