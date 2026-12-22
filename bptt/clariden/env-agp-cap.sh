# NablaEngine feat/adj-geom-pool on /capstor (zero /iopsstor dependency, for /iopsstor outages).
# Uses p2p-g1-cap's venv (read-only) and p2p-cap28's NablaPO-mem (read-only).
export R2=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
export HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HP_ENGINE=$R2/engines/${AGP_ENGINE:-ne-adjpool}
export PATH=/capstor/scratch/cscs/paulmist/p2p-g1-cap/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=/capstor/scratch/cscs/paulmist/p2p-cap28/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-${AGP_ENGINE:-ne-adjpool}
export JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-${AGP_ENGINE:-ne-adjpool} NABLAPO_JAX_CACHE=$R2/cache/jax-${AGP_ENGINE:-ne-adjpool}
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=${DK_FP64:-0}
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_DEFER_BOX=1 DK_CONTACT_ROLL=3 DK_RF_DIV_OOL=1
