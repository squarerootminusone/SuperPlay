# env-m28d.sh (NablaEngine m28 7fee353, NablaPO-mem 7f31974, same switches) with every file on /capstor, for iopsstor outages.
# Jobs: ROOT=$R2, UENV_REPO=/capstor/scratch/cscs/paulmist/ne-implicit/.uenv, --output on /capstor. The venv belongs to
# p2p-g1-cap (read only here).
export R2=/capstor/scratch/cscs/paulmist/p2p-cap28
export HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) HP_ENGINE=$R2/engines/ne-7fee353
export PATH=/capstor/scratch/cscs/paulmist/p2p-g1-cap/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-7fee353 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m28 NABLAPO_JAX_CACHE=$R2/cache/jax-m28
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=${DK_FP64:-1}
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CONTACT_ROLL=1 DK_DEFER_BOX=1
