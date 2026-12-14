# P2P objects work on Clariden (GH200): the timing root's venv with this root's patched NablaEngine (0102) and code
export HP_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213 R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
export HP_CODE=$R2/code/bptt
export PATH=$HP_ROOT/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$R2/NablaEngine/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk JAX_COMPILATION_CACHE_DIR=$R2/cache/jax NABLAPO_JAX_CACHE=$R2/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=${DK_FP64:-1}
