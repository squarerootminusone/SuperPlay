# Environment of the damping study on Clariden (GH200, fp32 with collision in double); source it inside the uenv.
# NablaEngine main at m13 (6111678, the engine of the Clariden P2P rounds since 16 Dec) and the learner copy NablaPO-mem.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217
export HP_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213 R2 R3
export PATH=$HP_ROOT/venv/bin:$PATH NVCC=$(command -v nvcc)
export HP_TREE=${HP_TREE:-$(readlink -f $R3/code_now)} ; export HP_CODE=$HP_TREE/bptt
export HP_ENGINE=$R2/engines/ne-6111678cb946
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-6111678cb946 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m13 NABLAPO_JAX_CACHE=$R2/cache/jax-m13
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=0
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
