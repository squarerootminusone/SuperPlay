# NablaMimic timing environment on Clariden (GH200, aarch64); source it inside the uenv (clariden/time.sbatch).
export HP_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213
export HP_CODE=$HP_ROOT/repro/bptt
export PATH=$HP_ROOT/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$HP_ROOT/NablaEngine/src
export DK_CACHE_DIR=$HP_ROOT/cache/dk JAX_COMPILATION_CACHE_DIR=$HP_ROOT/cache/jax NABLAPO_JAX_CACHE=$HP_ROOT/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# as bptt/clariden/env.sh: sm_90 engine features on (same physics as Lyra), wide Cholesky solve, double CCD, fp32 build
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=0
export NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
