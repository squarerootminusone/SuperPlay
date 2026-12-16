# Lyra environment of the 4 h runs of 17 Dec: NablaEngine m15 (f158abe) with its speed switches (bitwise the same results),
# the learner NablaPO e5ff5c1 as the damping study had it (a copy), own caches. C: the code copy.
R=/scratch/misterka/p2p-check-20261217
module load gcc cuda/12.9.1 2>/dev/null
export PATH=/scratch/misterka/p2p-time-20261213/venv/bin:$PATH; export NVCC=$(command -v nvcc)
export HP_ENGINE=$R/engines/ne-f158abe1c72d HP_CODE=$C/bptt
export PYTHONPATH=$R/NablaPO/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R/cache/dk-f158abe1c72d JAX_COMPILATION_CACHE_DIR=$R/cache/jax-m15 NABLAPO_JAX_CACHE=$R/cache/jax-m15
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DK_CCD_DOUBLE=1 DK_FP64=0 DK_HSCALE=0
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
