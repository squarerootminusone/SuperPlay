# Environment of the damping study on Lyra (RTX PRO 6000, fp32); source it.
export HP_ROOT=/scratch/misterka/p2p-damp-20261216
export HP_TREE=${HP_TREE:-$(readlink -f $HP_ROOT/code_now)}   # codes/<commit>, fixed at submission by sub.sh
export HP_CODE=$HP_TREE/bptt
module load gcc cuda/12.9.1 2>/dev/null
export PATH=/scratch/misterka/p2p-time-20261213/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export HP_ENGINE=$HP_ROOT/engines/ne-50112deac5be
export PYTHONPATH=$HP_ROOT/NablaPO/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$HP_ROOT/cache/dk-50112deac5be JAX_COMPILATION_CACHE_DIR=$HP_ROOT/cache/jax NABLAPO_JAX_CACHE=$HP_ROOT/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_CCD_DOUBLE=1 DK_FP64=0 DK_HSCALE=0   # hscale (task.adapt) does not build for sm_120; unused here
