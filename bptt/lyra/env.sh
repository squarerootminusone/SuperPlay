# Environment of the BPTT test on Lyra (source it).
export HP_ROOT=/scratch/misterka/p2p-bptt-20261209
export HP_CODE=$HP_ROOT/repro/bptt
module load gcc cuda/12.9.1 2>/dev/null
export PATH=$HP_ROOT/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$HP_ROOT/NablaEngine/src
export DK_CACHE_DIR=$HP_ROOT/cache/dk JAX_COMPILATION_CACHE_DIR=$HP_ROOT/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
