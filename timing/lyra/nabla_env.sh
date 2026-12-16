# NablaMimic timing environment on Lyra (RTX PRO 6000 Blackwell, x86_64); source it.
export HP_ROOT=/scratch/misterka/p2p-time-20261213
export HP_CODE=$HP_ROOT/repro/bptt
module load gcc cuda/12.9.1 2>/dev/null
export PATH=$HP_ROOT/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$HP_ROOT/NablaEngine/src
export DK_CACHE_DIR=$HP_ROOT/cache/dk JAX_COMPILATION_CACHE_DIR=$HP_ROOT/cache/jax NABLAPO_JAX_CACHE=$HP_ROOT/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DK_CCD_DOUBLE=1 DK_FP64=0   # the same engine physics as on Clariden (clariden/nabla_env.sh)
export NSYS=/ssoft/spack/fendant/lyra-rtx6000/v2/spack/opt/spack/linux-rhel9-x86_64_v3/gcc-11.4.1/nvhpc-25.11-eekn4grwjaq4yuxaheajewvtrw4gisbe/Linux_x86_64/25.11/profilers/13.0/Nsight_Systems/target-linux-x64/nsys
