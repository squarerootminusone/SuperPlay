# Environment of the BPTT ablations on Clariden (GH200, aarch64). Source it inside the uenv (see node.sh), which
# provides nvcc 12.9 and g++ 14 for the engine's build.
export HP_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
export HP_CODE=${HP_CODE:-$HP_ROOT/repro/bptt}
# The engine setup.sh clones and patches ($HP_ROOT/NablaEngine); the 12 Dec root also holds a hand-made copy with
# patch 0101, engines/NablaEngine-hs, which its runs used and which stays the default where it exists.
_hs=$HP_ROOT/engines/NablaEngine-hs; [ -d $_hs ] || _hs=$HP_ROOT/NablaEngine
export HP_ENGINE=${HP_ENGINE:-$_hs}
export PATH=$HP_ROOT/venv/bin:$PATH
export NVCC=$(command -v nvcc)
export PYTHONPATH=$HP_CODE:$HP_ENGINE/src
export DK_CACHE_DIR=$HP_ROOT/cache/dk JAX_COMPILATION_CACHE_DIR=$HP_ROOT/cache/jax NABLAPO_JAX_CACHE=$HP_ROOT/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# sm_90 builds hold back two engine features by default (nablaengine.cuda.forest_hold_defines); switched on so the
# physics is the one of the Lyra (sm_120) runs.
export DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1
# The engine also holds back its wide Cholesky solve (and with it the reuse of the Newton factor) for 36 to 48 DoF on
# sm_90. Switched on: same physics against MuJoCo C and same gradient check (job 4150488), an update 1.3 to 1.5 times
# faster and no longer slower once the policy holds the object (job 4150668).
export DK_FOREST_CHOL_WIDE=1
# Engine = public NablaEngine e1ec350 + every patch of the nabla-objects branch as of 12 Dec (0001-0018, 9245b63) and
# this branch's own (bptt/engine_patches).
# Patch 0005 runs the convex-pair collision forward in double when this is set.
export DK_CCD_DOUBLE=1
# Patch 0009 builds the engine in float64 unless DK_FP64=0. The training code is float32 throughout (the fp64 FFI
# needs x64 arrays), so float32 here, as in the earlier rounds.
export DK_FP64=${DK_FP64:-0}
# This branch's engine patch forest_engine.hscale: the step's friction input scales each world's step (task.adapt).
# With the input at 1 (every other run) the results are the plain engine's, bit for bit (tools/hscheck.py).
export DK_HSCALE=${DK_HSCALE:-1}
