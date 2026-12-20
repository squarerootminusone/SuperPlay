# env-m18d.sh's settings on NablaEngine m25 (e0de80a, 20 Dec 2026, the newest tag): m19-m25 add child width 16, per-world
# parameters with the elliptic cone (m20), condim-4 anchors, cheaper anchor bookkeeping, fingertip twist, soft joints and
# deformables, all opt-in; the same speed switches plus DK_DEFER_BOX=1. The P2P engine from 21 Dec 2026 (Paul); runs on
# env-m18d.sh stay there. Arms also set learner.window.remat=true|task.remat_names=true|%XLA=cbw.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-e0de80a HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-e0de80a JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m25 NABLAPO_JAX_CACHE=$R2/cache/jax-m25
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CONTACT_ROLL=1 DK_DEFER_BOX=1
