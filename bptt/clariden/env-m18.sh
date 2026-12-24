# As env-m17.sh, on NablaEngine main at m18 (bbb7741) with DK_CONTACT_ROLL=1 added to m17's speed switches: the
# backward kernel's box-box and capsule-box loops kept rolled (k_adjoint 403 -> 357 KB), bitwise equal to m17 on the
# P2P tool scene and 1.8% faster per update at 1,024 worlds (NablaEngine parity/report/status.py, m18). The P2P default
# from 18 Dec 2026; env-m17.sh stays for the runs that used it.
# An arm also needs learner.window.remat=true|task.remat_names=true|%XLA=cbw (bptt/clariden/run_arms.sh) for the full speed.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-bbb7741 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-bbb7741 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m18 NABLAPO_JAX_CACHE=$R2/cache/jax-m18
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CONTACT_ROLL=1
