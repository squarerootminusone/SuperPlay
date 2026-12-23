# NablaEngine m26 (15a5ef7: m25 + a fixed contact order and the forward's smaller contact code) with env-m25d.sh's
# switches (= env-m18d.sh's: m18's speed switches, DK_DEFER_BOX=1) plus DK_CONTACT_ROLL=3 (the forward's RF contact copies rolled, as the
# adjoint's D1 copies) and DK_RF_DIV_OOL=1 (RF division out of line). Bitwise equal to env-m18d.sh on p2p_tools at 1,024
# worlds (checked on the same engine source as 297ca9a, with hand_pad 0.002, before 5f9398f), so the 20 Dec reference runs (that config) stay valid; Clariden
# job 4245890, SuperPlay branch xspeed runs/m26. 6-minute bench: 0.1711 s per update against env-m18d.sh's 0.1722 (m26
# with env-m18d.sh's switches alone: 0.1745). The P2P default from 21 Dec 2026 (Paul); env-m25d.sh, env-m18d.sh and
# env-m18.sh stay for the runs that used them.
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_ENGINE=$R2/engines/ne-15a5ef7 HP_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-15a5ef7 JAX_COMPILATION_CACHE_DIR=$R2/cache/jax-m26 NABLAPO_JAX_CACHE=$R2/cache/jax-m26
export DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_DEFER_BOX=1 DK_CONTACT_ROLL=3 DK_RF_DIV_OOL=1
