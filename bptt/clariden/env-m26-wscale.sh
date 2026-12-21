# As env-m26.sh (NablaEngine m26 15a5ef7 with its speed switches), with the learner copy NablaPO-wscale = NablaPO-mem +
# bptt/nablapo_patches/wscale.patch (antithetic_k, targets.avg_steps, window.noise_range). All options off give
# NablaPO-mem's exact program (bitwise equal).
source "$(dirname "${BASH_SOURCE[0]}")/env-m26.sh"
export PYTHONPATH=$R2/NablaPO-wscale/src:$HP_ENGINE/src:$HP_CODE
