# As env-abs.sh, with the code copy code-mem and the learner copy NablaPO-mem (the timing root's NablaPO plus
# bptt/nablapo_patches/memory.patch) in front of the installed one
source /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/env-abs.sh
export HP_CODE=$R2/code-mem/bptt
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
