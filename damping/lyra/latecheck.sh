#!/bin/bash
# latecheck.sh OUT [RUN...]: the delay-trained runs (late1, latefit) tested without delays and noise, as the other runs were
# (tag clean: 0-3 steps late; clean_heavy2), and as trained plus 0-2 extra steps (tag p2p); runs trained without delays
# tested under Play2Perfect's delays and noise (tag p2p).
D=/scratch/misterka/p2p-damp-20261216; O=$1
L="task.delay_act=2 task.delay_obs=2 task.delay_obj=9 task.noise_obj_pos=0.01 task.noise_obj_rot=5"
Z="task.delay_act=0 task.delay_obs=0 task.delay_obj=0 task.noise_obj_pos=0.0 task.noise_obj_rot=0.0"
t() { r=$1; shift; python ../damping/transfer.py $D/runs/$r/$r $O --last 1 "$@" 2>&1 | grep -E "^TRANSFER|rror"; }
if [ $# -gt 1 ]; then shift; LR="$*"; ONLY=1; else LR="late1_s0 late1_s1 latefit_s0 latefit_s1"; fi
for r in $LR; do
  t $r --delays 0 1 2 3 --tag clean --set $Z
  t $r --delays 0 --tag clean_heavy2 --set $Z task.obj_mass_scale=2.0
  t $r --delays 0 1 2 --tag p2p
done
[ -n "$ONLY" ] && exit 0
for r in cap1_s0 cap1_s1 capfit_s0 capfit_s1 capfit_s2 default_s0 default_s1 default_s2 cap2x_s0 cap2x_s1 capff_s0 capff_s1; do
  t $r --delays 0 1 2 --tag p2p --set $L
done
