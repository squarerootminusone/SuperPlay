#!/bin/bash
# rescore.sh OUT RUN...: the final policies of RUNs under goal rules with a rotation limit and reachable goals (in a job).
D=/scratch/misterka/p2p-damp-20261216; O=$1; shift
NEW="task.p2p_goal_bank=p2p_reach_v1.npz task.p2p_goal_clear=0.01"
for r in "$@"; do
  t() { tag=$1; shift; python ../damping/transfer.py $D/runs/$r/$r $O --delays 0 --last 1 --tag $tag "$@" 2>&1 | grep -E "^TRANSFER|rror"; }
  t old
  t reach --set $NEW
  for a in 10 15 20 30; do t reach_rot$a --set $NEW task.p2p_rot_tol=$a; done
  t old_rot15 --set task.p2p_rot_tol=15
done
