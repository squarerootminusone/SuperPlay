#!/bin/bash
# transfer.sh OUT RUN...: late commands (0-3 steps) and tools of twice the mass for the final policies of RUNs (run in a job).
D=/scratch/misterka/p2p-damp-20261216; O=$1; shift
for r in "$@"; do
  python ../damping/transfer.py $D/runs/$r/$r $O --delays 0 1 2 3 --last 1
  python ../damping/transfer.py $D/runs/$r/$r $O --delays 0 --last 1 --tag heavy2 --set task.obj_mass_scale=2.0
done
