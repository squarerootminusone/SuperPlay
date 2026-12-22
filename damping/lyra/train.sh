#!/bin/bash
# train.sh NAME SEED CHANGES [MINUTES]: one full training of the tool task on Lyra (default config + CHANGES, joined by |).
D=/scratch/misterka/p2p-damp-20261216; N=$1_s$2; M=${4:-75}
C="run.seed=$2|eval.every=200"; [ -n "$3" ] && [ "$3" != - ] && C="$C|$3"
$(dirname $0)/sub.sh $N normal 02:15:00 "export RUN=$D/runs/$N CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none ARMS='0 $N nm $C bench $M'; bash ../timing/nabla_runs.sh; bash -c 'exit 0'; tail -n 3 $D/runs/$N/$N.log | cut -c1-600"
