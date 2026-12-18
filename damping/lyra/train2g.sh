#!/bin/bash
# train2g.sh NAME SEED CHANGES [UPDATES]: as train.sh on half a GPU (a 48 GB slice, about half the speed), for a fixed
# number of updates: what a 75 min run on a whole GPU does.
D=/scratch/misterka/p2p-damp-20261216; N=$1_s$2; U=${4:-9200}
C="run.seed=$2|eval.every=200|run.updates=$U"; [ -n "$3" ] && [ "$3" != - ] && C="$C|$3"
PART=rtx6000_2g.48gb CPUS=4 MEM=22G DEP=$DEP $(dirname $0)/sub.sh $N normal 02:50:00 "export RUN=$D/runs/$N CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none ARMS='0 $N nm $C bench 330'; bash ../timing/nabla_runs.sh; tail -n 3 $D/runs/$N/$N.log | cut -c1-600"
