#!/bin/bash
# sub.sh NAME QOS TIME CMD: submit one 1-GPU job on Lyra from the Mac. Call it through cbatch so that the job is recorded:
#   cbatch --cluster Lyra --desc "..." --eta 25m -- damping/lyra/sub.sh NAME QOS TIME CMD
K="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519_scitas misterka@lyra.hpc.epfl.ch"
printf '%s' "$4" | $K "export CMD=\$(cat); cd /scratch/misterka/p2p-damp-20261216; export HP_TREE=\$(readlink -f code_now); sbatch --parsable --qos=$2 --time=$3 --job-name=$1 ${PART:+--partition=$PART} ${CPUS:+--cpus-per-task=$CPUS --mem=$MEM} ${DEP:+--dependency=afterok:$DEP} --export=ALL,CMD,HP_TREE code_now/damping/lyra/job.sbatch" 2>&1 | grep -E "^[0-9]+$|rror|nvalid|fail" | sed -E "s/^([0-9]+)$/Submitted batch job \1/"
