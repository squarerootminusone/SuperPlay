#!/bin/bash
#SBATCH --job-name=hp-xcheck
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:40:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# checks of the hscale engine patch, the task options adapt / jump / calls, and the direct gradient check:
# HP_CODE=<code dir>/bptt RUNS=a1 sbatch xcheck.sbatch
C=${HP_CODE:?}; export HP_CODE
echo "start $(date +%T) node $(hostname) commit $(cat $C/../COMMIT 2>/dev/null) runs ${RUNS:-a1}"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $C/clariden/node.sh xcheck.sh ${RUNS:-a1} 2>&1 | grep -v cuda_timer | cut -c1-900
echo "JOB_DONE $(date +%T)"
