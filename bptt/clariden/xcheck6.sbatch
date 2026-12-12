#!/bin/bash
#SBATCH --job-name=hp-xcheck6
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:40:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# fidelity at matched simulated time + soft-onset gradient check: HP_CODE=<code dir>/bptt RUNS=a2a sbatch xcheck6.sbatch
C=${HP_CODE:?}; export HP_CODE
echo "start $(date +%T) node $(hostname) commit $(cat $C/../COMMIT 2>/dev/null) runs ${RUNS:-a2a}"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $C/clariden/node.sh xcheck6.sh ${RUNS:-a2a} 2>&1 | grep -v cuda_timer | cut -c1-3000
echo "JOB_DONE $(date +%T)"
