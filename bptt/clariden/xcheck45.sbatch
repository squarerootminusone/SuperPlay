#!/bin/bash
#SBATCH --job-name=hp-xcheck45
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:45:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# contact-time benchmark + exact-time term (node 1, xcheck4.sh) and fidelity + value-carrying correction (node 2,
# xcheck5.sh): HP_CODE=<code dir>/bptt RUNS=a2a sbatch xcheck45.sbatch
C=${HP_CODE:?}; export HP_CODE
echo "start $(date +%T) nodes $SLURM_JOB_NODELIST commit $(cat $C/../COMMIT 2>/dev/null) runs ${RUNS:-a2a}"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $C/clariden/node.sh xcheck4.sh ${RUNS:-a2a} 2>&1 | grep -v cuda_timer | cut -c1-1500 | sed 's/^/[n1] /' &
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $C/clariden/node.sh xcheck5.sh ${RUNS:-a2a} 2>&1 | grep -v cuda_timer | cut -c1-1500 | sed 's/^/[n2] /' &
wait
echo "JOB_DONE $(date +%T)"
