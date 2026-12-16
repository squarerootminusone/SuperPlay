#!/bin/bash
#SBATCH --job-name=hp-mixed
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:45:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Node 1: a training round (chains.sh ROUND ANGLE, after the prebuild). Node 2: a check script (CHECK, with RUNS).
#   HP_CODE=<code>/bptt ROUND=a8 ANGLE=180 CHECK=xcheck7.sh RUNS=a2a MIN=5 EVERY=25 sbatch clariden/mixed.sbatch
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212; C=${HP_CODE:?}; export HP_CODE
export MIN UPDATES EVERY TAG MJ MJ_PROTO PRE_SETS
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "start $(date +%T) nodes ${nodes[*]} commit $(cat $C/../COMMIT 2>/dev/null) round $ROUND check $CHECK"
srun --nodes=1 --ntasks=1 -w "${nodes[1]}" --cpu-bind=none bash $C/clariden/node.sh $CHECK ${RUNS:-a2a} 2>&1 | grep -v cuda_timer | cut -c1-3000 | sed 's/^/[check] /' &
srun --nodes=1 --ntasks=1 -w "${nodes[0]}" --cpu-bind=none bash $C/clariden/node.sh prebuild.sh "$SLURM_JOB_ID" "${CHECKS:-geom}" 2>&1 | grep -v cuda_timer | cut -c1-600
echo "prebuild done $(date +%T)"
srun --nodes=1 --ntasks=1 -w "${nodes[0]}" --cpu-bind=none bash $C/clariden/node.sh chains.sh "$ROUND" "${ANGLE:-180}" 2>&1 | sed "s/^/[$ROUND] /" &
wait
echo "JOB_DONE $(date +%T)"
