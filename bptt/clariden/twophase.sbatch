#!/bin/bash
#SBATCH --job-name=hp-2phase
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:45:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Two-phase arms (twophase.sh) on two nodes: HP_CODE=<code>/bptt ROUND=a11 ANGLE=180 MIN=5 EVERY=25 sbatch twophase.sbatch
C=${HP_CODE:?}; export HP_CODE MIN EVERY TAG
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "start $(date +%T) nodes ${nodes[*]} commit $(cat $C/../COMMIT 2>/dev/null) round $ROUND"
for i in 0 1; do
  NODE=$i srun --nodes=1 --ntasks=1 -w "${nodes[$i]}" --cpu-bind=none --export=ALL,NODE=$i bash $C/clariden/node.sh twophase.sh "$ROUND" "${ANGLE:-180}" 2>&1 | sed "s/^/[n$i] /" &
done
wait
echo "JOB_DONE $(date +%T)"
