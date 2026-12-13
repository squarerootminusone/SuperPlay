#!/bin/bash
#SBATCH --job-name=hp-a16
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:20:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Round a16 (a16.sh): HP_CODE=<code>/bptt MIN=5 sbatch a16.sbatch
C=${HP_CODE:?}; export HP_CODE MIN
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "start $(date +%T) nodes ${nodes[*]} commit $(cat $C/../COMMIT 2>/dev/null)"
for i in 0 1; do
  srun --nodes=1 --ntasks=1 -w "${nodes[$i]}" --cpu-bind=none --export=ALL,NODE=$i bash $C/clariden/node.sh a16.sh 2>&1 | grep -v cuda_timer | cut -c1-6000 | sed "s/^/[n$i] /" &
done
wait
echo "JOB_DONE $(date +%T)"
