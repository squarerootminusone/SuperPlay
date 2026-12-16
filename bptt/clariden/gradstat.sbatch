#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:14:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Gradient distributions of trained policies (clariden/gradstat.sh).
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
mkdir -p $D/runs/gradstat
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat $D/repro/COMMIT) list $LIST"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $D/repro/bptt/clariden/node.sh gradstat.sh $LIST
echo "JOB_DONE $(date +%T)"
