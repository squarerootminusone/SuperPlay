#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Clips of the last policies of the runs listed in clariden/$LIST (clariden/videos.sh).
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat $D/repro/COMMIT) list $LIST"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $D/repro/bptt/clariden/node.sh videos.sh $LIST
echo "JOB_DONE $(date +%T)"
