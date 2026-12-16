#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Clips of the last policies of the runs listed in clariden/$LIST (clariden/videos.sh).
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat ${HP_CODE:-$D/repro/bptt}/../COMMIT 2>/dev/null) list $LIST"
C=${HP_CODE:-$D/repro/bptt}; export HP_CODE=$C
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $C/clariden/node.sh videos.sh $LIST
echo "JOB_DONE $(date +%T)"
