#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:09:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Engine and training timings under several build settings (clariden/speedtest2.sh).
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat $D/repro/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $D/repro/bptt/clariden/node.sh speedtest2.sh ${TAG:-speedtest2}
echo "JOB_DONE $(date +%T)"
