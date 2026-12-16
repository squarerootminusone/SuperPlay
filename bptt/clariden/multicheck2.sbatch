#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:04:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Several box sizes in one build: checks against MuJoCo C, speed and a short training (clariden/multicheck.sh).
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat $D/repro/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $D/repro/bptt/clariden/node.sh multicheck2.sh ${TAG:-multicheck2}
echo "JOB_DONE $(date +%T)"
