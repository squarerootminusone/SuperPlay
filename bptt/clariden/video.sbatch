#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# Videos of one run's last policy and a GPU load sample (clariden/video.sh). RUN and OUT are paths under runs/.
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
echo "start $(date +%T) node $SLURM_JOB_NODELIST commit $(cat $D/repro/COMMIT) run $RUN"
srun --nodes=1 --ntasks=1 --cpu-bind=none bash $D/repro/bptt/clariden/node.sh video.sh $D/runs/$RUN $D/runs/$OUT
echo "JOB_DONE $(date +%T)"
