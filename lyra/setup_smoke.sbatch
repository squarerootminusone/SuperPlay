#!/bin/bash
#SBATCH --job-name=p2p-setup-smoke
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=00:45:00
# Setup, then a short finetune smoke, in one debug-lane job (the lane runs one job per user).
set -uo pipefail
D=${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra
bash "$D/setup.sbatch" || { echo "SETUP_FAILED rc=$?"; exit 1; }
export STAGE=finetune PROBLEM=tight_insertion MAX_EPOCHS=${MAX_EPOCHS:-20} TAG=smoke_ft RESUME=0
bash "$D/train.sbatch"
