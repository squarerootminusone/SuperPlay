#!/bin/bash
#SBATCH --job-name=p2p-smoke
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=00:55:00
# Finetune smoke (gates the long jobs), then a play-pretraining speed test (does not gate).
set -uo pipefail
D=${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra
( export STAGE=finetune PROBLEM=tight_insertion MAX_EPOCHS=${FT_EPOCHS:-20} TAG=smoke_ft RESUME=0; bash "$D/train.sbatch" ); rc=$?
echo "FT_SMOKE_RC=$rc"
if [ $rc -eq 0 ] && [ "${PLAY:-1}" = 1 ]; then
  ( export STAGE=play MAX_EPOCHS=${PLAY_EPOCHS:-30} TAG=smoke_play RESUME=0 INIT=scratch; bash "$D/train.sbatch" ); echo "PLAY_SMOKE_RC=$?"
fi
exit $rc
