#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --output=/scratch/misterka/p2p-damp-20261216/logs/%x-%j.out
# Runs $CMD (a shell command line) in the study's environment, from the code directory.
export HP_TREE=${HP_TREE:-$(readlink -f /scratch/misterka/p2p-damp-20261216/code_now)}
source $HP_TREE/damping/lyra/env.sh
cd "$HP_CODE"
echo "start $(date) $(hostname) code=$(cat $HP_TREE/COMMIT) engine=$(head -1 $HP_ENGINE/ENGINE_COMMIT)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv,noheader
rc=0; bash -c "$CMD" || rc=$?
echo "JOB_RC=$rc $(date)"; exit $rc
