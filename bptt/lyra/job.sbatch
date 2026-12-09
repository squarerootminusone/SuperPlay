#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/misterka/p2p-bptt-20261209/logs/%x-%j.out
# Runs $CMD (a shell command line) in the test's environment, from the code directory.
source /scratch/misterka/p2p-bptt-20261209/repro/bptt/lyra/env.sh
cd "$HP_CODE"
echo "start $(date) on $(hostname) commit $(cat $HP_ROOT/repro/COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
bash -c "$CMD" || rc=$?
echo "JOB_RC=$rc $(date)"
exit $rc
