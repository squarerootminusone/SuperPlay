#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# CMDS: lines "GPU NAME FP64 command..." run in parallel per GPU (in order per GPU) inside the uenv with obj_env.sh
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
echo "job $SLURM_JOB_ID $(hostname) $(date +%T)"
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 \
  --view=default -- bash -c '
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
for g in 0 1 2 3; do
  ( grep -v "^#" '"$CMDS"' | awk -v g=$g "\$1==g" | while read -r gg name fp cmd; do
      t0=$(date +%s)
      ( source $R2/env.sh; export DK_FP64=$fp CUDA_VISIBLE_DEVICES=$g; cd $R2/code/bptt; eval "$cmd" ) > $R2/logs/$name.log 2>&1
      echo "$name gpu $g rc=$? $(( $(date +%s) - t0 )) s"; tail -3 $R2/logs/$name.log | cut -c1-400
    done ) &
done
wait'
echo "JOB_DONE $(date +%T)"
