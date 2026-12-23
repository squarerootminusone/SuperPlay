#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/rattle.py on the newest checkpoint of running arms (ARMS: run dirs under R2/runs, one GPU each), at the play
# step and the training step, into R2/runs/<rundir>/mid-<job>/<arm>; the engine of ENVSH.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; A=(${ARMS:?})
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/${ENVSH:?} && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in ${A[*]}; do o=$R2/runs/\$(dirname \$r)/mid-$SLURM_JOB_ID/\$(basename \$r); mkdir -p \$o
    (CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$r \$o play > \$o/play.log 2>&1; CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$r \$o train_step --set task.play_timestep=0 > \$o/ts.log 2>&1; echo \"\$r done \$(date +%T)\") &
    g=\$((g+1)); done; wait" < /dev/null 2>&1 | grep -v skybox
echo "MIDSCORE_DONE $(date +%T)"
