#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# tools/rattle.py on the last checkpoint of up to four runs (RUNS, paths under ROOT/runs), one GPU each: NAME at the play
# step, then NAME_train_step at the training step.
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for n in $RUNS; do D=$R2/runs/\$n
    ( export CUDA_VISIBLE_DEVICES=\$g
      python tools/rattle.py \$D \$D ${NAME:?} --repeat 2 > \$D/rattle_$NAME.log 2>&1; echo \"\$n play step rc=\$? \$(date +%T)\"
      python tools/rattle.py \$D \$D ${NAME}_train_step --repeat 2 --set task.play_timestep=0 > \$D/rattle_${NAME}_ts.log 2>&1; echo \"\$n training step rc=\$? \$(date +%T)\" ) &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
echo "RATTLE_DONE $(date +%T)"
