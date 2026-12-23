#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# tools/rattle.py on RUNS (folders under ROOT/runs) with the random pushes on the tool and without, spread over the 4 GPUs:
# ROOT/runs/OUTDIR/RUN/rattle_push.* and rattle_nopush.*; EXTRA: more options, e.g. "--update 14000"
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}; OUT=$R2/runs/${OUTDIR:-pushscore}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  i=0; for r in $RUNS; do o=$OUT/\${r##*/}; mkdir -p \$o
    for c in push:16.7:1.67 nopush:0:0; do IFS=: read n f t <<< \"\$c\"
      (CUDA_VISIBLE_DEVICES=\$((i%4)) python tools/rattle.py $R2/runs/\$r \$o \$n --repeat ${REPEAT:-4} --set task.push_force=\$f --set task.push_torque=\$t ${EXTRA:-} > \"\$o/\$n.log\" 2>&1; echo \"\$r \$n rc=\$? \$(date +%T)\") &
      i=\$((i+1)); done; done; wait" < /dev/null 2>&1 | grep -v skybox
echo "PUSHSCORE_DONE $(date +%T)"
