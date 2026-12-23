#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# tools/rattle.py on RUNS (folders under ROOT/runs) under each of CONDS (NAME:N/kg:N m/kg:decay per 80 ms:chance per step from:to; the
# default: Play2Perfect's one-step pushes, none, OpenAI's lasting ones), one after the other, spread over the 4 GPUs:
# ROOT/runs/OUTDIR/RUN/rattle_NAME.*; EXTRA: more options, e.g. "--update 14000"
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}; OUT=$R2/runs/${OUTDIR:-pushscore}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
CONDS=${CONDS:-push:16.7:1.67:0:0.0012:0.12 nopush:0:0:0:0.0012:0.12 lasting:1:0:0.99:0.00025:0.025}
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for c in $CONDS; do IFS=: read n f t d lo hi <<< \"\$c\"; i=0
    for r in $RUNS; do o=$OUT/\${r##*/}; mkdir -p \$o
      (CUDA_VISIBLE_DEVICES=\$((i%4)) python tools/rattle.py $R2/runs/\$r \$o \$n --repeat ${REPEAT:-4} --set task.push_force=\$f --set task.push_torque=\$t --set task.push_decay=\$d --set task.push_p_lo=\$lo --set task.push_p_hi=\$hi ${EXTRA:-} > \"\$o/\$n.log\" 2>&1; echo \"\$r \$n rc=\$? \$(date +%T)\") &
      i=\$((i+1)); done; wait; done" < /dev/null 2>&1 | grep -v skybox
echo "PUSHSCORE_DONE $(date +%T)"
