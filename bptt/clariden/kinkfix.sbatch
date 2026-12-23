#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Grasp rattle fixes in training (ARMS_FILE, timing/nabla_runs.sh lines, one per GPU) on CFG (configs/p2p_tools.toml) with
# the engine of ENVSH (env-m17.sh), outputs
# in R2/runs/kinkfix; then tools/rattle.py on each arm's last checkpoint under its own config (goals, drops, force,
# force change per step) on every tool from 1 start.
set -uo pipefail
R2=${ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-m17.sh}
RUN=$R2/runs/${RUNDIR:-kinkfix}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $CODE/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $CODE/bptt/$ARMS_FILE $SNAP/
ARMS=$(grep -v '^#' $CODE/bptt/$ARMS_FILE | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
UE="uenv --repo ${UENV_REPO:-/iopsstor/scratch/cscs/wkim/.uenv-images} run pytorch/v2.9.1:v2 --view=default --"
if [ -n "${PRECHECK:-}" ] && [ -n "$ARMS" ]; then   # a check before training (exit 1: stop)
  export RUN UE ENVF CODE; bash $CODE/bptt/$PRECHECK || { echo "PRECHECK stopped the job $(date +%T)"; exit 1; }
fi
if [ -n "$ARMS" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=${CFG:-configs/p2p_tools.toml} ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
fi
echo "TRAIN_DONE $(date +%T)"
# RATTLE_ALSO=NAME:task.a=1+task.b=2 scores each arm once more with those settings (rattle_NAME.json)
ALSO=${RATTLE_ALSO:-}; ALSO_NAME=${ALSO%%:*}; ALSO_SET=""; [ -n "$ALSO" ] && ALSO_SET="--set $(sed 's/+/ --set /g' <<< "${ALSO#*:}")"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for line in \$(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk '{print \$1 \":\" \$2}'); do g=\${line%%:*}; n=\${line##*:}
    (CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $RUN/\$n $RUN/\$n final --repeat ${RATTLE_REPEAT:-1} > $RUN/\$n/rattle.log 2>&1
     [ -n \"${RATTLE_TRAINSTEP:-}\" ] && CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $RUN/\$n $RUN/\$n final_train_step --repeat ${RATTLE_REPEAT:-1} --set task.play_timestep=0 > $RUN/\$n/rattle_ts.log 2>&1
     [ -n \"$ALSO\" ] && CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $RUN/\$n $RUN/\$n $ALSO_NAME --repeat ${RATTLE_REPEAT:-1} $ALSO_SET > $RUN/\$n/rattle_also.log 2>&1) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
for n in $(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk '{print $2}'); do
  echo "== $n $(grep -c '' $RUN/$n/log.jsonl 2>/dev/null) log lines"; grep -a RATTLE $RUN/$n/rattle.log | cut -c1-700 || tail -8 $RUN/$n/rattle.log
  [ -f $RUN/$n/rattle_ts.log ] && grep -a RATTLE $RUN/$n/rattle_ts.log | cut -c1-700
  [ -n "$ALSO" ] && { grep -a RATTLE $RUN/$n/rattle_also.log | cut -c1-700 || tail -8 $RUN/$n/rattle_also.log; }
done
if [ -n "${RECORD:-}" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
    for line in \$(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk '{print \$1 \":\" \$2}'); do g=\${line%%:*}; n=\${line##*:}
      CUDA_VISIBLE_DEVICES=\$g python tools/record.py rollout $RUN/\$n $RUN/\$n/rec --envs 16 --seed 1 --pick \$(seq -s ' ' 0 15) > $RUN/\$n/rec.log 2>&1 &
    done; wait
    for line in \$(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk '{print \$2}'); do python -c \"import mujoco,glob; f=sorted(glob.glob('$RUN/'+'\$line'+'/rec/model_e*.mjb')); m=mujoco.MjModel.from_binary_path(f[0]) if f else None; print('REC', '\$line', 'model timestep ms', round(m.opt.timestep*1e3,3) if m else None)\"; done" < /dev/null 2>&1 | grep -v skybox | grep -a 'REC\|Error\|error'
fi
echo "KINKFIX_DONE $(date +%T)"
