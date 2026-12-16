#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Trainings of the audit's options (ARMS_FILE: timing/nabla_runs.sh lines, one per GPU) from the code copy code-abs
# (env-abs.sh), outputs in R2/runs/absabl. An arm whose run folder holds DONE is skipped, so the job can be requeued.
# Afterwards every finished arm's final policy is recorded on all 256 evaluation starts (runs/absabl_rec/NAME).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
# CODE, ENVF: another code copy and environment file (the learner round: code-mem, code-mem/bptt/clariden/env-mem.sh)
# TASKO: the --set options before every arm's own (' ': none, the config file decides)
CODE=$R2/${CODE:-code-abs}; ENVF=$R2/${ENVF:-env-abs.sh}
RUN=$R2/runs/absabl; REC=$R2/runs/absabl_rec; mkdir -p $RUN $REC
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $CODE/COMMIT)"
# gate: the all-options check (clariden/abscheck2.sbatch) must have passed
C=$R2/runs/abscheck2            # (round 2, absabl_c.txt: submitted with --dependency=afterok on abscheck3.sbatch)
if ! { [ -e $C/smoke_all/DONE ] && grep -q '"check": "rollout", "finite": true' $C/check_all.log; }; then
  echo "GATE: the all-options check has not passed ($C); nothing trained"; exit 1
fi
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $ARMS_FILE $SNAP/
ARMS=$(grep -v '^#' $ARMS_FILE | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
echo "$ARMS" | awk '{print "arm", $1, $2}'
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
if [ -n "$ARMS" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=${CONFIG:-configs/bptt.toml} ARMS='$ARMS' TASK_OVERRIDE='${TASKO:-task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true}' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
fi
echo "TRAIN_DONE $(date +%T)"
for line in $(grep -v '^#' $ARMS_FILE | awk '{print $1 ":" $2}'); do
  g=${line%%:*}; n=${line##*:}
  [ -e $RUN/$n/DONE ] && [ ! -e $REC/$n/record.npz ] || continue
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
    source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 ${REC_SET:+--set $REC_SET} --pick \$(seq -s ' ' 0 255) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e*.mjb" < /dev/null 2>&1 | grep -v skybox &
done
wait
ls -la $REC/*/record.npz 2>/dev/null
echo "ABSABL_DONE $(date +%T)"
