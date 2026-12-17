#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# One 4 h training on the 1,200 tools (configs/p2p_tools.toml), then its final policy on the 256 evaluation starts.
#   SETUP base  the default of 17 Dec, with friction 1.0 everywhere (the default until noon that day)
#         p2p   Play2Perfect's own reward, all times 0.3
#         near  the near reward as a curve of the mean keypoint distance, up to 40
#         near15  the curve up to 15, so that a goal pays about 300 as in the default (near: 800)
#         fric  friction 1.0 at the fingertips, 0.5 elsewhere (the default since)
#   MIN minutes of training (240); PRE first part of the run's name (h4)
#   SEED; the code copy is read from the link code_four when the job starts, so a fix before that needs no new submission
# The option's own check runs first, and a failure ends the job.
set -uo pipefail
C=$(readlink -f /scratch/misterka/p2p-check-20261217/code_four); source $C/bptt/lyra/env-m15.sh
N=${PRE:-h4}_${SETUP}_s$SEED; export RUN=$R/runs/four; mkdir -p $RUN $R/runs/four_rec; cd $HP_CODE
F0='|task.mu_rest=0'                                   # the other setups keep friction 1.0, as the first eight runs had it
case $SETUP in base) X=$F0; W=;; p2p) X="$F0|task.reward=p2p"; W=p2p;; near) X="$F0|task.near=curve|task.w_near=40"; W=curve;;
  near15) X="$F0|task.near=curve|task.w_near=15"; W=curve;;
  fric) X='|task.mu_rest=0.5'; W=friction;; *) echo "SETUP?"; exit 2;; esac
[ -e $RUN/$N/DONE ] && { echo "$N is done"; exit 0; }
echo "start $(date +%T) $(hostname) $N code=$(cat $C/COMMIT) engine=$(head -1 $HP_ENGINE/ENGINE_COMMIT)"
if [ -n "$W" ]; then
  python tools/rewardcheck.py configs/p2p_tools.toml --which $W > $RUN/$N.check 2>&1
  grep -a '^{"check"' $RUN/$N.check; grep -qa '"pass": true' $RUN/$N.check || { echo "CHECK FAILED"; tail -8 $RUN/$N.check; exit 1; }
fi
FAST=$(cat $R/fast_four 2>/dev/null)                   # speed switches that fourcheck.sbatch found faster, or none
CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none \
  ARMS="0 $N nm eval.every=500|run.seed=$SEED${FAST:+|$FAST}$X bench ${MIN:-240}" bash $C/timing/nabla_runs.sh
echo "TRAIN_DONE $(date +%T) DONE=$(cat $RUN/$N/DONE 2>/dev/null)"
[ -e $RUN/$N/DONE ] || exit 1
python tools/record.py rollout $RUN/$N $R/runs/four_rec/$N --envs 256 --seed 1 --pick $(seq -s ' ' 0 255) > $R/runs/four_rec/$N.log 2>&1
echo "REC rc=$? $(date +%T)"; rm -f $R/runs/four_rec/$N/model_e*.mjb
