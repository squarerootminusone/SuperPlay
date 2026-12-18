#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# Speed limits on the P2P default of 17 Dec evening, with Play2Perfect's tool masses and with real ones (task.obj_mass=real).
# One node, four trainings (one per GPU): ARMS_FILE (speedmass_*.txt) holds timing/nabla_runs.sh lines. CODE: the code copy
# (R3/codes/<commit> of main), fixed at submission; CONFIG (default configs/p2p_tools.toml). An arm whose run folder holds DONE is skipped. CHECK=1: 2-minute arms.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; RUN=$R3/runs/${OUT:-sm}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $C/COMMIT)"
ARMS=$(grep -v '^#' $C/bptt/clariden/$ARMS_FILE | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
[ -n "${CHECK:-}" ] && ARMS=$(echo "$ARMS" | sed -E 's/ bench [0-9]+$/ bench 2/')
echo "$ARMS" | awk '{print "arm", $1, $2}'
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT &&
   CONFIG=${CONFIG:-configs/p2p_tools.toml} ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
bad=0
for n in $(echo "$ARMS" | awk '{print $2}'); do
  echo "$n DONE=$(cat $RUN/$n/DONE 2>/dev/null) $(tail -1 $RUN/$n/log.jsonl 2>/dev/null | cut -c1-200)"
  [ -n "${CHECK:-}" ] && { grep -q '"update"' $RUN/$n/log.jsonl 2>/dev/null || bad=1; }
done
echo "ROUND_DONE bad=$bad $(date +%T)"; exit $bad
