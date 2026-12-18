#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# One node, four trainings (one per GPU): ARMS_FILE holds timing/nabla_runs.sh lines. An arm whose run folder holds DONE
# is skipped, so the job can be resubmitted. HP_TREE (the code copy) is fixed at submission. CHECK=1: 2-minute arms.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; RUN=$R3/runs/${OUT:-r15}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $HP_TREE/COMMIT)"
PIN=$(sed -n 's/^# code: \([0-9a-f]*\).*/\1/p' $HP_TREE/$ARMS_FILE | head -1)   # an arms file tied to one code copy
[ -z "$PIN" ] || [ "$PIN" = "$(cat $HP_TREE/COMMIT)" ] || { echo "ARMS PIN: $ARMS_FILE needs code $PIN"; exit 1; }
ARMS=$(grep -v '^#' $HP_TREE/$ARMS_FILE | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
[ -n "${CHECK:-}" ] && ARMS=$(echo "$ARMS" | sed -E 's/ bench [0-9]+$/ bench 2/')
echo "$ARMS" | awk '{print "arm", $1, $2}'
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "export HP_TREE=$HP_TREE && source $HP_TREE/damping/clariden/env.sh && cd \$HP_CODE && python -c 'import handplay, nablapo; print(\"imports ok\")' &&
   CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $HP_TREE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
for n in $(echo "$ARMS" | awk '{print $2}'); do echo "$n DONE=$(cat $RUN/$n/DONE 2>/dev/null) $(tail -1 $RUN/$n/log.jsonl 2>/dev/null | cut -c1-160)"; done
echo "ROUND_DONE $(date +%T)"
