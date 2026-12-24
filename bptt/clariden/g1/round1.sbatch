#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=03:00:00
#SBATCH --job-name=g1-round1
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1, round 1 (ARMS_FILE: bptt/clariden/run_arms.sh lines, one per GPU) on configs/g1_play.toml from the
# code copy codes/$CODE (env-m18d.sh), outputs in runs/$RUNDIR. An arm whose folder holds DONE is skipped (requeue).
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
RUN=$R/runs/${RUNDIR:-round1}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $CODE/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/bptt/clariden/run_arms.sh $CODE/bptt/$ARMS_FILE $SNAP/
ARMS=$(grep -v '^#' $CODE/bptt/$ARMS_FILE | while read -r g n rest; do [ -n "$g" ] && { [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; }; done)
echo "$ARMS" | awk 'NF {print "arm", $1, $2}'
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
if [ -n "$ARMS" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/g1_play.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/run_arms.sh" < /dev/null 2>&1 | grep -v skybox
fi
for n in $(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk 'NF {print $2}'); do
  echo "== $n $(ls $RUN/$n/DONE 2>/dev/null)"; grep -m2 -E "Traceback|Error" $RUN/$n.log | cut -c1-300
  python3 - <<PY
import json, glob
L = [json.loads(l) for l in open("$RUN/$n/log.jsonl") if l.startswith("{")]
u = [l for l in L if "update_s" in l]
print("updates", u[-1]["update"] if u else None, "wall_h", round(u[-1]["wall_s"] / 3600, 2) if u else None,
      "update_s median", sorted(x["update_s"] for x in u[5:])[len(u[5:]) // 2] if len(u) > 6 else None)
for f in glob.glob("$RUN/$n/eval_*.json"):
    print(f, open(f).read()[-600:])
PY
done
echo "ROUND1_DONE $(date +%T)"
