#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=03:00:00
#SBATCH --job-name=g1-round2
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1, round 2, from codes/$CODE (env-m18d.sh), outputs in runs/$RUNDIR: the ARMS_FILE lines
# (bptt/clariden/run_arms.sh, from scratch) and, on WARM_GPUS (seed = position), arms warm-started from the one-hand run
# $SRC (clariden/g1/warmarm.sh) for $HOURS h. Arms whose folder holds DONE are skipped (requeue).
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
RUN=$R/runs/${RUNDIR:-round2}; mkdir -p $RUN
SRC=${SRC:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/absabl/nl10_clean_s0}
HOURS=${HOURS:-2}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE warm=${WARM_GPUS:-} code=$(cat $CODE/COMMIT) src=$SRC"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/bptt/clariden/run_arms.sh $CODE/bptt/$ARMS_FILE $SNAP/
ARMS=$(grep -v '^#' $CODE/bptt/$ARMS_FILE | while read -r g n rest; do [ -n "$g" ] && { [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; }; done)
echo "$ARMS" | awk 'NF {print "arm", $1, $2}'
W=""; s=0
for g in ${WARM_GPUS:-}; do [ -e $RUN/g1warm_s$s/DONE ] || W="$W ( bash clariden/g1/warmarm.sh $g $s ) &"; s=$((s + 1)); done
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 RUN=$RUN SNAP=$SNAP SRC=$SRC HOURS=$HOURS && cd \$HP_CODE &&
   { [ -z \"$ARMS\" ] || CONFIG=configs/g1_play.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none bash $SNAP/run_arms.sh & } ;
   $W wait" < /dev/null 2>&1 | grep -v skybox
for n in $(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk 'NF {print $2}') $(s=0; for g in ${WARM_GPUS:-}; do echo g1warm_s$s; s=$((s + 1)); done); do
  echo "== $n $(ls $RUN/$n/DONE 2>/dev/null)"; grep -m2 -E "Traceback|Error" $RUN/$n.log | cut -c1-300
  python3 - <<PY
import json, glob
L = [json.loads(l) for l in open("$RUN/$n/log.jsonl") if l.startswith("{")]
u = [l for l in L if "update_s" in l]
print("updates", u[-1]["update"] if u else None, "wall_h", round(u[-1]["wall_s"] / 3600, 2) if u else None,
      "update_s median", sorted(x["update_s"] for x in u[5:])[len(u[5:]) // 2] if len(u) > 6 else None)
for f in glob.glob("$RUN/$n/eval_*.json"):
    r = json.load(open(f))["results"]; k = sorted(r, key=int)
    print(f.split("/")[-1], [(int(x), round(r[x]["goals_per_episode"], 2), round(r[x].get("goals_tool", 0), 2)) for x in k[-3:]])
PY
done
echo "ROUND2_DONE $(date +%T)"
