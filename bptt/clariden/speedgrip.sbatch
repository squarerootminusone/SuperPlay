#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs3/%x-%j.out
# Update speed with and without task.grip_r0, the trainer's stage timers on (arms with mode "timers"): ARMS_FILE lines as
# in timing/nabla_runs.sh, outputs in R2/runs/RUNDIR; then each arm's updates/s and mean seconds per stage.
set -uo pipefail
R2=${ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-m28d.sh}
RUN=$R2/runs/${RUNDIR:-speedgrip}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arms=$ARMS_FILE code=$(cat $CODE/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $CODE/bptt/$ARMS_FILE $SNAP/
ARMS=$(grep -v '^#' $CODE/bptt/$ARMS_FILE)
UE="uenv --repo ${UENV_REPO:-/iopsstor/scratch/cscs/wkim/.uenv-images} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=${CFG:-configs/p2p_tools.toml} ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
python3 - $RUN $(grep -v '^#' $CODE/bptt/$ARMS_FILE | awk '{print $2}') <<'PY'
import json, sys
run = sys.argv[1]
for n in sys.argv[2:]:
    try:
        L = [json.loads(l) for l in open(f"{run}/{n}/log.jsonl") if l.strip()]
    except OSError:
        print("SPEED", n, "no log"); continue
    L = [d for d in L if "update" in d and "wall_s" in d]
    if len(L) < 20:
        print("SPEED", n, "too few lines", len(L)); continue
    a, b = L[len(L) // 4], L[-1]                      # skip the first quarter (warm-up)
    st = [d["stage_s"] for d in L[len(L) // 4:] if "stage_s" in d]
    keys = sorted({k for s in st for k in s})
    mean = {k: round(sum(s.get(k, 0) for s in st) / max(len(st), 1) * 1e3, 2) for k in keys}
    print("SPEED", n, "updates", b["update"], "rate %.3f/s" % ((b["update"] - a["update"]) / (b["wall_s"] - a["wall_s"])),
          "stage_ms", json.dumps(mean))
PY
echo "SPEED_DONE $(date +%T)"
