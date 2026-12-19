#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Trains logcheck.txt's two 4-minute arms (runs/logcheck) and prints the logged rew/ keys and updates/s.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; RUN=$R2/runs/logcheck-$SLURM_JOB_ID; mkdir -p $RUN
ARMS=$(grep -v '^#' $C/bptt/clariden/logcheck.txt)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE &&
  CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox | tail -3
for a in lt_off lt_cur lt_on lt_off2; do python3 - $RUN/$a <<'PY'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1] + "/log.jsonl") if l.startswith('{"update"')]
x = L[-1]; f = lambda v: v[-1] if isinstance(v, list) else v
rew = {k: round(f(v), 4) for k, v in x.items() if k.startswith("rew/")}
mid = [l for l in L if l["wall_s"] > 90]
print(sys.argv[1].split("/")[-1], "update", x["update"], "upd/s after 90 s %.2f" % ((mid[-1]["update"] - mid[0]["update"]) / (mid[-1]["wall_s"] - mid[0]["wall_s"])), rew)
tol = [f(l.get("rew/p2p_tol", -9)) for l in L]; g = [f(l.get("rew/gema", -9)) for l in L]
print("  p2p_tol first/last", tol[:1], tol[-1:], "gema last", g[-1:])
PY
done
