#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The 10 h runs' final policies under the play protocol pinned at 1 cm (configs/eval_p2pchain_1cm.toml; training
# tightens to about 1 cm early): the four no-lift runs (runs/absabl/nl10_*) and the four 18 Dec ones (p2p-damp
# runs/h10/h10_*), two per GPU. Results in each run's eval_p2pchain_1cm.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=$R2/${CODE:?}
A=$R2/runs/absabl; H=$R3/runs/h10
PAIRS="$A/nl10_noisy_s0,$H/h10_noisy_s0 $A/nl10_noisy_s1,$H/h10_noisy_s1 $A/nl10_clean_s0,$H/h10_def_s0 $A/nl10_clean_s1,$H/h10_def_s1"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for p in $PAIRS; do
    (for r in \${p//,/ }; do CUDA_VISIBLE_DEVICES=\$g python tools/evalrun.py \$r --protocol configs/eval_p2pchain_1cm.toml > \$r/eval1cm.log 2>&1 < /dev/null; done) &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in $A/nl10_noisy_s0 $A/nl10_noisy_s1 $A/nl10_clean_s0 $A/nl10_clean_s1 $H/h10_noisy_s0 $H/h10_noisy_s1 $H/h10_def_s0 $H/h10_def_s1; do
  python3 - $r <<'PY'
import json, sys
r = sys.argv[1]
try:
    for p in ("2cm", "1cm"):
        e = json.load(open(f"{r}/eval_p2pchain_{p}.json"))["results"]; k = sorted(e, key=int)[-1]; x = e[k]
        print(r.split("/")[-1], p, "update", k, "goals %.2f" % x["goals_per_episode"], ">=1 %.3f" % x["share_1_goal"],
              "force", x.get("force_p5"), x.get("force_p50"), x.get("force_p95"))
except Exception as ex:
    print(r.split("/")[-1], "ERR", ex)
PY
  grep -a -A6 Traceback $r/eval1cm.log | tail -6
done
echo "EVAL1CM_DONE $(date +%T)"
