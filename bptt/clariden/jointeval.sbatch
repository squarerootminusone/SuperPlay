#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Check of the chain evaluator's joint speeds (speed_j1..7, speed_arm123, speed_wrist567, speed_hand, wrist_over_arm,
# hand_over_arm in eval_<protocol>.json): tools/evalrun.py on four finished runs, one per GPU, under a suffix so the
# runs' own files stay. Compare with tools/jointuse.py on their recordings. CODE: the code copy.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; RUNS="sp_050_s0 rc_nobonusfar_s0 rc_noreachlift_s0 rc_min_s0"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in $RUNS; do
    CUDA_VISIBLE_DEVICES=\$g python tools/evalrun.py $R2/runs/absabl/\$r --protocol configs/eval_p2pchain_2cm.toml --suffix jointcheck > $R2/runs/absabl/\$r/jointcheck.log 2>&1 < /dev/null &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in $RUNS; do
  echo "== $r"; python3 -c "
import json
d = json.load(open('$R2/runs/absabl/$r/eval_p2pchain_2cm_jointcheck.json'))
e = d[-1] if isinstance(d, list) else (list(d.values())[-1] if isinstance(d, dict) and 'goals_per_episode' not in d else d)
e = e if 'goals_per_episode' in e else list(e.values())[-1]
print({k: v for k, v in e.items() if k.startswith(('goals_per', 'speed_', 'wrist_', 'hand_'))})" 2>&1 | tail -2
  grep -a -A6 Traceback $R2/runs/absabl/$r/jointcheck.log | tail -6
done
echo "JOINTEVAL_DONE $(date +%T)"
