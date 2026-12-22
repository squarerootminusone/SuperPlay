#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# Check of the evaluators' contact-force percentiles (force_p5/p50/p95 in eval_<protocol>.json): tools/evalrun.py with
# the P2P chain protocol on four finished runs, one per GPU, written under a suffix so the runs' own files stay. Compare
# with tools/dropwhy.py's f5/f50/f95 on the same checkpoints. CODE: the code copy.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in h10/h10_def_s0 h10/h10_noisy_s0 why/w_grip5_s0 why/w_base_s0; do
    CUDA_VISIBLE_DEVICES=\$g python tools/evalrun.py $R3/runs/\$r --protocol configs/eval_p2pchain_2cm.toml --suffix forcecheck > $R3/runs/\$r/forcecheck.log 2>&1 < /dev/null &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in h10/h10_def_s0 h10/h10_noisy_s0 why/w_grip5_s0 why/w_base_s0; do
  echo "== $r"; python3 -c "
import json, sys
d = json.load(open('$R3/runs/$r/eval_p2pchain_2cm_forcecheck.json'))
e = d[-1] if isinstance(d, list) else (list(d.values())[-1] if isinstance(d, dict) and 'goals_per_episode' not in d else d)
print({k: e.get(k) for k in ('goals_per_episode', 'force_p5', 'force_p50', 'force_p95', 'force_steps')})" 2>&1 | tail -2
  grep -a -A6 Traceback $R3/runs/$r/forcecheck.log | tail -6
done
echo "FORCECHECK_DONE $(date +%T)"
