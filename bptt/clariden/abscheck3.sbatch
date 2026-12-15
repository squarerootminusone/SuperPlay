#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:20:00
#SBATCH --job-name=o-abscheck3
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before round 2 of the audit's trainings (absabl_c.txt): the two new options (tools/abscheck.py), the new default
# config against run all_s0's resolved one, then 1 min of training of each of the four arms. Exit 1 if any part fails.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/abscheck3; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code-abs/COMMIT)"
ARMS=$(grep -v '^#' $R2/code-abs/bptt/clariden/absabl_c.txt | sed 's/bench 120/bench 1/')
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $R2/env-abs.sh && export DK_FP64=0 && cd \$HP_CODE
  python - <<'PY'
from nablapo.config import resolve
import dataclasses
f = lambda d, p='': {k2: v2 for k, v in d.items() for k2, v2 in (f(v, p + k + '.') if isinstance(v, dict) else {p + k: v}).items()}
a = f(dataclasses.asdict(resolve('$R2/runs/absabl/all_s0/config.resolved.toml').config)); b = f(dataclasses.asdict(resolve('configs/p2p_tools.toml').config))
print('CONFIG_DIFF', {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)})
PY
  CUDA_VISIBLE_DEVICES=0 python tools/abscheck.py configs/p2p_tools.toml --set task.arm_damping_ratio=0.8 > $O/check_damp.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python tools/abscheck.py configs/p2p_tools.toml --set task.obj_mass_scale=2.0 > $O/check_mass.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python tools/chaincheck.py configs/p2p_tools.toml > $O/check_chain.log 2>&1 &
  wait
  CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $R2/code-abs/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
bad=0
for n in damp mass; do
  grep '^{"check"' $O/check_$n.log | grep -E 'arm_servo|arm_damping|objects|rollout' | cut -c1-1800
  grep -q '"check": "rollout", "finite": true' $O/check_$n.log || { bad=1; tail -5 $O/check_$n.log; }
done
grep '^{"check"' $O/check_chain.log | cut -c1-900; grep -q '"chain_ok": true' $O/check_chain.log || { bad=1; tail -5 $O/check_chain.log; }
for n in $(echo "$ARMS" | awk '{print $2}'); do
  echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-260)"; [ -s $O/$n/DONE ] || bad=1
done
echo "ABSCHECK3_DONE bad=$bad $(date +%T)"; exit $bad
