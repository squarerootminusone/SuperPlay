#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:20:00
#SBATCH --job-name=o-abscheck4
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The default of 16 Dec (configs/p2p_tools.toml: damping ratio 0.8 on arm joints 1-4, critic weight 0.2, the iiwa's real
# torque limits, Play2Perfect's table): its difference from run default_s0's resolved config; tools/abscheck.py on it;
# 3 min of training with that table and with the plane (updates/s); one control step of the engine against MuJoCo C and
# its gradient on both tables (tools/p2pcheck.py, float64). Exit 1 if a build, a rollout or a training fails.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
C=$R2/code-def; O=$R2/runs/abscheck4; mkdir -p $O; rm -rf $O/*
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-mem.sh && export DK_FP64=0 HP_CODE=$C/bptt PYTHONPATH=$R2/NablaPO-mem/src:\$HP_ENGINE/src:$C/bptt && cd \$HP_CODE
  python - <<'PY'
from nablapo.config import resolve
import dataclasses
f = lambda d, p='': {k2: v2 for k, v in d.items() for k2, v2 in (f(v, p + k + '.') if isinstance(v, dict) else {p + k: v}).items()}
a = f(dataclasses.asdict(resolve('$R2/runs/absabl/default_s0/config.resolved.toml').config)); b = f(dataclasses.asdict(resolve('configs/p2p_tools.toml').config))
print('CONFIG_DIFF', {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)})
PY
  CUDA_VISIBLE_DEVICES=0 python tools/abscheck.py configs/p2p_tools.toml > $O/check.log 2>&1 &
  for t in p2p plane; do
    DK_FP64=1 CUDA_VISIBLE_DEVICES=\$([ \$t = p2p ] && echo 3 || echo 0) python tools/p2pcheck.py $O/step_\$t.json --table \$t --hand sharpa --arm --cyl 1 --per 4 --steps 45 --invweight per_world --grad 16 --grad_free --mjnative --tolfloor > $O/step_\$t.log 2>&1 &
  done
  CONFIG=configs/p2p_tools.toml ARMS='1 new_default nm run.seed=0 bench 3
2 new_plane nm run.seed=0|task.table=plane bench 3' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $C/timing/nabla_runs.sh
  wait" < /dev/null 2>&1 | grep -v skybox
bad=0
grep '^{"check"' $O/check.log | grep -E 'arm_servo|arm_damping|"quat"|speed_cost|rollout' | cut -c1-1800
grep -q '"check": "rollout", "finite": true' $O/check.log || { bad=1; tail -5 $O/check.log; }
for n in new_default new_plane; do
  echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-500)"; [ -s $O/$n/DONE ] || bad=1
done
for t in p2p plane; do echo "step_$t $(grep '^{' $O/step_$t.log | cut -c1-1500)"; [ -s $O/step_$t.json ] || { bad=1; tail -5 $O/step_$t.log; }; done
echo "ABSCHECK4_DONE bad=$bad $(date +%T)"; exit $bad
