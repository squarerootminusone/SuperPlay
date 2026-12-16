#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:20:00
#SBATCH --job-name=o-abscheck5
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The default of 16 Dec on NablaEngine m13 with its speed switches (env-m13.sh), as abscheck4.sbatch did on the old engine:
# tools/abscheck.py; 3 min of training of round 5's "after" and "before" setups (updates/s) and the recording of the
# first; one control step against MuJoCo C and its gradient on both tables (float64). Exit 1 if any of it fails.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
C=$R2/code-m13; O=$R2/runs/abscheck5; mkdir -p $O; rm -rf $O/*
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m13.sh && export DK_FP64=0 && cd \$HP_CODE
  python - <<'PY'
from nablapo.config import resolve
import dataclasses
f = lambda d, p='': {k2: v2 for k, v in d.items() for k2, v2 in (f(v, p + k + '.') if isinstance(v, dict) else {p + k: v}).items()}
a = f(dataclasses.asdict(resolve('$R2/runs/absabl/default_s0/config.resolved.toml').config)); b = f(dataclasses.asdict(resolve('configs/p2p_tools.toml').config))
print('CONFIG_DIFF', {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)})
PY
  CUDA_VISIBLE_DEVICES=0 python tools/abscheck.py configs/p2p_tools.toml > $O/check.log 2>&1 &
  for t in p2p plane; do
    DK_FP64=1 CUDA_VISIBLE_DEVICES=\$([ \$t = p2p ] && echo 3 || echo 0) python tools/p2pcheck.py $O/step_\$t.json --table \$t --hand sharpa --arm --cyl 1 --per 4 --steps 45 --invweight per_world_mass --grad 16 --grad_free --mjnative --tolfloor > $O/step_\$t.log 2>&1 &
  done
  CUDA_VISIBLE_DEVICES=1 python tools/goalcheck.py configs/p2p_tools.toml > $O/goals_after.log 2>&1 & G1=\$!
  CUDA_VISIBLE_DEVICES=2 python tools/goalcheck.py configs/p2p_tools.toml --set task.table=plane task.arm_torque=p2p task.arm_x=-0.9 task.arm_z=0.0 task.arm_pose=free > $O/goals_before.log 2>&1 & G2=\$!
  wait \$G1 \$G2
  CONFIG=configs/p2p_tools.toml ARMS='1 new_default nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw bench 3
2 new_plane nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|task.table=plane|task.arm_torque=p2p|task.arm_x=-0.9|task.arm_z=0.0|task.arm_pose=free bench 3' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $C/timing/nabla_runs.sh
  CUDA_VISIBLE_DEVICES=1 python tools/record.py rollout $O/new_default $O/rec --envs 256 --seed 1 --pick 0 1 2 3 > $O/rec.log 2>&1
  wait" < /dev/null 2>&1 | grep -v skybox
bad=0
grep '^{"check"' $O/check.log | grep -E 'arm_servo|arm_damping|"quat"|speed_cost|rollout' | cut -c1-1800
grep -q '"check": "rollout", "finite": true' $O/check.log || { bad=1; tail -5 $O/check.log; }
for n in after before; do echo "goals $n"; grep '^{"check"' $O/goals_$n.log; grep -q '"pass": true' $O/goals_$n.log || { bad=1; tail -5 $O/goals_$n.log; }; done
for n in new_default new_plane; do
  echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-500)"; [ -s $O/$n/DONE ] || bad=1
done
for t in p2p plane; do echo "step_$t $(grep '^{' $O/step_$t.log | cut -c1-1500)"; [ -s $O/step_$t.json ] || { bad=1; tail -5 $O/step_$t.log; }; done
[ -s $O/rec/record.npz ] && echo "record ok" || { bad=1; tail -5 $O/rec.log; }
echo "ABSCHECK5_DONE bad=$bad $(date +%T)"; exit $bad
