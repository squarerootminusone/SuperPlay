#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# task.push_decay (pushes that last): tools/pushcheck.py on the default config and with Play2Perfect's one-step pushes; RUN
# scored with the one-step pushes (must equal its earlier score OLD, same settings) and with the lasting ones.
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}; OUT=$R2/runs/${OUTDIR:-pushlast_check}; mkdir -p $OUT
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
ONE="--set task.push_force=16.7 --set task.push_torque=1.67 --set task.push_decay=0"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  CUDA_VISIBLE_DEVICES=0 python tools/pushcheck.py configs/p2p_tools.toml > $OUT/check_lasting.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python tools/pushcheck.py configs/p2p_tools.toml --set task.push_force=16.7 task.push_torque=1.67 task.push_decay=0 task.push_p_lo=0.0012 task.push_p_hi=0.12 > $OUT/check_one.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python tools/rattle.py $R2/runs/${RUN:?} $OUT one --repeat 2 $ONE > $OUT/score_one.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 python tools/rattle.py $R2/runs/$RUN $OUT lasting --repeat 2 --set task.push_force=1 --set task.push_torque=0 --set task.push_decay=0.99 --set task.push_p_lo=0.00025 --set task.push_p_hi=0.025 > $OUT/score_lasting.log 2>&1 &
  wait; python - <<P
import json
a, b = json.load(open('$OUT/rattle_one.json')), json.load(open('$R2/runs/${OLD:?}'))
bad = [k for k in b if k not in ('name', 'overrides', 'wall_s') and a[k] != b[k]]
print('OLD_PUSH_SCORE', 'identical' if not bad else bad)
P" < /dev/null 2>&1 | grep -v skybox
for f in check_lasting check_one; do echo "== $f"; grep -a '^{"check"' $OUT/$f.log || tail -15 $OUT/$f.log; done
grep -a RATTLE $OUT/score_lasting.log | cut -c1-600 || tail -15 $OUT/score_lasting.log
echo "PUSHLAST_DONE $(date +%T)"
