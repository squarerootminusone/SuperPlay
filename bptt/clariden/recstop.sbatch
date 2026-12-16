#!/bin/bash
#SBATCH --account=ab037 --partition=debug --time=00:12:00 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --job-name=o-recstop
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Recordings of runs that ended before their own final recording: the averaged actor of the newest full checkpoint is
# written as a light one (tools/stopat.py light), then 256 starts are recorded with the repaired goals (1.15 m, clear).
#   sbatch recstop.sbatch OUT CODE:NAME[:TAG:SET,SET...] ...   (item i runs on GPU i % 4, in order)
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; OUT=$1; shift; mkdir -p $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(date +%T) $*"
one() { local g=$1 c n tag sets; IFS=: read -r c n tag sets <<< "$2"; local o=$OUT/$n${tag:+_$tag}
  srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none $UE bash -c "
  source $R2/$c/bptt/clariden/env-m13.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
  python - $R2/runs/absabl/$n <<'P' && python tools/record.py rollout $R2/runs/absabl/$n $o --envs 256 --seed 1 --set task.goal_reach=1.15 task.goal_clear=true ${sets//,/ } --pick \$(seq -s ' ' 0 255)
import glob, os, sys
sys.path.insert(0, 'tools')
from stopat import light
ck = sys.argv[1] + '/ckpt'
full = sorted(glob.glob(ck + '/full_*.npz'))
assert len(full) == 1, full
out = full[0].replace('full_', 'actor_')
print('LIGHT', light(full[0], out) if not os.path.exists(out) else 'there', out)
trained = [p for p in glob.glob(ck + '/actor_*.npz') if not p.endswith('_000000.npz')]
assert trained, 'only the untrained actor'
P
" > $o.log 2>&1 < /dev/null; echo "REC $n ${tag:-} rc=$? $(date +%T) $(grep -ao '"update": [0-9]*\|"goals_mean": [0-9.]*' $o.log | tr '\n' ' ')"; }
A=("$@")
for g in 0 1 2 3; do ( for ((i = g; i < ${#A[@]}; i += 4)); do one $g "${A[i]}"; done ) & done
wait
echo "RECSTOP_DONE $(date +%T)"
