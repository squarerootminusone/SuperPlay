#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --job-name=o-clipsdef
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# 10 clips of a run's last policy (NAME under runs/absabl, trained with code copy CODE and its ENV file): the averaged
# actor of its newest full checkpoint as a light one, 256 starts of the default (120 s each), tools/stallend.py on all
# of them, then the 10 it picks (2 with no goal, 3 end stalls, 5 spread) as mp4s, one camera, 4 GPUs.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; N=${NAME:-noise01}; C=$R2/${CODE:-code-n1}; ENV=${ENV:-env-m15.sh}
OUT=$R2/runs/clips/$N; mkdir -p $OUT; TOOLS=$R2/code-n2/bptt/tools
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(date +%T) run=$N code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/$ENV && export DK_FP64=0 CUDA_VISIBLE_DEVICES=0 && cd \$HP_CODE && export PYTHONPATH=$R2/pylib:\$PYTHONPATH
  python - $R2/runs/absabl/$N <<'P' || exit 1
import glob, os, sys
sys.path.insert(0, 'tools')
from stopat import light
ck = sys.argv[1] + '/ckpt'
full = sorted(glob.glob(ck + '/full_*.npz'))[-1]
out = full.replace('full_', 'actor_')
print('LIGHT', light(full, out) if not os.path.exists(out) else 'there', out, flush=True)
P
  python tools/record.py rollout $R2/runs/absabl/$N $OUT/rec --envs 256 --seed 1 --pick \$(seq -s ' ' 0 255) 2>&1 | grep -v skybox | tail -4 || exit 1
  python $TOOLS/stallend.py $OUT/rec $OUT/pick.txt || exit 1
  P=(\$(cat $OUT/pick.txt))
  for g in 0 1 2 3; do
    E=(); for ((i = g; i < 10; i += 4)); do E+=(\${P[i]}); done
    python tools/recclips.py $OUT/rec $OUT/c\$g \${E[@]} && CUDA_VISIBLE_DEVICES=\$g MUJOCO_GL=egl python tools/render.py render $OUT/c\$g --size 600 800 --view 115 -25 0.8 2>&1 | grep -v skybox | tail -4 &
  done; wait" < /dev/null
echo "CLIPSDEF_DONE $(date +%T)"; ls $OUT/c*/*.mp4
