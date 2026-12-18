#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --job-name=o-clipsdef2
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# After clipsdef.sbatch: render the clip folders c1-c3 (EGL device = GPU), cut the first 20 worlds to their first 20 s
# (p2p-pr-20261216/tools/sub20b.py) and export them for the bench page's replay, and score the first 20 s of all 256
# (tools/stat56.py) as on the page.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; N=${NAME:-noise01}; C=$R2/${CODE:-code-n1}; ENV=${ENV:-env-m15.sh}
OUT=$R2/runs/clips/$N; PR=/iopsstor/scratch/cscs/paulmist/p2p-pr-20261216/tools
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/$ENV && export DK_FP64=0 && cd \$HP_CODE && export PYTHONPATH=$R2/pylib:\$PYTHONPATH
  for g in 1 2 3; do MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=\$g python tools/render.py render $OUT/c\$g --size 600 800 --view 115 -25 0.8 2>&1 | grep -v skybox | tail -4 & done
  ( python $PR/sub20b.py $OUT/rec $OUT/rep20 20 1000 | tail -3 && python tools/record.py export $OUT/rep20 | tail -2 ) &
  python $R2/code-n2/bptt/tools/stat56.py x $OUT/rec 2>&1 | tail -12 &
  wait" < /dev/null
echo "CLIPSDEF2_DONE $(date +%T)"; ls $OUT/c*/*.mp4 | wc -l; ls $OUT/rep20/replay | head -3
