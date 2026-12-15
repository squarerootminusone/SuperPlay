#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:08:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# mp4 clips of recorded episodes: REC (under runs/absabl_rec), OUT (under out/), EPS="e e ..."; three camera views
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $R2/env-abs.sh && cd \$HP_CODE && export PYTHONPATH=$R2/pylib:\$PYTHONPATH
  python tools/recclips.py $R2/runs/absabl_rec/$REC $R2/out/$OUT $EPS || exit 1
  i=0
  for v in '115 -25 0.8' '120 -20 0.6' '60 -20 0.8'; do
    CUDA_VISIBLE_DEVICES=\$i MUJOCO_GL=egl python tools/render.py render $R2/out/$OUT --size 720 960 --view \$v --tag _v\$i 2>&1 | tail -3 &
    i=\$((i + 1))
  done; wait" < /dev/null 2>&1 | grep -v skybox
echo "RECCLIPS_DONE $(date +%T)"
