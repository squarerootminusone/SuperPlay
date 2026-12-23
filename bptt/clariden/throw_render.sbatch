#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:10:00 --job-name=throw-vid
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Roll out + render 50 FPS MP4 videos & keyframe strips for catch_hard, toss_v3_s0, toss_v3_high, and wall_v3_25.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
V=$R2/runs/throw-videos
mkdir -p "$V"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T)"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  (CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python tools/render_throw.py render $V/catch_hard)   > $V/catch_hard.log   2>&1 &
  (CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl python tools/render_throw.py render $V/toss_v3_s0)   > $V/toss_v3_s0.log   2>&1 &
  (CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python tools/render_throw.py render $V/toss_v3_high) > $V/toss_v3_high.log 2>&1 &
  (CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl python tools/render_throw.py render $V/wall_v3_25)   > $V/wall_v3_25.log   2>&1 &
  wait
  for n in catch_hard toss_v3_s0 toss_v3_high wall_v3_25; do echo \"=== \$n ===\"; cat $V/\$n.log; done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "THROW_VID_DONE $(date +%T)"
