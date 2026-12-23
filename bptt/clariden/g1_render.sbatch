#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=debug --time=00:10:00 --job-name=g1-vid
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Roll out + EGL render all 4 Unitree G1 + dual Sharpa ball policies (catch, toss, juggle, wall) with visual meshes.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
RUN=$R2/runs/g1-throw-v1
V=$R2/runs/g1-videos-v1
mkdir -p "$V"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) out=$V"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  (CUDA_VISIBLE_DEVICES=0 python tools/render_throw.py rollout $RUN/g1_catch  $V/g1_catch  --episodes 3 && CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python tools/render_throw.py render $V/g1_catch)  > $V/g1_catch.log  2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 python tools/render_throw.py rollout $RUN/g1_toss   $V/g1_toss   --episodes 2 && CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl python tools/render_throw.py render $V/g1_toss)   > $V/g1_toss.log   2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=2 python tools/render_throw.py rollout $RUN/g1_juggle $V/g1_juggle --episodes 2 && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python tools/render_throw.py render $V/g1_juggle) > $V/g1_juggle.log 2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=3 python tools/render_throw.py rollout $RUN/g1_wall   $V/g1_wall   --episodes 2 && CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl python tools/render_throw.py render $V/g1_wall)   > $V/g1_wall.log   2>&1 &
  wait
  for n in g1_catch g1_toss g1_juggle g1_wall; do echo \"=== \$n ===\"; cat $V/\$n.log; done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "G1_VID_DONE $(date +%T)"
