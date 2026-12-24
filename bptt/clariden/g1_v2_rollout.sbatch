#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:08:00 --job-name=g1-pa-roll
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Fast rollout-only export (qpos, qvel, ctrl, model_phys.mjb, model_vis.mjb) for PhysicalAnalysis:
# g1_juggle2_h32 (14.1x L<->R), g1_wall_070 (4.2x @ 70cm), g1_wall_090 (90cm), g1_wall_115 (115cm).
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
V=$R2/runs/g1-videos-v2
mkdir -p "$V"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) out=$V"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  (CUDA_VISIBLE_DEVICES=0 python tools/render_throw.py rollout $R2/runs/g1-throw-v2/g1_juggle2_h32  $V/g1_juggle_v2 --episodes 3) > $V/g1_juggle_v2.log 2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 python tools/render_throw.py rollout $R2/runs/g1-wall-sweep/g1_wall_070   $V/g1_wall_070  --episodes 3) > $V/g1_wall_070.log  2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=2 python tools/render_throw.py rollout $R2/runs/g1-wall-sweep/g1_wall_090   $V/g1_wall_090  --episodes 2 --ckpt 2000) > $V/g1_wall_090.log  2>&1 &
  sleep 2
  (CUDA_VISIBLE_DEVICES=3 python tools/render_throw.py rollout $R2/runs/g1-wall-sweep/g1_wall_115   $V/g1_wall_115  --episodes 2) > $V/g1_wall_115.log  2>&1 &
  wait
  for n in g1_juggle_v2 g1_wall_070 g1_wall_090 g1_wall_115; do echo \"=== \$n ===\"; cat $V/\$n.log; done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "G1_PA_ROLL_DONE $(date +%T)"
