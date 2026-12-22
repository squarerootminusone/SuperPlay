#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Rollouts of the authors' released play policy (7 days of training) in their own Isaac Lab setup, for the bench page:
# the first 20 of 256 starts in order, 1,200 tools, tolerance pinned at 2 cm (3 cm on the points), 20 s each, their
# evaluation settings (no start noise on the joints, no observation noise or pushes).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
P2P=/iopsstor/scratch/cscs/paulmist/p2p-20261209
EDF=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/repro/timing/clariden/isaac_time.toml
CODE=${CODE:-code-m13}; O=$R2/runs/isaac_ref20; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/$CODE/COMMIT)"
srun --ntasks=1 --cpus-per-task=288 --cpu-bind=none --environment=$EDF taskset -c 0-71 \
  env CUDA_VISIBLE_DEVICES=0 timeout -s KILL 1300 /isaac-sim/python.sh -u ${CLIPS:-$R2/$CODE/p2pclips.py} \
  --out $O --mode first --tol 0.02 --num-envs 256 --steps 1300 --seconds 20 --clips 20 \
  --assets-per-type ${APT:-100} --checkpoint $P2P/upstream/pretrained_policy/model.pth > $O/clips.log 2>&1 < /dev/null
echo "ISAAC rc=$? $(grep -a '^EPISODES\|^ROLLOUT\|^ALL_DONE' $O/clips.log | tr '\n' ' ')"
srun --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
  source $R2/$CODE/bptt/clariden/env-m13.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=0 && cd $R2/$CODE/bptt &&
  python tools/p2prender.py $O $R2/runs/both10h/tools_10h_s0 $O --replay $O/replay --no-video" > $O/render.log 2>&1 < /dev/null
echo "RENDER rc=$? $(grep -a P2P_RENDER_OK $O/render.log)"
grep -a -A12 Traceback $O/clips.log $O/render.log | head -40 | cut -c1-250
echo "ISAACREF_DONE $(date +%T)"
