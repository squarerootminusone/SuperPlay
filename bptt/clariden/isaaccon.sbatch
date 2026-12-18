#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The bench page's Isaac Lab clips (p2p-pr-20261216/fixref.sbatch: the released policy, --mode first, 20 clips of 256
# envs, tolerance 2 cm, 100 tools per type) again with PhysX contacts (tools/p2pclips.py --contacts 20), then the replay
# export with the contacts (bptt/tools/p2prender.py --replay). PROBE=1: 8 envs, print the contact views and stop.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-pr-20261216; R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
O=$R2/runs/isaaccon${PROBE:+_probe}; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
if [ -n "${PROBEMAP:-}" ]; then ARGS="--num-envs 256 --steps 20 --clips 2 --contacts 20 --probe-map"; PROBE=1; elif [ -n "${PROBE:-}" ]; then ARGS="--num-envs 8 --steps 420 --clips 2 --contacts 4 --probe"; else ARGS="--num-envs 256 --steps 1300 --clips 20 --contacts 20"; fi
srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none --environment=$R/env.toml taskset -c 0-71 \
  env CUDA_VISIBLE_DEVICES=0 timeout -s KILL 1300 /isaac-sim/python.sh -u $C/tools/p2pclips.py \
  --out $O --mode first --tol 0.02 --seconds 20 --assets-per-type 100 --checkpoint $R/upstream/pretrained_policy/model.pth $ARGS \
  > $O/clips.log 2>&1 < /dev/null
echo "ISAAC rc=$? $(grep -a '^EPISODES\|^ROLLOUT\|^ALL_DONE\|^CONTACT_VIEW\|^PROBE' $O/clips.log | cut -c1-400)"
grep -a -A12 Traceback $O/clips.log | head -30
if [ -z "${PROBE:-}" ]; then
  srun --overlap --ntasks=1 --cpu-bind=none $UE bash -c "
    source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=0 && cd \$HP_CODE &&
    python tools/p2prender.py $O $R2/runs/both10h/tools_10h_s0 $O --replay $O/replay --no-video" > $O/render.log 2>&1 < /dev/null
  echo "RENDER rc=$? $(grep -a 'P2P_RENDER_OK\|CONTACTS' $O/render.log | tail -3)"; grep -a -A10 Traceback $O/render.log | head -20
fi
echo "ISAACCON_DONE $(date +%T)"
