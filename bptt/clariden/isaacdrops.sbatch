#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/isaacdrops.py: drops and hand contact forces of the authors' released play policy (7 days of training) in their
# own Isaac Lab setup, 2,400 envs on 1,200 tools, 20 s, evaluation settings, tolerance pinned at 2 cm; as
# tools/dropforce.py measures ours. CODE: the code copy (R3/codes/<commit> of main). Outputs runs/isaac_drops.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/isaac_drops; mkdir -p $O
P2P=/iopsstor/scratch/cscs/paulmist/p2p-20261209
EDF=$R3/isaac_edf.toml   # isaac_time.toml (p2p-time-20261213/repro/timing/clariden) with R3 mounted
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --ntasks=1 --cpus-per-task=288 --cpu-bind=none --environment=$EDF taskset -c 0-71 \
  env CUDA_VISIBLE_DEVICES=0 timeout -s KILL 2400 /isaac-sim/python.sh -u $C/tools/isaacdrops.py \
  --out $O --num-envs ${NENV:-2400} --seconds 20 --assets-per-type 200 \
  --checkpoint $P2P/upstream/pretrained_policy/model.pth > $O/run.log 2>&1 < /dev/null
echo "ISAAC rc=$?"; grep -a -e '^READY' -e '^HAND_LINKS' -e '^ISAACDROPS' -e '^ALL_DONE' $O/run.log | cut -c1-1500
grep -a -A12 Traceback $O/run.log | head -40 | cut -c1-250
echo "ISAACDROPS_DONE $(date +%T)"
