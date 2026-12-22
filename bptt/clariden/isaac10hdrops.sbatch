#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/isaacdrops.py on the Isaac Lab + SAPG 10-hour runs from scratch (p2p-obj-20261214/runs/both10h, seeds 42 and 43,
# one per GPU): every saved checkpoint (epochs 1,000, 4,000, 9,000, 16,000, 16,400), 1,200 envs, 20 s, with the PR's
# repaired goals as the 7-day policy's numbers, and goals per episode under the play protocol (up to 120 s); GPU 2 the
# released 7-day policy the same way. CODE: the code copy (R3/codes/<commit> of main). Outputs runs/isaac10h_drops.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; EDF=$R3/isaac_pr_edf.toml; O=$R3/runs/isaac10h_drops
B=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/both10h
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
for s in 42 43; do
  mkdir -p $O/s$s
  CK=$(ls $B/hydra_play_10h_s$s/0_play_sapg/nn/last_*ep_*.pth | sort -t_ -k6 -n | tr '\n' ' ')
  srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none --environment=$EDF \
    env CUDA_VISIBLE_DEVICES=$((s - 42)) timeout -s KILL 3000 /isaac-sim/python.sh -u $C/tools/isaacdrops.py \
    --out $O/s$s --num-envs 1200 --seconds 20 --goal-seconds 120 --assets-per-type 200 --checkpoint $CK > $O/s$s/run.log 2>&1 < /dev/null &
done
mkdir -p $O/ref7d
srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none --environment=$EDF \
  env CUDA_VISIBLE_DEVICES=2 timeout -s KILL 3000 /isaac-sim/python.sh -u $C/tools/isaacdrops.py \
  --out $O/ref7d --num-envs 1200 --seconds 20 --goal-seconds 120 --assets-per-type 200 \
  --checkpoint /iopsstor/scratch/cscs/paulmist/p2p-pr-20261216/upstream/pretrained_policy/model.pth > $O/ref7d/run.log 2>&1 < /dev/null &
wait
for s in 42 43 ref7d; do d=$O/s$s; [ $s = ref7d ] && d=$O/ref7d; echo "== $s"; grep -a -e '^READY' -e '^ISAACDROPS' -e '^ALL_DONE' $d/run.log | cut -c1-260; grep -a -A10 Traceback $d/run.log | head -20; done
echo "ISAAC10H_DONE $(date +%T)"
