#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Replays of the 10 h policies for the bench page's viewer. NablaMimic (tools/record.py rollout + export, 3 successes
# and 3 failures of 256 starts, seed 1, one per object kind where possible): tools s0/s1 on GPU 0, mix s0/s1 on GPU 1.
# Isaac Lab (play2perfect-repro tools/p2pclips.py --mode episodes, tolerance pinned at 2 cm, 128 envs, 8 objects per
# kind; then tools/p2prender.py --replay --no-video): the 10 h tools run seed 42 and the authors' released policy on
# GPU 2 (ISAAC_ONLY=1 IG=0: only these, on GPU 0; a Vulkan DEVICE_LOST hit GPU 2 of nid006672 while the
# NablaMimic recordings ran). Outputs R2/runs/replay/<name>/replay (NablaMimic) and R2/runs/replay/isaac_<name>/replay.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
P2P=/iopsstor/scratch/cscs/paulmist/p2p-20261209
EDF=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/repro/timing/clariden/isaac_time.toml
O=$R2/runs/replay; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code/COMMIT)"
uv() {  # uv GPU COMMANDS: in the NablaMimic environment
  local g=$1; shift
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE && $*" < /dev/null
}
rec() {  # rec RUN NAME
  echo "python tools/record.py rollout $1 $O/$2 --episodes 3 --fail 3 --envs 256 --seed 1 > $O/$2.log 2>&1;
        python tools/record.py export $O/$2 >> $O/$2.log 2>&1; echo \"REC $2 rc=\$? \$(grep -a EXPORT_OK $O/$2.log)\";"
}
[ "${ISAAC_ONLY:-0}" = 1 ] || uv 0 "$(rec $R2/runs/both10h/tools_10h_s0 tools_s0) $(rec $R2/runs/both10h/tools_10h_s1 tools_s1)" > $O/nm0.out 2>&1 &
A=$!
[ "${ISAAC_ONLY:-0}" = 1 ] || uv 1 "$(rec $R2/runs/mix10h/mix_10h_s0 mix_s0) $(rec $R2/runs/mix10h/mix_10h_s1 mix_s1)" > $O/nm1.out 2>&1 &
B=$!
isaac() {  # isaac NAME CHECKPOINT
  mkdir -p $O/isaac_$1
  srun --overlap --ntasks=1 --cpus-per-task=288 --cpu-bind=none --environment=$EDF taskset -c $((72 * ${IG:-2}))-$((72 * ${IG:-2} + 71)) \
    env CUDA_VISIBLE_DEVICES=${IG:-2} timeout -s KILL 600 /isaac-sim/python.sh -u $P2P/repro/tools/p2pclips.py \
    --out $O/isaac_$1 --mode episodes --tol 0.02 --num-envs 128 --steps 1300 --seconds 20 --clips 6 \
    --assets-per-type 8 --checkpoint $2 > $O/isaac_$1/clips.log 2>&1 < /dev/null
  echo "ISAAC $1 rc=$? $(grep -a 'ROLLOUT\|ALL_DONE' $O/isaac_$1/clips.log | tr '\n' ' ')"
  uv ${IG:-2} "python tools/p2prender.py $O/isaac_$1 $R2/runs/both10h/tools_10h_s0 $O/isaac_$1 --replay $O/isaac_$1/replay --no-video \
    > $O/isaac_$1/render.log 2>&1; echo \"RENDER $1 rc=\$? \$(grep -a P2P_RENDER_OK $O/isaac_$1/render.log)\""
}
(
  isaac s42 "$(ls $R2/runs/both10h/hydra_play_10h_s42/0_play_sapg/nn/last_0_play_sapg_ep_16400_*.pth | head -1)"
  isaac ref $P2P/upstream/pretrained_policy/model.pth
) > $O/isaac.out 2>&1 &
C=$!
wait $A; wait $B; wait $C
cat $O/nm0.out $O/nm1.out $O/isaac.out
grep -a -A8 Traceback $O/*.log $O/isaac_*/*.log 2>/dev/null | head -40 | cut -c1-250
echo "REPLAY_DONE $(date +%T)"
