#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# NablaMimic and Isaac Lab side by side on one node: NM_ARMS (timing/nabla_runs.sh lines, inside the uenv with
# env.sh and TASK_OVERRIDE) and IS_ARMS (the timing root's isaac_runs.sh lines, in the Isaac Lab container with
# PLAY_EPOCHS), each on its own GPUs. Outputs in R2/runs/TAG; GPU memory every 10 s into RUN/mem.txt.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
R=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213
RUN=$R2/runs/$TAG; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) tag=$TAG code=$(cat $R2/code/COMMIT 2>/dev/null) isaac=$(cat $R/repro/COMMIT) engine=$(bash -c "source $R2/env.sh >/dev/null 2>&1; head -1 \$HP_ENGINE/ENGINE_COMMIT")"
( while sleep 10; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) > $RUN/mem.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP
cp $R2/code/timing/nabla_runs.sh $R/repro/timing/isaac_runs.sh $NM_ARMS $IS_ARMS $SNAP/
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
TO=${TASK_OVERRIDE:-task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true}
ARMS="$(cat $NM_ARMS)" srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c \
  "source $R2/env.sh && export DK_FP64=0 && cd \$HP_CODE && TASK_OVERRIDE='$TO' PREBUILD_SCENES=none RUN=$RUN NSYS=$NSYS bash $SNAP/nabla_runs.sh" \
  > $RUN/nabla.out 2>&1 &
NMP=$!
sleep 20
ARMS="$(cat $IS_ARMS)" CLUSTER=clariden ROOT=$R P2P_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-20261209 RUN=$RUN \
  NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys \
  PLAY_EPOCHS=${PLAY_EPOCHS:-9600} bash $SNAP/isaac_runs.sh > $RUN/isaac.out 2>&1 &
ISP=$!
wait $NMP; echo "nabla rc=$? $(date +%T)"
wait $ISP; echo "isaac rc=$? $(date +%T)"
echo "JOB_DONE $(date +%T)"
