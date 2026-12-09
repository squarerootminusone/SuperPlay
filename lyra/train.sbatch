#!/bin/bash
#SBATCH --job-name=p2p-train
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=24:00:00
# Stage 1 (play pretraining) or stage 2 (assembly finetuning) with the authors' SAPG config.
#   STAGE     play | finetune
#   PROBLEM   assembly problem key (finetune only)
#   INIT      checkpoint to start from, or "scratch" (finetune default: the released play policy)
#   NUM_ENVS  paper values: 24576 play, 12288 finetune
#   SEED, TAG (run dir name), MAX_EPOCHS (set small for a smoke), RESUME=1 to continue TAG
set -euo pipefail
source "${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra/env.sh"
STAGE=${STAGE:?play or finetune}; SEED=${SEED:-42}
if [ "$STAGE" = play ]; then
  TASK=Isaacsimenvs-Play-Direct-v0; NUM_ENVS=${NUM_ENVS:-24576}; INIT=${INIT:-scratch}
  TAG=${TAG:-play_s$SEED}; EXTRA=()
else
  TASK=Isaacsimenvs-PreciseAssembly-Direct-v0; NUM_ENVS=${NUM_ENVS:-12288}
  INIT=${INIT:-$P2P_UP/pretrained_policy/model.pth}
  TAG=${TAG:-ft_${PROBLEM:?}_s$SEED}; EXTRA=(env.precise_assembly.problem=$PROBLEM)
fi
OUT=$P2P_ROOT/runs/$TAG; mkdir -p "$OUT"
CK=()
if [ "${RESUME:-0}" = 1 ]; then
  last=$(ls -t "$OUT"/*/*/nn/last_*.pth 2>/dev/null | head -1)
  [ -n "$last" ] && CK=(--checkpoint "$last" --checkpoint_load_mode resume)
elif [ "$INIT" != scratch ]; then
  CK=(--checkpoint "$INIT" --checkpoint_load_mode weights)
fi
[ -n "${MAX_EPOCHS:-}" ] && EXTRA+=(agent.params.config.max_epochs=$MAX_EPOCHS)
# SAPG keeps one exploration block per 4,096 envs by default; the released play policy has 6 blocks
# (24,576 envs), so every run keeps 6 blocks: block size = NUM_ENVS / 6 (2,048 at 12,288 envs).
BLOCKS=${BLOCKS:-6}; [ $((NUM_ENVS % BLOCKS)) -eq 0 ] || { echo "NUM_ENVS must divide by $BLOCKS"; exit 2; }
EXTRA+=(agent.params.config.expl_coef_block_size=$((NUM_ENVS / BLOCKS)))
echo "node $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ) stage=$STAGE tag=$TAG envs=$NUM_ENVS seed=$SEED init=$INIT repro=$(cat $P2P_ROOT/repro/COMMIT 2>/dev/null) upstream=$(git -C $P2P_UP rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Cockpit run reporter: lives beside the job on the compute node and dies with it.
# Several jobs on different nodes must not each start one (same pod, the board sees restarts):
# submit the siblings with COCKPIT_AGENT=0.
if [ "${COCKPIT_AGENT:-1}" = 1 ] && [ -f "$HOME/.cockpit/agent.py" ]; then
  ( cd "$HOME/.cockpit" && setsid nohup flock -n agent.lock python3 agent.py >> "agent-$SLURM_JOB_ID.log" 2>&1 </dev/null & )
fi
# GPU and host memory once a minute, for sizing.
( while sleep 60; do echo "MEM $(date -u +%T) gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MiB host=$(awk '/^(anon|file) /{s+=$2} END{printf "%.1f", s/2^30}' /sys/fs/cgroup$(awk -F: '{print $3}' /proc/self/cgroup)/memory.stat 2>/dev/null)GiB"; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
rc=0
p2p_run $P2P_PY -u isaacsimenvs/train.py --task $TASK --agent rl_games_sapg_cfg_entry_point --headless \
  "${CK[@]}" env.scene.num_envs=$NUM_ENVS agent.params.seed=$SEED \
  agent.params.config.save_frequency=${SAVE_FREQ:-500} "${EXTRA[@]}" hydra.run.dir="$OUT/hydra_${SLURM_JOB_ID}" || rc=$?
echo "COCKPIT_RC=$rc $(date -u +%FT%TZ)"
exit $rc
