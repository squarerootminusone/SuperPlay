#!/bin/bash
#SBATCH --job-name=p2p-play-video
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=00:09:50
# Videos of the released stage-1 play policy in Isaac Sim: the authors' train script in test mode with its own
# video capture (one environment, the viewer camera of the play task, deterministic actions).
#   CLIPS (5) clips of FRAMES (600 = one 10 s episode) control steps each; TAG output name under runs/
set -euo pipefail
source "${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra/env.sh"
CLIPS=${CLIPS:-5}; FRAMES=${FRAMES:-600}; TAG=${TAG:-play_video}
OUT=$P2P_ROOT/runs/$TAG; mkdir -p "$OUT"
echo "node $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ) repro=$(cat $P2P_ROOT/repro/COMMIT 2>/dev/null)"
# The recorder stops one step after a clip is full, so the next clip starts 10 steps later.
# One environment: the player gives environment 0 the coefficient of the exploiting policy (50, as in deployment).
timeout ${LIMIT:-500} bash -c "$(declare -f p2p_scratch p2p_run); p2p_run $P2P_PY -u isaacsimenvs/train.py \
  --task Isaacsimenvs-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless --test \
  --checkpoint $P2P_UP/pretrained_policy/model.pth --capture_video --video_interval $((FRAMES + 10)) \
  --video_capture_frames $FRAMES --video_fps 60 env.scene.num_envs=1 agent.params.config.expl_coef_block_size=1 \
  agent.params.config.player.deterministic=True hydra.run.dir=$OUT/hydra_$SLURM_JOB_ID" > "$OUT/play_$SLURM_JOB_ID.log" 2>&1 || true
grep -a -i "^step \|error\|traceback\|exception\|video\|mp4" "$OUT/play_$SLURM_JOB_ID.log" | grep -a -v "^\[Warning\]\|Warning:" | tail -40 | cut -c1-300 || true
echo "stopped $(date -u +%T) after $SECONDS s"
ls -la "$OUT/hydra_$SLURM_JOB_ID/videos" 2>/dev/null || echo "no videos"
