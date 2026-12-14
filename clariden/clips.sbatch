#!/bin/bash
#SBATCH --job-name=p2p-clips
#SBATCH --account=ab037
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:05:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-20261209/logs/%x-%j.out
# tools/p2pclips.py on the released play policy (one GPU): failures replayed and rendered by Isaac Sim's camera,
# then encoded to mp4 (the adapt venv's imageio). NUM_ENVS (128), STEPS (1800), CLIPS (6), SECONDS (6)
set -uo pipefail
source "${P2P_REPRO_DIR:-/iopsstor/scratch/cscs/paulmist/p2p-20261209/repro}/clariden/env.sh"
OUT=$P2P_ROOT/runs/clips; mkdir -p "$OUT"
echo "job $SLURM_JOB_ID node $(hostname) $(date -u +%FT%TZ)"
CUDA_VISIBLE_DEVICES=0 p2p_run timeout -s KILL 270 $P2P_PY -u "$P2P_ROOT/repro/tools/p2pclips.py" --out "$OUT" \
  --num-envs ${NUM_ENVS:-128} --steps ${STEPS:-1800} --clips ${CLIPS:-6} --seconds ${SECONDS_CLIP:-6} --budget 240 > "$OUT/clips-$SLURM_JOB_ID.log" 2>&1
echo "rc=$? $(date -u +%FT%TZ)"
grep -a "READY\|ROLLOUT\|EVENTS\|CLIP\|BUDGET\|RENDER\|ALL_DONE\|Traceback\|Error" "$OUT/clips-$SLURM_JOB_ID.log" | cut -c1-1500 | tail -20
/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/venv/bin/python - <<PY
import glob, imageio, numpy as np, os
for d in sorted(glob.glob("$OUT/clip_*")):
    fs = sorted(glob.glob(d + "/*.jpg"))
    if not fs: continue
    imageio.mimwrite(d + ".mp4", [imageio.imread(f) for f in fs], fps=30, quality=8, macro_block_size=1)
    print("MP4", d + ".mp4", len(fs), "frames")
PY
