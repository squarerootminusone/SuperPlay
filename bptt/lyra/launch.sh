#!/bin/bash
# Submit one training run on Lyra.   launch.sh NAME bptt|shac|ppo HOURS [key=value ...]
# bptt / shac: nablapo-train with configs/<kind>.toml (evaluation inside training);
# ppo: the PPO baseline, then the same evaluation of its checkpoints. Outputs in $HP_ROOT/runs/NAME.
set -euo pipefail
D=/scratch/misterka/p2p-bptt-20261209
NAME=$1; KIND=$2; HOURS=$3; shift 3
OUT=$D/runs/$NAME
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
P=$D/NablaPO/baselines/ppo_env.py
case $KIND in
  ppo) CMD="python $P train configs/ppo.toml --out $OUT --set ppo.hours=$HOURS $* && python $P eval $OUT" ;;
  bptt|shac|wm) CMD="nablapo-train configs/$KIND.toml --out $OUT --set run.hours=$HOURS $*" ;;
  *) echo "kind?"; exit 2 ;;
esac
MIN=$(python3 -c "print(int(float('$HOURS') * 60 + 35))")
CMD="$CMD" sbatch --parsable --job-name="hp-$NAME" --time="$MIN" --export=ALL,CMD "$D/repro/bptt/lyra/job.sbatch"
