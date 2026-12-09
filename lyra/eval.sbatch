#!/bin/bash
#SBATCH --job-name=p2p-eval
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=01:30:00
# Success rate of assembly checkpoints with the authors' offline evaluation
# (first episode of each parallel env, deterministic actions).
#   POLICIES  dir holding <problem>/model.pth   (default: the released checkpoints)
#   PROBLEMS  space-separated problem keys      (default: all six)
#   NUM_ENVS  trials per problem (default 1024), STEPS max control steps (default 2500)
#   TAG       output name under $P2P_ROOT/runs/eval/
set -euo pipefail
source "${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra/env.sh"
POLICIES=${POLICIES:-$P2P_UP/pretrained_assembly}
PROBLEMS=${PROBLEMS:-tight_insertion beam_assembly_step1 beam_assembly_step2 screwing fork_insertion plug_insertion}
NUM_ENVS=${NUM_ENVS:-1024}; STEPS=${STEPS:-2500}; TAG=${TAG:-released}
OUT=$P2P_ROOT/runs/eval/$TAG; mkdir -p "$OUT"
echo "node $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ) repro=$(cat $P2P_ROOT/repro/COMMIT 2>/dev/null) upstream=$(git -C $P2P_UP rev-parse --short HEAD)"
for prob in $PROBLEMS; do
  t0=$SECONDS
  p2p_run $P2P_PY evaluation/eval_offline.py --problem "$prob" \
    --checkpoint-path "$POLICIES/$prob/model.pth" --num-envs "$NUM_ENVS" --steps "$STEPS" \
    2>"$OUT/$prob.err" | tee "$OUT/$prob.out" | grep -E "RESULT_JSON|Error|error" || true
  grep -h "^RESULT_JSON " "$OUT/$prob.out" | sed 's/^RESULT_JSON //' > "$OUT/$prob.json" || true
  echo "$prob: $((SECONDS-t0)) s  $(cat "$OUT/$prob.json")"
done
echo EVAL_DONE
