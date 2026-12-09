#!/bin/bash
#SBATCH --job-name=p2p-ft4
#SBATCH --account=ab037
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=24:00:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-20261209/logs/%x-%j.out
# Up to four finetunes on one GH200 node, one per GPU. Resumable: a rerun (or a requeue after
# preemption) continues each problem from its newest last_*.pth.
#   PROBLEMS  colon-separated (default: the four paper tasks)
#   NUM_ENVS (12288), SEED (42), PREFIX (ft -> runs/ft_<problem>_s<seed>), MAX_EPOCHS, SAVE_FREQ (500)
set -uo pipefail
source "${P2P_REPRO_DIR:-/iopsstor/scratch/cscs/paulmist/p2p-20261209/repro}/clariden/env.sh"
PROBLEMS=${PROBLEMS:-tight_insertion:beam_assembly_step1:beam_assembly_step2:screwing}; PROBLEMS=${PROBLEMS//:/ }
N=${NUM_ENVS:-12288}; SEED=${SEED:-42}; PREFIX=${PREFIX:-ft}
echo "job $SLURM_JOB_ID node $(hostname) $(date -u +%FT%TZ) problems: $PROBLEMS envs=$N seed=$SEED prefix=$PREFIX repro=$(cat $P2P_ROOT/repro/COMMIT) upstream=$(git -C $P2P_UP rev-parse --short HEAD)"
( cd "$HOME/.cockpit" 2>/dev/null && setsid nohup flock -n agent.lock python3 agent.py >> "agent-$SLURM_JOB_ID.log" 2>&1 </dev/null & )
( while sleep 120; do echo "MEM $(date -u +%T) gpu MiB $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ') util% $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ' ') host avail $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB"; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT

g=0; pids=(); names=()
for p in $PROBLEMS; do
  OUT=$P2P_ROOT/runs/${PREFIX}_${p}_s$SEED; mkdir -p "$OUT"
  last=$(ls -t "$OUT"/*/*/nn/last_*.pth 2>/dev/null | head -1)
  if [ -n "$last" ]; then CK=(--checkpoint "$last" --checkpoint_load_mode resume)
  else CK=(--checkpoint "$P2P_UP/pretrained_policy/model.pth" --checkpoint_load_mode weights); fi
  EX=(); [ -n "${MAX_EPOCHS:-}" ] && EX+=(agent.params.config.max_epochs=$MAX_EPOCHS)
  echo "gpu $g  $p  ${CK[*]}  -> $OUT/train-$SLURM_JOB_ID.log"
  # one Grace socket (72 cores) per GPU; the 6 SAPG blocks match the play policy
  CUDA_VISIBLE_DEVICES=$g srun --overlap --ntasks=1 --cpus-per-task=288 --cpu-bind=none --environment="$P2P_EDF" \
    taskset -c $((72*g))-$((72*g+71)) $P2P_PY -u isaacsimenvs/train.py \
    --task Isaacsimenvs-PreciseAssembly-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    "${CK[@]}" env.scene.num_envs=$N env.precise_assembly.problem=$p agent.params.seed=$SEED \
    agent.params.config.expl_coef_block_size=$((N / 6)) agent.params.config.save_frequency=${SAVE_FREQ:-500} \
    "${EX[@]}" hydra.run.dir="$OUT/hydra_$SLURM_JOB_ID" > "$OUT/train-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!); names+=($p); g=$((g+1)); sleep 45
done
rc=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; r=$?; echo "DONE ${names[$i]} rc=$r $(date -u +%FT%TZ)"; [ $r -ne 0 ] && rc=$r
  grep -E "fps total" "$P2P_ROOT/runs/${PREFIX}_${names[$i]}_s$SEED/train-$SLURM_JOB_ID.log" | tail -3
done
echo "COCKPIT_RC=$rc $(date -u +%FT%TZ)"
exit $rc
