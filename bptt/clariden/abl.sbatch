#!/bin/bash
#SBATCH --job-name=hp-abl
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:45:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-bptt-20261210/logs/%x-%j.out
# One node per goal angle (ANGLES, default "30 90"), four GPU chains per node (chains.sh). ROUND names the arms
# file; MIN, UPDATES, EVERY, TAG pass through; CHECKS = checks of the prebuild step (default geom).
D=/iopsstor/scratch/cscs/paulmist/p2p-bptt-20261210; C=$D/repro/bptt
export MIN UPDATES EVERY TAG
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "start $(date +%T) nodes ${nodes[*]} commit $(cat $D/repro/COMMIT 2>/dev/null) round $ROUND min ${MIN:-6}"
if [ "${COCKPIT_AGENT:-1}" = 1 ] && [ -f "$HOME/.cockpit/agent.py" ]; then
  ( cd "$HOME/.cockpit" && setsid nohup flock -n agent.lock python3 agent.py >> "agent-$SLURM_JOB_ID.log" 2>&1 </dev/null & )
fi
srun --nodes=1 --ntasks=1 -w "${nodes[0]}" --cpu-bind=none bash $C/clariden/node.sh prebuild.sh "$SLURM_JOB_ID" "${CHECKS:-geom}" 2>&1 | grep -v cuda_timer | cut -c1-600
echo "prebuild done $(date +%T)"
i=0
for ang in ${ANGLES:-30 90}; do
  srun --nodes=1 --ntasks=1 -w "${nodes[$i]}" --cpu-bind=none bash $C/clariden/node.sh chains.sh "$ROUND" "$ang" 2>&1 | sed "s/^/[$ang] /" &
  i=$((i + 1))
done
wait
echo "JOB_DONE $(date +%T)"
