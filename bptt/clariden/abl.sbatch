#!/bin/bash
#SBATCH --job-name=hp-abl
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --time=00:45:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/logs/%x-%j.out
# One node per goal angle (ANGLES, default "30 90"), four GPU chains per node (chains.sh). ROUND names the arms
# file (two names: one per node); MIN, UPDATES, EVERY, TAG, MJ pass through; CHECKS = checks of the prebuild step
# (default geom), PRE_SETS = config changes of the scene it builds.
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212; C=${HP_CODE:-$D/repro/bptt}; export HP_CODE=$C
export MIN UPDATES EVERY TAG MJ MJ_PROTO PRE_SETS
rounds=($ROUND)
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "start $(date +%T) nodes ${nodes[*]} commit $(cat $C/../COMMIT 2>/dev/null) round $ROUND min ${MIN:-6}"
if [ "${COCKPIT_AGENT:-1}" = 1 ] && [ -f "$HOME/.cockpit/agent.py" ]; then
  ( cd "$HOME/.cockpit" && setsid nohup flock -n agent.lock python3 agent.py >> "agent-$SLURM_JOB_ID.log" 2>&1 </dev/null & )
fi
srun --nodes=1 --ntasks=1 -w "${nodes[0]}" --cpu-bind=none bash $C/clariden/node.sh prebuild.sh "$SLURM_JOB_ID" "${CHECKS:-geom}" 2>&1 | grep -v cuda_timer | cut -c1-600
echo "prebuild done $(date +%T)"
i=0
for ang in ${ANGLES:-30 90}; do
  r=${rounds[$i]:-${rounds[0]}}
  srun --nodes=1 --ntasks=1 -w "${nodes[$i]}" --cpu-bind=none bash $C/clariden/node.sh chains.sh "$r" "$ang" 2>&1 | sed "s/^/[$r $ang] /" &
  i=$((i + 1))
done
wait
echo "JOB_DONE $(date +%T)"
