#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:15:00
#SBATCH --job-name=fourcheck
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# Before the 4 h runs (four.sbatch): tools/rewardcheck.py for the three options on engine m15, the default's speed without and
# with the memory and command-buffer switches (one after the other, alone), then a minute of training of the other three setups.
set -uo pipefail
C=$(readlink -f /scratch/misterka/p2p-check-20261217/code_four); source $C/bptt/lyra/env-m15.sh
O=$R/runs/fourcheck-$SLURM_JOB_ID; mkdir -p $O $R/cache; cd $HP_CODE
echo "start $(date +%T) $(hostname) code=$(cat $C/COMMIT) engine=$(head -1 $HP_ENGINE/ENGINE_COMMIT)"
for w in ${WHICH:-p2p curve friction}; do python tools/rewardcheck.py configs/p2p_tools.toml --which $w > $O/check_$w.log 2>&1; done   # in turn: three engine compiles at once ran out of 44 GB
for w in ${WHICH:-p2p curve friction}; do grep -a '^{"check"' $O/check_$w.log || { echo "check $w:"; tail -8 $O/check_$w.log; }; done
echo "checks done $(date +%T)"
[ -n "${ONLY_CHECKS:-}" ] && exit 0
export RUN=$O CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none
F='learner.window.remat=true|task.remat_names=true|%XLA=cbw'
ARMS="0 v_plain nm run.seed=0 bench 1
0 v_fast nm run.seed=0|$F bench 1" bash $C/timing/nabla_runs.sh
for a in "v_p2p task.reward=p2p" "v_near task.near=curve|task.w_near=40" "v_fric task.mu_rest=0.5"; do
  ARMS="0 ${a%% *} nm run.seed=0|${a#* } bench 1" bash $C/timing/nabla_runs.sh & done; wait
for n in v_plain v_fast v_p2p v_near v_fric; do echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(grep -m1 -o '"gpu_mem_gb": {[^}]*}' $O/$n/log.jsonl) $(tail -1 $O/$n/log.jsonl | cut -c1-230)"; done
echo "FOURCHECK_DONE $(date +%T)"
