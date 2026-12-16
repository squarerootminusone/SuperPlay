#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --time=00:10:00
#SBATCH --job-name=rewcheck
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# tools/rewardcheck.py for the three options, next to 1.5 minutes of training with each, all on one GPU. Engine and learner of the damping study
# (read only), own copies of its caches. CODE: the code copy (codes/<commit>).
set -uo pipefail
R=/scratch/misterka/p2p-check-20261217; D=/scratch/misterka/p2p-damp-20261216; C=${CODE:?}; O=$R/runs/rewcheck-$SLURM_JOB_ID; mkdir -p $O $R/cache
module load gcc cuda/12.9.1 2>/dev/null
export PATH=/scratch/misterka/p2p-time-20261213/venv/bin:$PATH; export NVCC=$(command -v nvcc)
export HP_ENGINE=$D/engines/ne-50112deac5be HP_CODE=$C/bptt
export PYTHONPATH=$D/NablaPO/src:$HP_ENGINE/src:$HP_CODE
cp -rn $D/cache/dk-50112deac5be $D/cache/jax $R/cache/
export DK_CACHE_DIR=$R/cache/dk-50112deac5be JAX_COMPILATION_CACHE_DIR=$R/cache/jax NABLAPO_JAX_CACHE=$R/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DK_CCD_DOUBLE=1 DK_FP64=0 DK_HSCALE=0
cd $HP_CODE; echo "start $(date +%T) $(hostname) code=$(cat $C/COMMIT)"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9
for w in p2p curve friction; do python tools/rewardcheck.py configs/p2p_tools.toml --which $w > $O/check_$w.log 2>&1 & done
export RUN=$O CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none ARMS="0 t_p2p nm task.reward=p2p|learner.num_envs=1024 bench 1.5"
bash $C/timing/nabla_runs.sh > $O/a.txt 2>&1 & 
ARMS="0 t_curve nm task.near=curve|task.w_near=40|learner.num_envs=1024 bench 1.5" bash $C/timing/nabla_runs.sh > $O/b.txt 2>&1 &
ARMS="0 t_friction nm task.mu_rest=0.5|learner.num_envs=1024 bench 1.5" bash $C/timing/nabla_runs.sh > $O/c.txt 2>&1 &
wait
for w in p2p curve friction; do grep -a '^{"check"' $O/check_$w.log || tail -8 $O/check_$w.log; done
for w in p2p curve friction; do echo "$w DONE=$(cat $O/t_$w/DONE 2>/dev/null) $(grep -a -m1 'compiled the update' $O/t_$w.log) $(tail -1 $O/t_$w/log.jsonl 2>/dev/null | cut -c1-230)"; grep -am2 -E "Error|Traceback" $O/t_$w.log; done
echo "REWCHECK_DONE $(date +%T)"
