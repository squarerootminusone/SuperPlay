#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:10:00
#SBATCH --job-name=armcheck
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# tools/armcheck.py on the default config, then 2 minutes of training with it. Engine and learner of the damping study
# (read only), own copies of its caches. CODE: the code copy (codes/<commit>).
set -uo pipefail
R=/scratch/misterka/p2p-check-20261217; D=/scratch/misterka/p2p-damp-20261216; C=${CODE:?}; O=$R/runs/armcheck-$SLURM_JOB_ID; mkdir -p $O $R/cache
module load gcc cuda/12.9.1 2>/dev/null
export PATH=/scratch/misterka/p2p-time-20261213/venv/bin:$PATH; export NVCC=$(command -v nvcc)
export HP_ENGINE=$D/engines/ne-50112deac5be HP_CODE=$C/bptt
export PYTHONPATH=$D/NablaPO/src:$HP_ENGINE/src:$HP_CODE
cp -rn $D/cache/dk-50112deac5be $D/cache/jax $R/cache/
export DK_CACHE_DIR=$R/cache/dk-50112deac5be JAX_COMPILATION_CACHE_DIR=$R/cache/jax NABLAPO_JAX_CACHE=$R/cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DK_CCD_DOUBLE=1 DK_FP64=0 DK_HSCALE=0
cd $HP_CODE; echo "start $(date +%T) $(hostname) code=$(cat $C/COMMIT)"
python tools/armcheck.py configs/p2p_tools.toml 2>&1 | grep -v skybox | tail -25; echo "check end $(date +%T)"
export RUN=$O CONFIG=configs/p2p_tools.toml TASK_OVERRIDE=' ' PREBUILD_SCENES=none ARMS="0 t_default nm run.seed=0|learner.num_envs=1024 bench 2"
bash $C/timing/nabla_runs.sh 2>&1 | tail -5
grep -a 'replay:' $O/t_default.log; tail -2 $O/t_default/log.jsonl 2>/dev/null | cut -c1-700; tail -4 $O/t_default.log | cut -c1-500
echo "ARMCHECK_DONE $(date +%T)"
