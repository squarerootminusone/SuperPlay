#!/bin/bash
#SBATCH --account=ab037 --partition=debug --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:25:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bitwise parity, register/SASS audit, and 1k vs 2k speed scaling of NablaEngine feat/adj-geom-pool (DK_ADJ_GEOM_POOL=1).
# Usage:
#   cbatch --export=ALL,CODE=code-wscale,AGP_ENGINE=ne-adjpool bptt/clariden/agpcheck.sbatch
set -uo pipefail
export ROOT=${ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214}
R2=$ROOT; C=$R2/${CODE:?}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp.sh}
O=$R2/runs/${RUNDIR:-agpcheck}; mkdir -p $O/bit $O/speed
UE="uenv --repo ${UENV_REPO:-/iopsstor/scratch/cscs/wkim/.uenv-images} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT 2>/dev/null) engine=${AGP_ENGINE:-ne-adjpool} root=$R2"

# Phase 1: bitcheck (1,024 worlds, deterministic XLA) + cuobjdump resource/SASS audit on GPUs 0-3
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  export AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS='--xla_gpu_deterministic_ops=true'
  (source $ENVF && export CUDA_VISIBLE_DEVICES=0 DK_ADJ_GEOM_POOL=0 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/base.npz > $O/bit/base.log 2>&1; echo \"bit base rc=\$? \$(tail -1 $O/bit/base.log | cut -c1-200)\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=1 DK_ADJ_GEOM_POOL=1 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_uncap.npz > $O/bit/agp_uncap.log 2>&1; echo \"bit agp_uncap rc=\$? \$(tail -1 $O/bit/agp_uncap.log | cut -c1-200)\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=2 DK_ADJ_GEOM_POOL=1 DK_SM90_FOREST_ADJ_CAP=1 DK_SM90_ADJ_CAP=128 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_128.npz > $O/bit/agp_128.log 2>&1; echo \"bit agp_128 rc=\$? \$(tail -1 $O/bit/agp_128.log | cut -c1-200)\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=3 DK_ADJ_GEOM_POOL=1 DK_SM90_FOREST_ADJ_CAP=1 DK_SM90_ADJ_CAP=168 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_168.npz > $O/bit/agp_168.log 2>&1; echo \"bit agp_168 rc=\$? \$(tail -1 $O/bit/agp_168.log | cut -c1-200)\") &
  wait
  source $ENVF && cd \$HP_CODE
  for nm in agp_uncap agp_128 agp_168; do
    echo \"=== BITCHECK base vs \$nm ===\"
    python tools/bitcheck.py --compare $O/bit/base.npz $O/bit/\$nm.npz || true
  done
  echo '=== CUOBJDUMP RESOURCE USAGE & SASS SIZE ==='
  for so in \$(ls -t \$DK_CACHE_DIR/*.so 2>/dev/null | head -n 6); do
    echo \"-- \$so --\"
    cuobjdump -res-usage \"\$so\" 2>&1 | grep -A1 -E 'Function : (k_adjoint|k_agp_|k_post|k_pre)([^a-z_]|$)'
    cuobjdump -elf \"\$so\" 2>&1 | grep -E '\.text\.(k_adjoint|k_agp_|k_post|k_pre)' | head -n 20
  done" < /dev/null 2>&1 | grep -v skybox

# Phase 2: 4-minute speed scaling (1,024 vs 2,048 worlds; off vs uncap / 168 / 128 cap)
ARMS="0 agp0_1k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=0|learner.num_envs=1024|run.seed=0 bench 4
0 agp1_1k_128 nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=128|learner.num_envs=1024|run.seed=0 bench 4
1 agp0_2k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=0|learner.num_envs=2048|run.seed=0 bench 4
1 agp1_2k_uncap nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|learner.num_envs=2048|run.seed=0 bench 4
2 agp1_2k_168 nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=168|learner.num_envs=2048|run.seed=0 bench 4
2 agp1_1k_168 nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=168|learner.num_envs=1024|run.seed=0 bench 4
3 agp1_2k_128 nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=128|learner.num_envs=2048|run.seed=0 bench 4"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "export AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} && source $ENVF && export DK_FP64=0 && cd \$HP_CODE && \
   CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=' ' RUN=$O/speed/s1 bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox

python3 $C/bptt/clariden/util/speed.py $O/speed
echo "AGPCHECK_DONE $(date +%T)"
