#!/bin/bash
#SBATCH --account=ab037 --partition=debug --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:25:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bitwise parity, register/SASS audit, and 1k vs 2k speed scaling of NablaEngine feat/adj-geom-pool (DK_ADJ_GEOM_POOL=1).
# Usage:
#   cbatch --export=ALL,CODE=code-wscale,AGP_ENGINE=ne-adjpool bptt/clariden/agpcheck.sbatch
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; ENVF=$C/bptt/clariden/env-agp.sh
O=$R2/runs/${RUNDIR:-agpcheck}; mkdir -p $O/bit $O/speed
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT 2>/dev/null) engine=${AGP_ENGINE:-ne-adjpool}"

# Phase 1: bitcheck (1,024 worlds, deterministic XLA) + cuobjdump resource usage on GPUs 0-3
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  export AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} DK_FP64=0 XLA_FLAGS='--xla_gpu_deterministic_ops=true'
  (source $ENVF && export CUDA_VISIBLE_DEVICES=0 DK_ADJ_GEOM_POOL=0 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/base.npz > $O/bit/base.log 2>&1; echo \"bit base rc=\$?\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=1 DK_ADJ_GEOM_POOL=1 DK_KEEP_WORK=1 DK_NVCC_EXTRA=-lineinfo && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_uncap.npz > $O/bit/agp_uncap.log 2>&1; echo \"bit agp_uncap rc=\$?\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=2 DK_ADJ_GEOM_POOL=1 DK_SM90_FOREST_ADJ_CAP=1 DK_SM90_ADJ_CAP=128 DK_KEEP_WORK=1 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_128.npz > $O/bit/agp_128.log 2>&1; echo \"bit agp_128 rc=\$?\") &
  (source $ENVF && export CUDA_VISIBLE_DEVICES=3 DK_ADJ_GEOM_POOL=1 DK_SM90_FOREST_ADJ_CAP=1 DK_SM90_ADJ_CAP=168 DK_KEEP_WORK=1 && cd \$HP_CODE &&
   python tools/bitcheck.py configs/p2p_tools.toml --out $O/bit/agp_168.npz > $O/bit/agp_168.log 2>&1; echo \"bit agp_168 rc=\$?\") &
  wait
  source $ENVF && cd \$HP_CODE
  for nm in agp_uncap agp_128 agp_168; do
    echo \"=== BITCHECK base vs \$nm ===\"
    python tools/bitcheck.py --compare $O/bit/base.npz $O/bit/\$nm.npz || true
  done
  echo '=== CUOBJDUMP RESOURCE USAGE (newest cached variant objects) ==='
  for obj in \$(ls -t \$DK_CACHE_DIR/*/v_*.o 2>/dev/null | head -n 4); do
    echo \"-- \$obj --\"
    cuobjdump --dump-resource-usage \"\$obj\" | grep -E 'Function|k_adjoint|k_agp_|REG:|SMEM:|STACK:' | head -n 40
  done" < /dev/null 2>&1 | grep -v skybox

# Phase 2: 6-minute speed scaling (1,024 vs 2,048 worlds, off vs on+128 cap)
ARMS="0 agp0_1k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=0|learner.num_envs=1024|run.seed=0 bench 6
1 agp0_2k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=0|learner.num_envs=2048|run.seed=0 bench 6
2 agp1_1k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=128|learner.num_envs=1024|run.seed=0 bench 6
3 agp1_2k nm run.updates=1000000|eval.every=1000000|run.ckpt_every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|%DK_ADJ_GEOM_POOL=1|%DK_SM90_FOREST_ADJ_CAP=1|%DK_SM90_ADJ_CAP=128|learner.num_envs=2048|run.seed=0 bench 6"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "export AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} && source $ENVF && export DK_FP64=0 && cd \$HP_CODE && \
   CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O/speed/s1 bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox

python3 $C/bptt/clariden/util/speed.py $O/speed
echo "AGPCHECK_DONE $(date +%T)"
