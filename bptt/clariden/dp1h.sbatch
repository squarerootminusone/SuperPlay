#!/bin/bash
#SBATCH --account=ab037 --partition=preemptable --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=01:30:00
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-wscale/logs/%x-%j.out
# 1 h wall-clock training comparison on merged NablaEngine m30 (DK_ADJ_GEOM_POOL=1) + curriculum-synced NablaPO-dp:
#   ARM=1k   : 1 GPU,  1,024 worlds (collector 4,096,  targets.batch 16,384)
#   ARM=2k   : 1 GPU,  2,048 worlds (collector 4,096,  targets.batch 16,384)
#   ARM=4k1g : 1 GPU,  4,096 worlds (collector 4,096,  targets.batch 16,384)
#   ARM=4k   : 4 GPUs, 4,096 worlds (collector 16,384, targets.batch 65,536)
#   ARM=8k   : 4 GPUs, 8,192 worlds (collector 16,384, targets.batch 65,536)
# Followed by tools/rattle.py (3.33 ms play step, goals / drops / grip) on the final checkpoint.
set -uo pipefail
export ROOT=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
R2=$ROOT; C=$R2/${CODE:-code-wscale}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp-cap.sh}
ARM=${ARM:?set ARM=1k|2k|4k1g|4k|8k}
SEED=${SEED:-0}
HOURS=${HOURS:-1.0}
O=$R2/runs/${RUNDIR:-dp1h}/s${SEED}/${ARM}; mkdir -p "$O"
UE="uenv --repo ${UENV_REPO:-/capstor/scratch/cscs/paulmist/ne-implicit/.uenv} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) arm=$ARM seed=$SEED hours=$HOURS code=$(cat $C/COMMIT 2>/dev/null) eng=${AGP_ENGINE:-ne-m30}"

if [ "$ARM" = "1k" ]; then
  DEVS="0"; N=1024; NC=4096; TB=16384
elif [ "$ARM" = "2k" ]; then
  DEVS="0"; N=2048; NC=4096; TB=16384
elif [ "$ARM" = "4k1g" ]; then
  DEVS="0"; N=4096; NC=4096; TB=16384
elif [ "$ARM" = "4k" ]; then
  DEVS="0,1,2,3"; N=4096; NC=16384; TB=65536
elif [ "$ARM" = "8k" ]; then
  DEVS="0,1,2,3"; N=8192; NC=16384; TB=65536
else
  echo "Unknown ARM=$ARM"; exit 2
fi

# Ensure patched NablaPO-dp exists
if [ ! -d "$R2/NablaPO-dp" ]; then
  cp -a /capstor/scratch/cscs/paulmist/p2p-cap28/NablaPO-mem "$R2/NablaPO-dp"
  (cd "$R2/NablaPO-dp" && patch -p1 < "$C/bptt/nablapo_patches/dp.patch") || { echo "DP_PATCH_FAILED"; exit 1; }
fi

XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  set -uo pipefail
  export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-m30} DK_FP64=0 DK_ADJ_GEOM_POOL=1
  source $ENVF
  export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
  export XLA_FLAGS='$XLA_CBW'
  cd \$HP_CODE

  echo \"=== TRAIN arm=$ARM devs=$DEVS worlds=$N col=$NC tbatch=$TB hours=$HOURS start=\$(date +%T) ===\"
  CUDA_VISIBLE_DEVICES=$DEVS nablapo-train configs/p2p_tools.toml --out $O \
    --set run.hours=$HOURS run.updates=1000000 eval.every=500 run.ckpt_every=2000 run.log_every=10 \
    learner.window.remat=true task.remat_names=true task.log_cur=true run.seed=$SEED \
    learner.num_envs=$N learner.collector.envs=$NC learner.targets.batch=$TB \
    > $O/train.log 2>&1 < /dev/null
  rc=\$?
  echo \"TRAIN_RC=\$rc \$(date +%T) \$(grep -m1 'compiled the update' $O/train.log)\"
  grep -m5 -E 'Traceback|Error|error:' $O/train.log | cut -c1-300 || true

  if [ -e $O/DONE ] || [ -d $O/ckpt ]; then
    echo \"=== RATTLE arm=$ARM start=\$(date +%T) ===\"
    CUDA_VISIBLE_DEVICES=0 python tools/rattle.py $O $O/rattle > $O/rattle.log 2>&1 < /dev/null
    echo \"RATTLE_RC=\$? \$(date +%T)\"
    tail -n 15 $O/rattle.log
  fi
" < /dev/null 2>&1 | grep -v skybox

echo "DP1H_DONE arm=$ARM $(date +%T)"
