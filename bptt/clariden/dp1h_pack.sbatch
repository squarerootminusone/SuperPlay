#!/bin/bash
#SBATCH --account=ab037 --partition=preemptable --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=01:30:00
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-wscale/logs/%x-%j.out
# Pack ALL FOUR 1-GPU 1h world-scaling arms onto ONE 4-GPU node (1 GPU + 72 Grace cores each):
#   GPU 0 (CPUs 0-71)    : 1x1,024 worlds (collector 4,096, targets.batch 16,384)
#   GPU 1 (CPUs 72-143)  : 1x2,048 worlds (collector 4,096, targets.batch 16,384)
#   GPU 2 (CPUs 144-215) : 1x4,096 worlds (collector 4,096, targets.batch 16,384)
#   GPU 3 (CPUs 216-287) : 1x8,192 worlds (collector 8,192, targets.batch 16,384)
set -uo pipefail
export ROOT=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
R2=$ROOT; C=$R2/${CODE:-code-wscale}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp-cap.sh}
SEED=${SEED:-0}
HOURS=${HOURS:-1.0}
BASE=$R2/runs/${RUNDIR:-dp1h}/s${SEED}
UE="uenv --repo ${UENV_REPO:-/capstor/scratch/cscs/paulmist/ne-implicit/.uenv} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) seed=$SEED hours=$HOURS eng=${AGP_ENGINE:-ne-m30}"

if [ ! -d "$R2/NablaPO-dp" ]; then
  cp -a /capstor/scratch/cscs/paulmist/p2p-cap28/NablaPO-mem "$R2/NablaPO-dp"
  (cd "$R2/NablaPO-dp" && patch -p1 < "$C/bptt/nablapo_patches/dp.patch") || { echo "DP_PATCH_FAILED"; exit 1; }
fi

XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"

run_one() {
  local arm=$1 gpu=$2 cpus=$3 n=$4 nc=$5 tb=$6
  local O="$BASE/$arm"
  rm -rf "$O" && mkdir -p "$O"
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
    set -uo pipefail
    export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-m30} DK_FP64=0 DK_ADJ_GEOM_POOL=1
    source $ENVF
    export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
    export XLA_FLAGS='$XLA_CBW'
    export CUDA_VISIBLE_DEVICES=$gpu
    cd \$HP_CODE
    echo \"=== PACK arm=$arm gpu=$gpu cpus=$cpus worlds=$n col=$nc start=\$(date +%T) ===\"
    taskset -c $cpus nablapo-train configs/p2p_tools.toml --out $O \
      --set run.hours=$HOURS run.updates=1000000 eval.every=500 run.ckpt_every=2000 run.log_every=10 \
      learner.window.remat=true task.remat_names=true task.log_cur=true run.seed=$SEED \
      learner.num_envs=$n learner.collector.envs=$nc learner.targets.batch=$tb \
      > $O/train.log 2>&1 < /dev/null
    echo \"TRAIN_RC=\$? arm=$arm \$(date +%T)\"
    if [ -e $O/DONE ] || [ -d $O/ckpt ]; then
      taskset -c $cpus python tools/rattle.py $O $O/rattle > $O/rattle.log 2>&1 < /dev/null
      echo \"RATTLE_RC=\$? arm=$arm \$(date +%T)\"
    fi
  " < /dev/null 2>&1 | grep -v skybox
}

run_one 1k   0 0-71    1024 4096 16384 & P0=$!
run_one 2k   1 72-143  2048 4096 16384 & P1=$!
run_one 4k1g 2 144-215 4096 4096 16384 & P2=$!
run_one 8k1g 3 216-287 8192 8192 16384 & P3=$!
wait $P0 $P1 $P2 $P3
echo "DP1H_PACK4_DONE $(date +%T)"
