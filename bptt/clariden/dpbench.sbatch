#!/bin/bash
#SBATCH --account=ab037 --partition=debug --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:25:00
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-wscale/logs/%x-%j.out
# 1-GPU solo vs 4-GPU data-parallel (jax.pmap) benchmark on P2P with NablaEngine feat/adj-geom-pool (DK_ADJ_GEOM_POOL=1).
# Arms run sequentially on the node so each has full node bandwidth / NVLink:
#   dp1_1k : 1 GPU,  1,024 worlds (collector 4,096, targets.batch 16,384)
#   dp1_2k : 1 GPU,  2,048 worlds (collector 4,096, targets.batch 16,384)
#   dp4_4k : 4 GPUs, 4,096 worlds (4x1,024, collector 16,384, targets.batch 65,536)
#   dp4_8k : 4 GPUs, 8,192 worlds (4x2,048, collector 16,384, targets.batch 65,536)
set -uo pipefail
export ROOT=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
R2=$ROOT; C=$R2/${CODE:?}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp-cap.sh}
O=$R2/runs/${RUNDIR:-dpbench}; mkdir -p $O
UE="uenv --repo ${UENV_REPO:-/capstor/scratch/cscs/paulmist/ne-implicit/.uenv} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT 2>/dev/null) engine=${AGP_ENGINE:-ne-adjpool}"

# Build patched NablaPO-dp copy (NablaPO-mem + dp.patch) if absent
if [ ! -d "$R2/NablaPO-dp" ]; then
  cp -a /capstor/scratch/cscs/paulmist/p2p-cap28/NablaPO-mem "$R2/NablaPO-dp"
  (cd "$R2/NablaPO-dp" && patch -p1 < "$C/bptt/nablapo_patches/dp.patch") || { echo "DP_PATCH_FAILED"; exit 1; }
fi

XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"
COMMON="run.updates=1000000 eval.every=1000000 run.ckpt_every=1000000 run.log_every=10 learner.window.remat=true task.remat_names=true run.seed=0"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} DK_FP64=0 DK_ADJ_GEOM_POOL=${DK_ADJ_GEOM_POOL:-1}
  source $ENVF
  export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
  export XLA_FLAGS='$XLA_CBW'
  cd \$HP_CODE

  run_arm() {
    local nm=\$1 devs=\$2 n=\$3 nc=\$4 tb=\$5 mins=\$6
    local out=$O/s1/\$nm t0=\$SECONDS
    if [ -e \$out/DONE ]; then echo \"=== arm \$nm SKIP (DONE) ===\"; return 0; fi
    rm -rf \$out && mkdir -p \$out
    echo \"=== arm \$nm devs=\$devs worlds=\$n col=\$nc tbatch=\$tb min=\$mins start=\$(date +%T) ===\"
    CUDA_VISIBLE_DEVICES=\$devs timeout --kill-after=30 480 \
      nablapo-train configs/p2p_tools.toml --out \$out \
      --set run.hours=\$(python -c \"print(\$mins / 60)\") $COMMON \
      learner.num_envs=\$n learner.collector.envs=\$nc learner.targets.batch=\$tb \
      > \$out.log 2>&1 < /dev/null
    local rc=\$?
    echo \"arm \$nm rc=\$rc \$((SECONDS - t0))s \$(date +%T) \$(grep -m1 'compiled the update' \$out.log)\"
    grep -m3 -E 'Traceback|Error|error:' \$out.log | cut -c1-300
  }

  run_arm dp1_1k 0       1024  4096 16384 3
  run_arm dp1_2k 0       2048  4096 16384 3
  run_arm dp4_4k 0,1,2,3 4096 16384 65536 3
  run_arm dp4_8k 0,1,2,3 8192 16384 65536 3
" < /dev/null 2>&1 | grep -v skybox

python3 $C/bptt/clariden/util/speed.py $O
echo "DPBENCH_DONE $(date +%T)"
