#!/bin/bash
#SBATCH --account=ab037 --partition=preemptable --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:58:00
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-wscale/logs/%x-%j.out
# Resume 4-GPU 4x1,024 Play2Perfect run from 1h checkpoint to 2.0h total + rattle.py (3.33 ms play eval).
set -uo pipefail
export ROOT=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
R2=$ROOT; C=$R2/${CODE:-code-wscale}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp-cap.sh}
O=$R2/runs/dp1h/s0/4k
CKPT=$(ls -t $O/ckpt/full_*.npz | head -n 1)
UE="uenv --repo ${UENV_REPO:-/capstor/scratch/cscs/paulmist/ne-implicit/.uenv} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) resume=$CKPT"
rm -f "$O/DONE"
XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  set -uo pipefail
  export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-m30} DK_FP64=0 DK_ADJ_GEOM_POOL=1
  source $ENVF
  export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
  export XLA_FLAGS='$XLA_CBW'
  cd \$HP_CODE
  CUDA_VISIBLE_DEVICES=0,1,2,3 nablapo-train --out $O --resume $CKPT --set run.hours=1.80 \
    >> $O/train.log 2>&1 < /dev/null
  echo \"TRAIN_2H_RC=\$? \$(date +%T)\"
  CUDA_VISIBLE_DEVICES=0 python tools/rattle.py $O $O/rattle dp2h_4k > $O/rattle.log 2>&1 < /dev/null
  echo \"RATTLE_RC=\$? \$(date +%T)\"
  tail -n 10 $O/rattle.log
" < /dev/null 2>&1 | grep -v skybox
echo "DP2H_4K_DONE $(date +%T)"
