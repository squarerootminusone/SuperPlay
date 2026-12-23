#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=preemptable --time=00:12:00 --job-name=throw-vid
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Generic 4-GPU rollout + EGL render script.
# Pass SPECS="name1:run1:ckpt1 name2:run2:ckpt2 ..." and VIDDIR=... via --export.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-throw
ENVF=$CODE/bptt/clariden/env-cap28.sh
V=$R2/runs/${VIDDIR:-throw-videos-v4}
SPECS=${SPECS:-"toss_v4_s0:$R2/runs/throw-v4/toss_v4_s0:2000 toss_v4_high:$R2/runs/throw-v4/toss_v4_high:0 toss_v4_h48:$R2/runs/throw-v4-h/toss_v4_h48:0 toss_v4_h64:$R2/runs/throw-v4-h/toss_v4_h64:0"}
mkdir -p "$V"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) out=$V specs=$SPECS"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  idx=0
  for sp in $SPECS; do
    IFS=: read -r name run ckpt <<< \"\$sp\"
    gpu=\$((idx % 4))
    (CUDA_VISIBLE_DEVICES=\$gpu python tools/render_throw.py rollout \"\$run\" \"$V/\$name\" --episodes 2 --ckpt \"\$ckpt\" && \
     CUDA_VISIBLE_DEVICES=\$gpu MUJOCO_GL=egl python tools/render_throw.py render \"$V/\$name\") > \"$V/\$name.log\" 2>&1 &
    idx=\$((idx + 1))
    sleep 2
  done
  wait
  for sp in $SPECS; do
    IFS=: read -r name run ckpt <<< \"\$sp\"
    echo \"=== \$name ===\"
    cat \"$V/\$name.log\"
  done
" < /dev/null 2>&1 | grep --line-buffered -v skybox
echo "RENDER_BATCH_DONE $(date +%T)"
