#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before hist_a.txt: tools/delaycheck.py on the noisy config with task.act_hist=4 and obs_lag=all (GPU 0) and pose (GPU 1).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/histcheck; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/delaycheck.py configs/p2p_tools_noisy.toml --set task.act_hist=4 task.obs_lag=all > $O/all.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/delaycheck.py configs/p2p_tools_noisy.toml --set task.act_hist=4 task.obs_lag=pose > $O/pose.log 2>&1 &
  wait" < /dev/null 2>&1 | grep -v skybox
bad=0
for f in all pose; do grep -a '^{"check"' $O/$f.log || tail -25 $O/$f.log; grep -qa '"check": "delay", "pass": true' $O/$f.log || bad=1; done
echo "HISTCHECK_DONE bad=$bad $(date +%T)"; exit $bad
