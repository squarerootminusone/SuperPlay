#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# After the review fixes (18 Dec): pushcheck (latched gate, push at the true centre of mass), chaincheck on the default
# (sphere12 by default), delaycheck on the noisy config with act_hist=4 obs_lag=all.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/fixcheck; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE
  [ \"\${ONLY:-}\" = chain ] || CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/pushcheck.py configs/p2p_tools.toml --set task.push_force=16.7 task.push_torque=1.67 > $O/push.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/chaincheck.py configs/p2p_tools.toml > $O/chain.log 2>&1 &
  [ \"\${ONLY:-}\" = chain ] || CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/delaycheck.py configs/p2p_tools_noisy.toml --set task.act_hist=4 task.obs_lag=all > $O/delay.log 2>&1 &
  wait" < /dev/null 2>&1 | grep -v skybox
for f in push chain delay; do echo "== $f"; grep -a '^{' $O/$f.log | cut -c1-600 | tail -6 || tail -20 $O/$f.log; done
echo "FIXCHECK_DONE $(date +%T)"
