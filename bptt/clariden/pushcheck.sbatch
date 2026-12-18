#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before the realism runs (real_a.txt): tools/pushcheck.py, and tools/delaycheck.py with every setting on, on m17.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/realcheck; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/pushcheck.py configs/p2p_tools.toml --set task.push_force=16.7 task.push_torque=1.67 > $O/push.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/delaycheck.py configs/p2p_tools.toml --set task.delay_act=3 task.delay_obs=3 task.delay_obj=9 task.noise_obj_pos=0.01 task.noise_obj_rot=5 task.push_force=16.7 task.push_torque=1.67 > $O/delay.log 2>&1 &
  wait" < /dev/null 2>&1 | grep -v skybox
bad=0
for f in push delay; do grep -a '^{"check"' $O/$f.log || tail -20 $O/$f.log; grep -qa '"pass": true' $O/$f.log || bad=1; done
echo "REALCHECK_DONE bad=$bad $(date +%T)"; exit $bad
