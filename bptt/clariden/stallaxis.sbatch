#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/stallaxis.py on the 2 h default recordings (runs/absabl_rec/h2_base_s*) and the per-step P2P reward's (runs/p2pstall/rec/d_step_s*).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m15.sh && cd \$HP_CODE &&
  python tools/stallaxis.py $R2/runs/absabl_rec/h2_base_s0 $R2/runs/absabl_rec/h2_base_s1 $R2/runs/p2pstall/rec/d_step_s0 $R2/runs/p2pstall/rec/d_step_s1" < /dev/null 2>&1 | grep -v skybox
echo "STALLAXIS_DONE $(date +%T)"
