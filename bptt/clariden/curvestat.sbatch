#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# First 20 s of the 2 h curve-15 runs and their defaults (runs/absabl_rec/h2_*): goals, stalls, falls (stat56.py), drops
# (droptime.py), where the time of a goal goes (goaltime.py, 15 deg).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; Q=$R2/runs/absabl_rec
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m15.sh && cd \$HP_CODE &&
  python tools/stat56.py $Q h2_base_s0 h2_base_s1 h2_near15_s0 h2_near15_s1;
  python tools/droptime.py $Q/h2_base_s0 $Q/h2_base_s1 $Q/h2_near15_s0 $Q/h2_near15_s1;
  python tools/goaltime.py 15 $Q/h2_base_s0 $Q/h2_base_s1 $Q/h2_near15_s0 $Q/h2_near15_s1" < /dev/null 2>&1 | grep -v skybox
echo "CURVESTAT_DONE $(date +%T)"
