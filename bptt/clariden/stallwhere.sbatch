#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/stallwhere.py on the 1 h reward-variant recordings (runs/absabl_rec/v1_*), one process per recording.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; Q=$R2/runs/absabl_rec; O=$R2/runs/varcheck/stallwhere; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  for n in v1_base_s0 v1_base_s1 v1_rot_s0 v1_rot_s1 v1_nearrot_s0 v1_nearrot_s1 v1_sph6_s0 v1_sph6_s1 v1_sph12_s0 v1_sph12_s1; do
    python tools/stallwhere.py $Q/\$n > $O/\$n.json 2> $O/\$n.err & done; wait" < /dev/null 2>&1 | grep -v skybox
for f in $O/v1_*.json; do cat $f; [ -s $f ] || tail -5 ${f%.json}.err; done
echo "STALLWHERE_DONE $(date +%T)"
