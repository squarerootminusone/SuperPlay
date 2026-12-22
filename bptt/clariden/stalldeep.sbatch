#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/stalldeep.py on the 1 h default and two-sphere recordings (runs/absabl_rec/v1_base_s*, v1_sph12_s*).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; Q=$R2/runs/absabl_rec; O=$R2/runs/varcheck/stalldeep; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  for n in v1_base_s0 v1_base_s1 v1_sph12_s0 v1_sph12_s1; do
    python tools/stalldeep.py $Q/\$n > $O/\$n.json 2> $O/\$n.err & done; wait" < /dev/null 2>&1 | grep -v skybox
for f in $O/v1_*.json; do echo "$f $(wc -c < $f)"; [ -s $f ] || tail -8 ${f%.json}.err; done
echo "STALLDEEP_DONE $(date +%T)"
