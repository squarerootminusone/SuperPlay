#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/dropwhy.py on the final checkpoints of h10_def_s0 and h10_noisy_s0: drops sorted by cause, the force readout
# check, carrying, creep and slip kinematics over training (0.7, 2.1, 4.9 and 10 h) and with fingertip friction 1.5.
# Arms run 2 per GPU. CODE: the code copy. Outputs runs/dropwhy/<arm>/.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/${OUT:-dropwhy}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
D=$R3/runs/h10/h10_def_s0; Z=$R3/runs/h10/h10_noisy_s0
cat > $O/arms.txt <<ARMS
0 t_def_10k $D --update 10000
0 t_def_30k $D --update 30000
1 t_def_70k $D --update 70000
1 t_def_final $D
2 t_noisy_final $Z
2 t_def_tipmu $D --set task.mu_rest=1 task.mu_tip=1.5
3 t_def_s1_final $R3/runs/h10/h10_def_s1
3 t_def_s1_10k $R3/runs/h10/h10_def_s1 --update 10000
ARMS
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for g in 0 1 2 3; do
    (grep \"^\$g \" $O/arms.txt | while read gpu name run rest; do
       CUDA_VISIBLE_DEVICES=\$g python tools/dropwhy.py \$run $O/\$name \$rest > $O/\$name.log 2>&1 < /dev/null; done) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
while read gpu name rest; do echo "== $name"; grep -a -e '^DROPWHY' -e '^pairs' $O/$name.log | cut -c1-1500; grep -a -A12 Traceback $O/$name.log | tail -14; done < $O/arms.txt
echo "DROPWHY_DONE $(date +%T)"
