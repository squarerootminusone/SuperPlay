#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/dropwhy.py on the final checkpoints of h10_def_s0 and h10_noisy_s0: drops sorted by cause, the force readout
# check, carrying, fingertip penetration: stiff fingertip contacts (task.tip_pad at impedance 0.99-0.9999: less friction creep) at evaluation.
# One arm per GPU. CODE: the code copy. Outputs runs/dropwhy/<arm>/.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/${OUT:-dropwhy}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
D=$R3/runs/h10/h10_def_s0; Z=$R3/runs/h10/h10_noisy_s0
cat > $O/arms.txt <<ARMS
0 s_stiff $D --set task.tip_pad=0.0134,0.99,0.9999,0.0005,0.005
1 s_stiff_mu15 $D --set task.tip_pad=0.0134,0.99,0.9999,0.0005,0.005 task.mu_tip=1.5
2 s_stiff_noisy $R3/runs/h10/h10_noisy_s0 --set task.tip_pad=0.0134,0.99,0.9999,0.0005,0.005
3 s_noisy $R3/runs/h10/h10_noisy_s0
ARMS
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for g in 0 1 2 3; do
    (grep \"^\$g \" $O/arms.txt | while read gpu name run rest; do
       CUDA_VISIBLE_DEVICES=\$g python tools/dropwhy.py \$run $O/\$name \$rest > $O/\$name.log 2>&1 < /dev/null; done) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
while read gpu name rest; do echo "== $name"; grep -a -e '^DROPWHY' -e '^pairs' $O/$name.log | cut -c1-1500; grep -a -A12 Traceback $O/$name.log | tail -14; done < $O/arms.txt
echo "DROPWHY_DONE $(date +%T)"
