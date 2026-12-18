#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/holdtest.py on the 10 h default: frozen grasps held 3 s. Is the creep the soft friction constraint's (slip
# speed ~ (1-d)/d x load, whatever the squeeze)? Fingertip contacts at impedance d 0.99-0.9999 (stiff), 0.9-0.99, a soft
# 3 mm pad, and the default (d about 0.95 at the usual depth). CODE: the code copy. Outputs runs/${OUT}/<arm>/.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/${OUT:-dropwhy}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
D=$R3/runs/h10/h10_def_s0; Z=$R3/runs/h10/h10_noisy_s0
cat > $O/arms.txt <<ARMS
0 c_def $D --hold 3
1 c_stiff $D --hold 3 --set task.tip_pad=0.0134,0.99,0.9999,0.0005,0.005
2 c_pad3 $D --hold 3 --set task.tip_pad=0.03,0.5,0.95,0.004,0.005
3 c_stiff_d1 $D --hold 3 --set task.tip_pad=0.0134,0.9,0.99,0.0005,0.005
ARMS
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  for g in 0 1 2 3; do
    (grep \"^\$g \" $O/arms.txt | while read gpu name run rest; do
       CUDA_VISIBLE_DEVICES=\$g python tools/holdtest.py \$run $O/\$name \$rest > $O/\$name.log 2>&1 < /dev/null; done) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
while read gpu name rest; do echo "== $name"; grep -a -e '^HOLD' -e '^worlds' $O/$name.log | cut -c1-1500; grep -a -A12 Traceback $O/$name.log | tail -14; done < $O/arms.txt
echo "HOLD_DONE $(date +%T)"
