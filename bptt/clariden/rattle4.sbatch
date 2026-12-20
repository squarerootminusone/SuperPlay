#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Train at 6.67 ms, run at a shorter step: tools/rattle.py on the 60 min policies of kinkfix2 (6.67 ms) and the four 10 h
# runs at 6.67 (as trained), 5 and 3.33 ms, every tool from 2 starts. Outputs runs/rattle4/<run>/rattle_<arm>.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/rattle4
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  R() { g=\$1; shift; for rr in \"\$@\"; do run=\${rr##*/}; mkdir -p $O/\$run
        for spec in base:- dt5:task.timestep=0.005 dt3:task.timestep=0.0033333333333333335; do name=\${spec%%:*}; s=\${spec#*:}; a=''; [ \$s = - ] || a=\"--set \$s\"
          CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$rr $O/\$run \$name --repeat 2 \$a > $O/\$run/\$name.log 2>&1; done; done; }
  R 0 kinkfix/kf2_base_s0 absabl/nl10_clean_s0 & R 1 kinkfix/kf2_base_s1 absabl/nl10_clean_s1 &
  R 2 absabl/nl10_noisy_s0 & R 3 absabl/nl10_noisy_s1 & wait" < /dev/null 2>&1 | grep -v skybox
for run in kf2_base_s0 kf2_base_s1 nl10_clean_s0 nl10_clean_s1 nl10_noisy_s0 nl10_noisy_s1; do echo "== $run"; (cd $O/$run && python3 $R2/ana/rattletab.py base dt5 dt3); done
echo "RATTLE4_DONE $(date +%T)"
