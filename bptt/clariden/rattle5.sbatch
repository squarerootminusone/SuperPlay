#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Goals for the MuJoCo-replay changes of the grasp rattle table: tools/rattle.py (2,400 runs of 20 s) on the six fixed
# policies (kinkfix/kf2_base_s0/s1, absabl/nl10_{clean,noisy}_s0/s1) under each change the engine has an option for,
# at the training step unless the change is the step. Outputs runs/rattle5/<policy>/rattle_<variant>.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/rattle5; mkdir -p $O
P0=task.play_timestep=0; T3=task.timestep=0.0033333333333333335; T1=task.timestep=0.001
SM="task.obj_solmix=10000"
cat > $O/variants.txt <<V
conv $P0 task.iterations=100
dt1 $P0 $T1
imp1 $P0 task.impratio=1
imp3 $P0 task.impratio=3
imp1_dt3 $P0 task.impratio=1 $T3
imp1_dt1 $P0 task.impratio=1 $T1
elliptic $P0 task.cone=elliptic
mu2 $P0 task.mu_rest=1.0 task.mu_tip=2.0
tc20 $P0 task.obj_solimp=0.7,0.97,0.00055,0.5,2 task.obj_solref=0.02,1 $SM
V
POL="kinkfix/kf2_base_s0 kinkfix/kf2_base_s1 absabl/nl10_clean_s0 absabl/nl10_clean_s1 absabl/nl10_noisy_s0 absabl/nl10_noisy_s1"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  i=0; for p in $POL; do while read -r name sets; do echo \"\$p \$name \$sets\"; done < $O/variants.txt; done > $O/queue.txt
  for g in 0 1 2 3; do
    (awk -v g=\$g 'NR % 4 == g' $O/queue.txt | while read -r p name sets; do n=\$(basename \$p); mkdir -p $O/\$n
       set -- \$sets; a=(); for s in \"\$@\"; do a+=(--set \"\$s\"); done
       CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$p $O/\$n \$name \"\${a[@]}\" > $O/\$n/\$name.log 2>&1
       echo \"\$n \$name rc=\$? \$(date +%T)\"; done) &
  done; wait" < /dev/null 2>&1 | grep -v skybox
for f in $O/*/*.log; do grep -a RATTLE $f | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l.split('RATTLE ',1)[1]); print('$f'.split('/')[-2], d['name'], 'goals %.2f share %.3f drops %.3f f50 %.1f jump95 %.1f' % (d['goals'], d['share_goal'], d['drops'], d['f50'], d['jump95']))"; done
echo "RATTLE5_DONE $(date +%T)"
