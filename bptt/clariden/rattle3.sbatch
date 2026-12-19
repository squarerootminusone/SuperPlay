#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/rattle.py on the four 10 h no-lift runs (clean and noisy, seeds 0 and 1) under five fixes at 6.67 ms (tool contact time constant, impratio), every tool
# from 2 starts, one run per GPU. Outputs runs/rattle3/<run>/rattle_<arm>.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/rattle3
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$CODE"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  R() { g=\$1; run=\$2; shift 2; mkdir -p $O/\$run; for spec in \"\$@\"; do name=\${spec%%:*}; sets=\${spec#*:}; a=''; for s in \${sets//+/ }; do [ \$s = - ] || a=\"\$a --set \$s\"; done
        CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/absabl/\$run $O/\$run \$name --repeat 2 \$a > $O/\$run/\$name.log 2>&1; done; }
  A='tc40:task.obj_solref=0.04,1 imp1_tc40:task.impratio=1+task.obj_solref=0.04,1 imp1_tc30:task.impratio=1+task.obj_solref=0.03,1 imp1_tc40d2:task.impratio=1+task.obj_solref=0.04,2 imp3_tc40:task.impratio=3+task.obj_solref=0.04,1'
  g=0; for run in nl10_clean_s0 nl10_clean_s1 nl10_noisy_s0 nl10_noisy_s1; do R \$g \$run \$A & g=\$((g + 1)); done
  wait" < /dev/null 2>&1 | grep -v skybox
for run in nl10_clean_s0 nl10_clean_s1 nl10_noisy_s0 nl10_noisy_s1; do echo "== $run"; (cd $O/$run && python3 $R2/ana/rattletab.py tc40 imp1_tc40 imp1_tc30 imp1_tc40d2 imp3_tc40); done
echo "RATTLE3_DONE $(date +%T)"
