#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/rattle.py: the clean 10 h policy (nl10_clean_s0, last checkpoint) on every tool once for 20 s under engine
# settings, two arms per GPU one after the other. Outputs runs/rattle/rattle_<arm>.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/rattle; mkdir -p $O
RUN=$R2/runs/absabl/nl10_clean_s0
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$CODE"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  R() { g=\$1; shift; for spec in \"\$@\"; do name=\${spec%%:*}; sets=\${spec#*:}; a=''; for s in \${sets//,/ }; do [ \$s = - ] || a=\"\$a --set \$s\"; done
        CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $RUN $O \$name --repeat 1 \$a > $O/\$name.log 2>&1; done; }
  R 0 base:- imp3:task.impratio=3 &
  R 1 imp1:task.impratio=1 imp1_dt3:task.impratio=1,task.timestep=0.0033333333333333335 &
  R 2 dt3:task.timestep=0.0033333333333333335 dt2:task.timestep=0.002 &
  R 3 dt1:task.timestep=0.001 imp1_dt2:task.impratio=1,task.timestep=0.002 &
  wait" < /dev/null 2>&1 | grep -v skybox
for f in $O/*.log; do echo "== $f"; grep -a -e '^RATTLE' -e 'overrides' $f | cut -c1-600 || tail -12 $f; grep -q RATTLE $f || tail -12 $f; done
echo "RATTLE_DONE $(date +%T)"
