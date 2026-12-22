#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/gripdepth.py on the 19 Dec default's 1 h runs (sp2_def_s0, s1) and the no-effort-cost run (rc_nobonusfar_s0):
# the touching fingers' servo load, to set the target-force and force-layer values. Outputs runs/grip2/<run>.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/grip2; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in sp2_def_s0 sp2_def_s1 rc_nobonusfar_s0; do
    CUDA_VISIBLE_DEVICES=\$g python tools/gripdepth.py $R2/runs/absabl/\$r $O/\$r --repeat 1 > $O/\$r.log 2>&1 &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in sp2_def_s0 sp2_def_s1 rc_nobonusfar_s0; do echo "== $r"; grep -a -e '^GRIPDEPTH' -e '^finger' -e '^hand actuators' $O/$r.log | cut -c1-700; grep -a -A12 Traceback $O/$r.log | tail -14; done
