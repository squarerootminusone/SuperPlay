#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/effortstat.py on the force round's ramp runs and the default: the finger effort cost at the end.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/effort; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in fo_tl18_s0 fo_tl_s0 sp2_def_s0; do
    CUDA_VISIBLE_DEVICES=\$g python tools/effortstat.py $R2/runs/absabl/\$r > $O/\$r.log 2>&1 &
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in fo_tl18_s0 fo_tl_s0 sp2_def_s0; do echo "== $r"; grep -a '^EFFORT' $O/$r.log | cut -c1-1500; grep -a -A12 Traceback $O/$r.log | tail -10; done
