#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/gripdepth.py: how far the finger targets sit inside the tool, on the final checkpoints of the four 10-hour runs
# (runs/h10, one per GPU), then the 2-hour default (the 22.8 policy) on GPU 0. CODE: the code copy (R3/codes/<commit> of
# main). Outputs runs/grip/<run>/gripdepth.json.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/grip; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in h10_def_s0 h10_def_s1 h10_noisy_s0 h10_noisy_s1; do
    if [ \$g = 0 ]; then
      (CUDA_VISIBLE_DEVICES=0 python tools/gripdepth.py $R3/runs/h10/\$r $O/\$r > $O/\$r.log 2>&1
       CUDA_VISIBLE_DEVICES=0 python tools/gripdepth.py /iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/absabl/noise01 $O/h2_def > $O/h2_def.log 2>&1) &
    else
      CUDA_VISIBLE_DEVICES=\$g python tools/gripdepth.py $R3/runs/h10/\$r $O/\$r > $O/\$r.log 2>&1 &
    fi
    g=\$((g + 1)); done; wait" < /dev/null 2>&1 | grep -v skybox
for r in h10_def_s0 h10_def_s1 h10_noisy_s0 h10_noisy_s1 h2_def; do echo "== $r"; grep -a -e '^GRIPDEPTH' -e '^finger' -e '^hand actuators' $O/$r.log | cut -c1-600; grep -a -A12 Traceback $O/$r.log | tail -14; done
echo "GRIPDEPTH_DONE $(date +%T)"
