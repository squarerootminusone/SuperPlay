#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bench page numbers of the four 10 h no-lift runs (nolift10h.txt): tools/dropforce.py on every checkpoint, one run per GPU,
# and tools/goalcurve.py on their 256-start recordings. Outputs runs/nl10_drops/<run>/dropforce.json and runs/nl10_drops/goalcurve.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/nl10_drops; mkdir -p $O
RUNS="nl10_noisy_s0 nl10_noisy_s1 nl10_clean_s0 nl10_clean_s1"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$CODE"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  g=0; for r in $RUNS; do
    CUDA_VISIBLE_DEVICES=\$g python tools/dropforce.py $R2/runs/absabl/\$r $O/\$r > $O/\$r.log 2>&1 &
    g=\$((g + 1)); done
  python tools/goalcurve.py $O/goalcurve.json \$(for r in $RUNS; do echo $R2/runs/absabl_rec/\$r; done) > $O/goalcurve.log 2>&1
  wait" < /dev/null 2>&1 | grep -v skybox
for r in $RUNS; do echo "== $r"; grep -a -e '^DROPFORCE' $O/$r.log | tail -3 | cut -c1-300 || tail -15 $O/$r.log; done
cat $O/goalcurve.log | tail -6
echo "NL10PAGE_DONE $(date +%T)"
