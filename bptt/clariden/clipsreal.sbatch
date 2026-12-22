#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bench page replay of a realism run (default: r1_all_s0, delays to 60 ms + stale noisy pose + pushes): cut its recording
# of the 256 starts (runs/absabl_rec/NAME, tools/record.py rollout --seed 1) to the first 20 worlds and 20 s
# (p2p-pr-20261216/tools/sub20b.py), as clipsdef2.sbatch did for the 22.8 policy, and export them.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; N=${NAME:-r1_all_s0}; C=$R2/${CODE:?}
OUT=$R2/runs/clips/$N; PR=/iopsstor/scratch/cscs/paulmist/p2p-pr-20261216/tools; mkdir -p $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE && export PYTHONPATH=$R2/pylib:\$PYTHONPATH
  python tools/epmodels.py $R2/runs/absabl_rec/$N 20 && python $PR/sub20b.py $R2/runs/absabl_rec/$N $OUT/rep20 20 1000 | tail -3 && python tools/record.py export $OUT/rep20 | tail -2" < /dev/null
echo "CLIPSREAL_DONE $(date +%T)"; ls $OUT/rep20/replay | head -3; du -sh $OUT/rep20/replay
