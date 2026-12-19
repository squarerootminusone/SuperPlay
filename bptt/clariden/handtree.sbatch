#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=16
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/handtree.py on the bench page clip nl10_clean ep0 (the brush): export for tools/sdx_replay.py and MuJoCo C's
# prescribed-hand replay. Windows: first grab (0.1-1.5 s), re-grab (6.3-7.5 s), holds (2-3 s, 8-9 s, 14-15 s).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/handtree; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE && export PYTHONPATH=\$PYTHONPATH:\$HP_CODE/tools &&
  python tools/handtree.py $R2/runs/clips/nl10_clean_s0/type 0 $O 5:75 315:375 100:150 400:450 700:750" < /dev/null 2>&1 | grep -v skybox
echo "HANDTREE_DONE $(date +%T)"
