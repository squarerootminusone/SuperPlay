#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/sdx_hand.py (SuperDex Physics built from source, sdx/venv) on runs/handtree/handtree.npz, one held window per
# process. Outputs runs/sdxhand/w<k>/sdx_hand.json.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/sdxhand; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "cd $C/bptt && for w in ${WINDOWS:-1 2 3 4}; do
    $R2/sdx/venv/bin/python -u tools/sdx_hand.py $R2/runs/handtree/handtree.npz $O/w\$w --windows \$w --threads 64 > $O/w\$w.log 2>&1 & done; wait" < /dev/null 2>&1
for w in ${WINDOWS:-1 2 3 4}; do echo "== window $w"; grep -av -i warn $O/w$w.log | tail -9 | cut -c1-260; done
echo "SDXHAND_DONE $(date +%T)"
