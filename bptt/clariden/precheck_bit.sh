#!/bin/bash
# Before the baseline round trains: tools/bitcheck.py (1,024 worlds, fixed rollout and window gradient) of the default
# config on env-m18d.sh (m18) and on ENVF (m25), GPUs 0 and 1, then their comparison. Reports only (exit 0).
set -uo pipefail
O=$RUN/precheck-$SLURM_JOB_ID; mkdir -p $O
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  (source $CODE/bptt/clariden/env-m18d.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=0 && cd \$HP_CODE && python tools/bitcheck.py configs/p2p_tools.toml --out $O/m18d.npz > $O/m18d.log 2>&1; echo \"bitcheck m18d rc=\$?\") &
  (source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=1 && cd \$HP_CODE && python tools/bitcheck.py configs/p2p_tools.toml --out $O/m25.npz > $O/m25.log 2>&1; echo \"bitcheck m25 rc=\$?\") &
  wait; source $ENVF && cd \$HP_CODE && python tools/bitcheck.py --compare $O/m18d.npz $O/m25.npz; echo \"BITCHECK compare rc=\$?\"" < /dev/null 2>&1 | grep -v skybox
exit 0
