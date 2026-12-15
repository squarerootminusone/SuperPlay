#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --job-name=o-recall
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# All 256 evaluation episodes of each 10 h NablaMimic policy (tools/record.py rollout --pick 0..255, seed 1: the same
# worlds as the bench page's replays), one policy per GPU, no export. For the rollout-stall statistics (pinned finger
# commands, arm creep) of timing/oscillation/roll.py. Outputs R2/runs/replay_all/<name>/record.npz.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/replay_all; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code/COMMIT)"
rec() {  # rec GPU RUN NAME
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$1 && cd \$HP_CODE &&
    python tools/record.py rollout $2 $O/$3 --envs 256 --seed 1 --pick \$(seq -s ' ' 0 255) > $O/$3.log 2>&1;
    echo \"REC $3 rc=\$? \$(grep -a -c RECORD $O/$3.log) \$(date +%T)\"" < /dev/null
}
rec 0 $R2/runs/both10h/tools_10h_s0 tools_s0 &
rec 1 $R2/runs/both10h/tools_10h_s1 tools_s1 &
rec 2 $R2/runs/mix10h/mix_10h_s0 mix_s0 &
rec 3 $R2/runs/mix10h/mix_10h_s1 mix_s1 &
wait
grep -a -A8 Traceback $O/*.log 2>/dev/null | head -40 | cut -c1-250
ls -la $O/*/record.npz
echo "RECALL_DONE $(date +%T)"
