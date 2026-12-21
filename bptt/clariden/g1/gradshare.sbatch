#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:30:00
#SBATCH --job-name=g1-gradshare
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Each object kind's share of the actor updates (tools/g1gradshare.py), from codes/$CODE: GPUs 0-1 round 2's bank-v2
# runs resumed (copies) for 60 updates at their final policies; GPUs 2-3 the same config trained fresh for 18 minutes
# (seeds 0 and 1), every update logged. Outputs in runs/gradshare.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
G=$R/runs/gradshare; mkdir -p $G; rm -rf $G/final_s0 $G/final_s1 $G/early_s0 $G/early_s1 $G/*.jsonl
C=$R/runs/round2/g1v2_s0/config.resolved.toml
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
run() {  # GPU NAME ARGS...
  local g=$1 nm=$2; shift 2
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && timeout 1560 python tools/g1gradshare.py --out $G/$nm --log $G/$nm.jsonl $* > $G/$nm.log 2>&1;
    echo \"$nm rc=\$? \$(date +%T) \$(grep -c . $G/$nm.jsonl) updates logged\"; grep -m3 -E 'Traceback|Error' $G/$nm.log | cut -c1-300" < /dev/null &
}
run 0 final_s0 --resume $R/runs/round2/g1v2_s0 --updates 60
run 1 final_s1 --resume $R/runs/round2/g1v2_s1 --updates 60
run 2 early_s0 --config $C --minutes 18 --set run.seed=0
run 3 early_s1 --config $C --minutes 18 --set run.seed=1
wait
echo "GRADSHARE_DONE $(date +%T)"
