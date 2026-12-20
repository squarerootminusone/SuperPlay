#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:30:00
#SBATCH --job-name=g1-gradkv
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1: the engine's gradient on scripted two-hand squeeze states (tools/g1envcheck.py, float64,
# 16 states x 4 directions) in the adjoint's exact mode (clamp_kv=1, GPU 0) and its default surrogate (clamp_kv=0,
# GPU 1), with the servos at their force limit per state. From codes/$CODE.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
O=$R/runs/${RUNDIR:-gradkv}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for x in "0 kv1 1" "1 kv0 0"; do
  set -- $x
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=1 CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && python tools/g1envcheck.py configs/g1_play.toml $O/$2.json --reach $R/dev/out/reach_main.npz --per_kind 2 --grad 16 --clamp_kv $3 > $O/$2.log 2>&1;
    echo \"$2 rc=\$? \$(date +%T)\"; grep '^{\"check\": \"grad\"' $O/$2.log | cut -c1-4000; grep -m3 -E 'Traceback|Error' $O/$2.log | cut -c1-300" < /dev/null &
done
wait
echo "GRADKV_DONE $(date +%T)"
