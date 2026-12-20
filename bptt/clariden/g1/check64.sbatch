#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:30:00
#SBATCH --job-name=g1-check64
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1: tools/g1envcheck.py in float64 (engine against MuJoCo C on scripted two-hand grasps, gradient
# against central differences) on GPU 0, and again in float32 on GPU 1 (with the worst records listed), from codes/$CODE.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
O=$R/runs/${RUNDIR:-check64}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for x in "0 check64 1 8" "1 check32 0 0"; do
  set -- $x
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=$3 CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && python tools/g1envcheck.py configs/g1_play.toml $O/$2.json --reach $R/dev/out/reach_main.npz --per_kind 2 --grad $4 > $O/$2.log 2>&1;
    echo \"$2 rc=\$? \$(date +%T)\"; grep '^{\"check\"' $O/$2.log | cut -c1-3000; grep -m3 -E 'Traceback|Error' $O/$2.log | cut -c1-300" < /dev/null &
done
wait
echo "CHECK64_DONE $(date +%T)"
