#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:25:00
#SBATCH --job-name=g1-rollouts
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1: tools/export_g1_pa_clips.py rollout of round-1 runs under the evaluation protocol, one run per GPU
# (RUNS: names under runs/$RUNDIR, default round1; outputs in out/$OUTDIR, default rollouts), from codes/$CODE;
# clips are exported on the login node afterwards.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
O=$R/out/${OUTDIR:-rollouts}; RD=$R/runs/${RUNDIR:-round1}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
g=0
for r in ${RUNS:-g1_s1 g1_tools_s0}; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && python tools/export_g1_pa_clips.py rollout $RD/$r $O/$r ${PER_KIND:+--per_kind $PER_KIND} > $O/$r.log 2>&1;
    echo \"$r rc=\$? \$(date +%T)\"; grep '^ROLLOUT' $O/$r.log | cut -c1-1500; grep -m3 -E 'Traceback|Error' $O/$r.log | cut -c1-300" < /dev/null &
  g=$((g + 1))
done
wait
echo "ROLLOUTS_DONE $(date +%T)"
