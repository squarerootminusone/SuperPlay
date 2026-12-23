#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --partition=normal --time=00:25:00 --job-name=throw-base
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-cap28/logs/%x-%j.out
# Zero-engine-change ball throw/catch baseline benchmark on NablaEngine m28 (DK_SPEC_PRED=0, all on /capstor):
# runs 8 float32 configs (4 parallel per wave across 4 GH200 GPUs) + 2 float64 parity/gradcheck configs.
set -uo pipefail
R2=/capstor/scratch/cscs/paulmist/p2p-cap28
CODE=$R2/code-r92
ENVF=$CODE/bptt/clariden/env-cap28.sh
BENCH=$R2/runs/throw_baseline/throw_baseline_bench.py
O=$R2/runs/throw_baseline/job-$SLURM_JOB_ID
mkdir -p "$O"
UE="uenv --repo /capstor/scratch/cscs/paulmist/ne-implicit/.uenv run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T)"

srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && cd \$HP_CODE
  echo \"uenv ready \$(date +%T)\"
  CUDA_VISIBLE_DEVICES=0 DK_FP64=0 python -c 'import jax, mujoco, nablaengine; print(\"imports ready\", jax.devices(), flush=True)'

  echo \"=== WAVE 1 \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 DK_FP64=0 python $BENCH --name pyr_imp10_hard_6p67 --cone pyramidal --impratio 10 --timestep 0.006666666666666667 --obj_solimp '' --obj_solref '' --obj_solmix 0 --clamp_kv 1 --out $O/pyr_imp10_hard_6p67.json > $O/pyr_imp10_hard_6p67.log 2>&1; echo \"done pyr_imp10_hard_6p67 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 DK_FP64=0 python $BENCH --name ell_imp5_on2_6p67   --cone elliptic  --impratio 5  --timestep 0.006666666666666667 --obj_solimp 0,0.97,0.002,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on2_6p67.json   > $O/ell_imp5_on2_6p67.log 2>&1; echo \"done ell_imp5_on2_6p67 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=2 DK_FP64=0 python $BENCH --name ell_imp5_on2_3p33   --cone elliptic  --impratio 5  --timestep 0.0033333333333333335 --obj_solimp 0,0.97,0.002,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on2_3p33.json   > $O/ell_imp5_on2_3p33.log 2>&1; echo \"done ell_imp5_on2_3p33 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=3 DK_FP64=0 python $BENCH --name ell_imp5_on2_2p50   --cone elliptic  --impratio 5  --timestep 0.0025               --obj_solimp 0,0.97,0.002,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on2_2p50.json   > $O/ell_imp5_on2_2p50.log 2>&1; echo \"done ell_imp5_on2_2p50 rc=\$? \$(date +%T)\") &
  wait

  echo \"=== WAVE 2 \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 DK_FP64=0 python $BENCH --name ell_imp5_on3_3p33   --cone elliptic  --impratio 5  --timestep 0.0033333333333333335 --obj_solimp 0,0.97,0.003,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on3_3p33.json   > $O/ell_imp5_on3_3p33.log 2>&1; echo \"done ell_imp5_on3_3p33 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 DK_FP64=0 python $BENCH --name ell_imp5_on3_2p50   --cone elliptic  --impratio 5  --timestep 0.0025               --obj_solimp 0,0.97,0.003,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on3_2p50.json   > $O/ell_imp5_on3_2p50.log 2>&1; echo \"done ell_imp5_on3_2p50 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=2 DK_FP64=0 python $BENCH --name ell_imp5_on2_2p00   --cone elliptic  --impratio 5  --timestep 0.002                --obj_solimp 0,0.97,0.002,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on2_2p00.json   > $O/ell_imp5_on2_2p00.log 2>&1; echo \"done ell_imp5_on2_2p00 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=3 DK_FP64=0 python $BENCH --name ell_imp5_on3_2p00   --cone elliptic  --impratio 5  --timestep 0.002                --obj_solimp 0,0.97,0.003,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --out $O/ell_imp5_on3_2p00.json   > $O/ell_imp5_on3_2p00.log 2>&1; echo \"done ell_imp5_on3_2p00 rc=\$? \$(date +%T)\") &
  wait

  echo \"=== WAVE 3 (f64) \$(date +%T) ===\"
  (CUDA_VISIBLE_DEVICES=0 DK_FP64=1 python $BENCH --name f64_ell_imp5_on2_3p33 --cone elliptic --impratio 5 --timestep 0.0033333333333333335 --obj_solimp 0,0.97,0.002,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --scan_B 256 --skip_speed --out $O/f64_ell_imp5_on2_3p33.json > $O/f64_ell_imp5_on2_3p33.log 2>&1; echo \"done f64_3p33 rc=\$? \$(date +%T)\") &
  sleep 2
  (CUDA_VISIBLE_DEVICES=1 DK_FP64=1 python $BENCH --name f64_ell_imp5_on3_2p50 --cone elliptic --impratio 5 --timestep 0.0025               --obj_solimp 0,0.97,0.003,0.5,2 --obj_solref 0.02,1 --obj_solmix 10000 --clamp_kv 1 --scan_B 256 --skip_speed --out $O/f64_ell_imp5_on3_2p50.json > $O/f64_ell_imp5_on3_2p50.log 2>&1; echo \"done f64_2p50 rc=\$? \$(date +%T)\") &
  wait" < /dev/null 2>&1 | grep --line-buffered -v skybox

echo "=== SUMMARY ==="
for f in $O/*.log; do echo "--- $(basename $f) ---"; cat "$f"; done
echo "THROW_BASE_DONE $(date +%T)"
