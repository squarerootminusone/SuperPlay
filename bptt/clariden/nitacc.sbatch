#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Newton iterations per substep, engine (float32, NablaEngine main 020ed1a) against MuJoCo C (tools/nitprobe.py):
# accuracy of engine caps 10/8/6 against MuJoCo C run to its tolerance (100 iterations); outputs in perf2e/runs/nitacc
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; E=$R2/engines/ne-020ed1a; OUT=$R2/perf2e/runs/nitacc; mkdir -p $OUT
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) engine=$(head -1 $E/ENGINE_COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
source $R2/env.sh && export DK_FP64=0 PYTHONPATH=$E/src:\$HP_CODE DK_CACHE_DIR=$R2/cache/dk-020ed1a-nit && cd \$HP_CODE
CUDA_VISIBLE_DEVICES=0 python tools/nitprobe.py $OUT/capsule.json --capsule --mj_iters 100 --acc 10,8,6 > $OUT/capsule.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python tools/nitprobe.py $OUT/cube.json --cube --mj_iters 100 --acc 10,8,6 > $OUT/cube.log 2>&1 &
wait
for f in capsule cube; do tail -8 $OUT/\$f.log; done
" < /dev/null
echo NITACC_DONE $(date +%T)
