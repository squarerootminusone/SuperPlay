#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Bench page clips of a finished run (RUN, a run directory under R2/runs) as the 10 h tabs pick them: its final policy
# on the evaluator's 256 starts (seed 1, runs/clips_rec/NAME), then the first 4 starts of each tool type, first 20 s
# (runs/clips/NAME/type), exported for the replay viewer.
set -uo pipefail
# NAME and RUN may be space-separated lists (one GPU each, in parallel); ENVSH: the engine (env-m17.sh).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; NAMES=(${NAME:?}); RUNS=(${RUN:?})
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for i in "${!NAMES[@]}"; do N=${NAMES[$i]}; REC=$R2/runs/clips_rec/$N; OUT=$R2/runs/clips/$N/type; mkdir -p $REC $OUT
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/${ENVSH:-env-m17.sh} && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE &&
  CUDA_VISIBLE_DEVICES=$i python tools/record.py rollout $R2/runs/${RUNS[$i]} $REC --envs 256 --seed 1 --steps 1000 --pick \$(seq -s ' ' 0 255) 2>&1 | tail -3 &&
  python tools/epmodels.py $REC 256 && python tools/subtype.py $REC $OUT 1000 &&
  python tools/record.py export $OUT | tail -2 && rm -f $REC/model_e*.mjb &&
  python -c \"import mujoco,glob; m=mujoco.MjModel.from_binary_path('$OUT/model_e0.mjb'); print('REC $N model timestep ms', round(m.opt.timestep*1e3,3))\"" < /dev/null 2>&1 | grep -v skybox &
done; wait
echo "CLIPSRUN_DONE $(date +%T)"
