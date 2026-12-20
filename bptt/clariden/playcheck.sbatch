#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# task.play_timestep check (20 Dec), one GPU each: (0) 5 min training on configs/p2p_tools.toml (plays at 3.33 ms) with
# the evaluation inside training every 200 updates; on the 60 min policy kinkfix/kf2_base_s0 at the 3.33 ms play step:
# (1) tools/rattle.py, (2) a 16-world recording, (3) the chain protocol through tools/evalrun.py at 3.33 and 6.67 ms.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m17.sh
O=$R2/runs/playcheck; P=$R2/runs/kinkfix/kf2_base_s0; PS=task.play_timestep=0.0033333333333333335; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
SNAP=$O/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $SNAP/
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
C='run.updates=1000000|eval.every=200|run.ckpt_every=2000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|run.seed=0'
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='0 pc_train nm $C bench 5' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $SNAP/nabla_runs.sh" < /dev/null > $O/train.out 2>&1 &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  CUDA_VISIBLE_DEVICES=1 python tools/rattle.py $P $O play3 --repeat 2 --set $PS > $O/rattle.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 python tools/record.py rollout $P $O/rec --envs 16 --seed 1 --pick \$(seq -s ' ' 0 15) --set $PS > $O/rec.log 2>&1 &
  (CUDA_VISIBLE_DEVICES=3 python tools/evalrun.py $P --protocol configs/eval_p2pchain_2cm.toml --set $PS --suffix play3 > $O/eval3.log 2>&1
   CUDA_VISIBLE_DEVICES=3 python tools/evalrun.py $P --protocol configs/eval_p2pchain_2cm.toml --suffix play0 > $O/eval0.log 2>&1) &
  wait
  python -c \"import mujoco,glob; f=sorted(glob.glob('$O/rec/*.mjb')); print('REC', len(f), 'models; timestep ms', sorted({round(mujoco.MjModel.from_binary_path(x).opt.timestep*1e3,3) for x in f}))\"" < /dev/null 2>&1 | grep -v skybox
wait
echo "== rattle"; grep -a RATTLE $O/rattle.log | cut -c1-600 || tail -5 $O/rattle.log
echo "== eval"; for s in play3 play0; do grep -a -i 'goals\|error' $O/eval${s#play}.log | tail -2 | cut -c1-400; done
echo "== rec"; tail -3 $O/rec.log | cut -c1-300
echo "== train"; grep -a -i 'evaluation inside\|"eval"\|error\|Traceback' $O/pc_train.log $O/train.out 2>/dev/null | tail -6 | cut -c1-400
echo "PLAYCHECK_DONE $(date +%T)"
