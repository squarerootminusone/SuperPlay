#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Check before round 7 (absabl_h.txt): the delays and the object noise against numpy, the 2 h default of 16 Dec (trained
# without them) with and without them, and 2 minutes of training of both arm types with a short recording.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=${CODE:-code-r7}; C=$R2/$CODE; O=$R2/runs/abscheck7; rm -rf $O; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
D="task.delay_act=2 task.delay_obs=2 task.delay_obj=9 task.noise_obj_pos=0.01 task.noise_obj_rot=5"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m13.sh && export DK_FP64=0 && cd \$HP_CODE
  python -c 'import handplay; print(\"handplay\", handplay.__path__)'
  CUDA_VISIBLE_DEVICES=0 python tools/delaycheck.py configs/p2p_tools.toml --set $D > $O/delay.log 2>&1 & A=\$!
  CUDA_VISIBLE_DEVICES=1 python tools/record.py rollout $R2/runs/absabl/default_s0 $O/clean_late --envs 256 --seed 1 --set $D --pick 0 1 > $O/clean_late.log 2>&1 & B=\$!
  CONFIG=configs/p2p_tools.toml ARMS='2 t_late nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|${D// /|} bench 2
3 t_late_lstm nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|${D// /|}|task.memory=1024 bench 2' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $C/timing/nabla_runs.sh
  CUDA_VISIBLE_DEVICES=3 python tools/record.py rollout $O/t_late_lstm $O/rec --envs 64 --seed 1 --pick 0 1 > $O/rec.log 2>&1
  wait \$A \$B" < /dev/null 2>&1 | grep -v skybox
bad=0
grep '^{"check"' $O/delay.log; grep -q '"check": "delay", "pass": true' $O/delay.log || { bad=1; tail -5 $O/delay.log; }
for n in t_late t_late_lstm; do echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(grep -a 'replay:' $O/$n.log) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-500)"; [ -s $O/$n/DONE ] || bad=1; done
[ -s $O/rec/record.npz ] && echo "record ok $(grep -a RECORD $O/rec.log | cut -c1-400)" || { bad=1; tail -5 $O/rec.log; }
echo "clean policy with delays and noise: $(grep -ao '"goals_mean": [0-9.]*' $O/clean_late.log)"
echo "ABSCHECK7_DONE bad=$bad $(date +%T)"; exit $bad
