#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Check before round 6 (absabl_g.txt): the reward of changes against numpy, finger speed commands against their closed
# form, and 2 minutes of training of each arm type with a short recording.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=${CODE:-code-r6}; C=$R2/$CODE; O=$R2/runs/abscheck6; rm -rf $O; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m13.sh && export DK_FP64=0 && cd \$HP_CODE
  python -c 'import handplay; print(\"handplay\", handplay.__path__)'
  CUDA_VISIBLE_DEVICES=0 python tools/changecheck.py configs/p2p_tools.toml --set task.reward=changes > $O/changes.log 2>&1 & A=\$!
  CUDA_VISIBLE_DEVICES=3 python tools/abscheck.py configs/p2p_tools.toml --set task.finger_action=delta task.d_fing=0.04 > $O/fspeed.log 2>&1 & B=\$!
  CONFIG=configs/p2p_tools.toml ARMS='1 t_simple nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|task.reward=changes bench 2
2 t_fspeed nm run.seed=0|learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|task.finger_action=delta|task.d_fing=0.04 bench 2' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $C/timing/nabla_runs.sh
  CUDA_VISIBLE_DEVICES=1 python tools/record.py rollout $O/t_simple $O/rec --envs 64 --seed 1 --pick 0 1 > $O/rec.log 2>&1
  wait \$A \$B" < /dev/null 2>&1 | grep -v skybox
bad=0
grep '^{"check"' $O/changes.log; grep -q '"pass": true' $O/changes.log || { bad=1; tail -5 $O/changes.log; }
grep '^{"check"' $O/fspeed.log | grep -E '"rule"|"rollout"' | cut -c1-1500; grep -q '"check": "rollout", "finite": true' $O/fspeed.log || { bad=1; tail -5 $O/fspeed.log; }
for n in t_simple t_fspeed; do echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-600)"; [ -s $O/$n/DONE ] || bad=1; done
[ -s $O/rec/record.npz ] && echo "record ok $(grep -a RECORD $O/rec.log | cut -c1-400)" || { bad=1; tail -5 $O/rec.log; }
echo "ABSCHECK6_DONE bad=$bad $(date +%T)"; exit $bad
