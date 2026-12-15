#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --job-name=o-abscheck2
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The options of the Play2Perfect audit (15 Dec) together: tools/abscheck.py with all of them (GPU 0) and with none
# (GPU 1), and 2 min of training with all (GPU 2) and with none (GPU 3), from the code copy code-abs (env-abs.sh).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/abscheck2; mkdir -p $O
T="task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true task.objects=p2p task.invweight=per_world task.cone=pyramidal task.goal_angle_min=0 task.goal_angle_max=180 task.timestep=0.006666666666666667"
ALL="task.finger_action=absolute task.d_arm=0.003 task.arm_servo=p2p task.w_vel_arm=0.03 task.w_vel_hand=0.003 task.quat_sign=continuous task.critic_extra=objvel task.value_grad=0.1"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code-abs/COMMIT)"
run() {  # run GPU NAME command...
  local g=$1 n=$2; shift 2
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env-abs.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE && $* > $O/$n.log 2>&1;
    echo \"$n rc=\$? \$(date +%T)\"; grep '^{\"check\"' $O/$n.log | cut -c1-900; grep -m3 -E 'Traceback|Error' $O/$n.log | cut -c1-300; tail -2 $O/$n.log | grep -v '^{' | cut -c1-300" < /dev/null
}
run 0 check_all python tools/abscheck.py configs/bptt.toml --set $T $ALL &
run 1 check_none python tools/abscheck.py configs/bptt.toml --set $T &
B="learner.num_envs=1024|task.cone=pyramidal|task.goal_angle_min=0|task.goal_angle_max=180|task.objects=p2p|task.invweight=per_world|eval.every=20|run.seed=0"
ARMS="2 smoke_all nm $B|$(echo $ALL | tr ' ' '|') bench 2
3 smoke_none nm $B bench 2"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c \
  "source $R2/env-abs.sh && export DK_FP64=0 && cd \$HP_CODE && ARMS='$ARMS' TASK_OVERRIDE='task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true' PREBUILD_SCENES=none RUN=$O bash $R2/code-abs/timing/nabla_runs.sh" > $O/nabla.out 2>&1 < /dev/null &
wait
grep -v skybox $O/nabla.out | tail -8 | cut -c1-300
for n in smoke_all smoke_none; do echo $n; grep -m1 "critic gradient" $O/$n.log; grep -m3 -E "Traceback|Error" $O/$n.log | cut -c1-300; grep '"eval"' $O/$n.log | tail -2 | cut -c1-200; done
echo "ABSCHECK2_DONE $(date +%T)"
