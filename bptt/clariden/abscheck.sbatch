#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --job-name=o-abscheck
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# task.finger_action: tools/abscheck.py for delta and absolute (GPUs 0, 1) and 2 min of training each (GPUs 2, 3),
# from the code copy code-abs (env-abs.sh), which leaves code/ as the other jobs use it.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/abscheck; mkdir -p $O
T="task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true task.objects=p2p task.invweight=per_world task.cone=pyramidal task.goal_angle_min=0 task.goal_angle_max=180 task.timestep=0.006666666666666667"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code-abs/COMMIT)"
run() {  # run GPU NAME command...
  local g=$1 n=$2; shift 2
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env-abs.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE && $* > $O/$n.log 2>&1;
    echo \"$n rc=\$? \$(date +%T)\"; grep '^{\"check\"' $O/$n.log | cut -c1-1500" < /dev/null
}
run 0 check_delta python tools/abscheck.py configs/bptt.toml --set $T task.finger_action=delta &
run 1 check_abs python tools/abscheck.py configs/bptt.toml --set $T task.finger_action=absolute &
ARMS="2 smoke_abs nm learner.num_envs=1024|task.cone=pyramidal|task.goal_angle_min=0|task.goal_angle_max=180|task.objects=p2p|task.invweight=per_world|task.finger_action=absolute|eval.every=20|run.seed=0 bench 2"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c \
  "source $R2/env-abs.sh && export DK_FP64=0 && cd \$HP_CODE && ARMS='$ARMS' TASK_OVERRIDE='task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true' PREBUILD_SCENES=none RUN=$O bash $R2/code-abs/timing/nabla_runs.sh" > $O/nabla.out 2>&1 < /dev/null &
wait
tail -5 $O/nabla.out | cut -c1-300
tail -2 $O/smoke_abs/log.jsonl 2>/dev/null | cut -c1-600
echo "ABSCHECK_DONE $(date +%T)"
