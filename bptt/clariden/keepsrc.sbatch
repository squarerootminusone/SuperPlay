#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Rebuild the ncuprof engine library (same model, -lineinfo) in a fresh cache, keeping its CUDA units (keepsrc/
# sitecustomize.py), so that ncu's per-line stalls can be read against the source; then export both reports' source
# pages with those units as --source-folders.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/ncuprof; K=$O/src; mkdir -p $K
B='learner.num_envs=1024|learner.actor.hidden=[1024,1024,512,512]|learner.critic.hidden=[1024,1024,512,512]|task.goal_angle_min=0|task.goal_angle_max=180|task.invweight=per_world|task.cone=pyramidal|task.objects=p2p|run.seed=0'
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
source $R2/env.sh && export DK_FP64=0 DK_NVCC_EXTRA=-lineinfo DK_CACHE_DIR=$O/cache KEEP_SRC=$K PYTHONPATH=$R2/code/bptt/clariden/keepsrc:\$PYTHONPATH CUDA_VISIBLE_DEVICES=0
cd \$HP_CODE
sed -n 1,40p $R2/code/timing/nabla_runs.sh > /dev/null
ARMS='0 keepsrc nm $B plain 2' TASK_OVERRIDE='task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true' PREBUILD_SCENES=none RUN=$O/keep bash $R2/code/timing/nabla_runs.sh
ls $K
for k in adj pre; do ncu --import $O/ncu_\$k.ncu-rep --page source --csv --print-source cuda --source-folders \$(ls -d $K/build_* | tr '\n' ',' | sed 's/,\$//') > $O/ncu_\${k}_src.csv 2> $O/ncu_\${k}_src.err; echo \"export \$k rc=\$? \$(wc -l < $O/ncu_\${k}_src.csv)\"; done
ncu --import $O/ncu_adj.ncu-rep --page details > $O/ncu_adj_details.txt 2>&1; ncu --import $O/ncu_pre.ncu-rep --page details > $O/ncu_pre_details.txt 2>&1
" < /dev/null
echo KEEPSRC_DONE
