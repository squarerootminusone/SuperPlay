#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Simulation vs learning time at windows 32 and 64 on the 19 Dec default (1,024 worlds, finger effort cost off as in the
# window round): nsys with stage timers over updates PS..PS+3 (late enough that the policy grasps), then winsplit.py.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; RUN=$R2/runs/winprof; mkdir -p $RUN
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
P='learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|task.w_grip=0|run.seed=0'
A="0 prof_w32 nm $P|learner.window.horizon=32 nsys 15
1 prof_w64 nm $P|learner.window.horizon=64 nsys 15"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE &&
  CONFIG=configs/p2p_tools.toml ARMS='$A' TASK_OVERRIDE=' ' PREBUILD_SCENES=none PROF_START=${PS:-1500} PROF_N=4 NSYS=$NSYS RUN=$RUN bash $C/timing/nabla_runs.sh
  cd $RUN && for n in prof_w32 prof_w64; do $NSYS export --type sqlite --force-overwrite true -o \$n.sqlite \$n.nsys-rep > /dev/null 2>&1 &&
    python $C/bptt/clariden/util/winsplit.py \$n.sqlite 4 > \$n.split.json; echo \"== \$n\"; cat \$n.split.json; done" < /dev/null 2>&1 | grep -v skybox
echo "WINPROF_DONE $(date +%T)"
