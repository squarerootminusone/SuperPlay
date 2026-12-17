#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --job-name=o-prof17
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Nsight Systems (updates 60-63) of ARMS_FILE's arms on code copy CODE with ENVF, CONFIG; then the stage breakdown of
# each report (timing/nsys_breakdown.py from the timing worktree, uploaded to $R2/perf2e/scripts). Output runs/prof17.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:-code-n2}; RUN=$R2/runs/prof17; mkdir -p $RUN
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $ARMS_FILE $SNAP/
ARMS="$(cat $ARMS_FILE)" srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $R2/$ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=${CONFIG:-configs/p2p_tools.toml} TASK_OVERRIDE='task.arm=iiwa14' \
  PREBUILD_SCENES=none PROF_START=60 PROF_N=4 RUN=$RUN NSYS=$NSYS bash $SNAP/nabla_runs.sh
  cd $RUN && for r in *.nsys-rep; do n=\${r%.nsys-rep}; $NSYS export --type sqlite --force-overwrite true -o \$n.sqlite \$r >/dev/null 2>&1 &&
    python3 $R2/perf2e/scripts/nsys_breakdown_t.py \$n.sqlite --json \${n}_nsys.json --top 12 > \${n}_nsys.txt 2>&1 && echo \$n analysed; done" < /dev/null
echo "PROF17_DONE $(date +%T)"; tail -30 $RUN/default_m17_nsys.txt
