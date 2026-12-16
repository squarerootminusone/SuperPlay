#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Stiffer object contacts (solimp dmax 0.99, solref 0.0134 s): the final 10 h tools policy (both10h tools_10h_s0)
# replayed with the model's contacts (GPU 0) and the stiff ones (GPU 1), recorded for the penetration check
# (tools/record.py, as replay.sbatch); and a 5-minute training smoke of the chained-goal tools setup with the stiff
# contacts (GPU 2, timing/nabla_runs.sh line in contactcheck_nm.txt). Outputs R2/runs/contactcheck.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
O=$R2/runs/contactcheck; mkdir -p $O
source $R2/env.sh > /dev/null 2>&1
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code/COMMIT) engine=$(head -1 $HP_ENGINE/ENGINE_COMMIT)"
uv() {  # uv GPU COMMANDS: in the NablaMimic environment
  local g=$1; shift
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE && $*" < /dev/null
}
RUN=$R2/runs/both10h/tools_10h_s0
STIFF="task.obj_solimp=0.9,0.99,0.001,0.5,2 task.obj_solref=0.0134,1"
uv 0 "python tools/record.py rollout $RUN $O/soft --episodes 3 --fail 3 --envs 256 --seed 1 > $O/soft.log 2>&1;
      python tools/record.py export $O/soft >> $O/soft.log 2>&1; echo \"REC soft rc=\$? \$(grep -a EXPORT_OK $O/soft.log)\"" > $O/rec0.out 2>&1 &
A=$!
uv 1 "python tools/record.py rollout $RUN $O/stiff --episodes 3 --fail 3 --envs 256 --seed 1 --set $STIFF > $O/stiff.log 2>&1;
      python tools/record.py export $O/stiff >> $O/stiff.log 2>&1; echo \"REC stiff rc=\$? \$(grep -a EXPORT_OK $O/stiff.log)\"" > $O/rec1.out 2>&1 &
B=$!
ARMS="$(cat $R2/code/bptt/clariden/contactcheck_nm.txt)" srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c \
  "source $R2/env.sh && export DK_FP64=0 && cd \$HP_CODE && TASK_OVERRIDE='task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true' PREBUILD_SCENES=none RUN=$O bash $R2/code/timing/nabla_runs.sh" \
  > $O/nabla.out 2>&1 &
C=$!
wait $A $B $C
cat $O/rec0.out $O/rec1.out $O/nabla.out
grep -a -A6 Traceback $O/*.log 2>/dev/null | head -30 | cut -c1-250
echo "CHECK_DONE $(date +%T)"
