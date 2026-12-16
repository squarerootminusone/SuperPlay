#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# perf2_nm.txt on the collision-speed engine: nsys of the tools setup (three handle variants) and ncu of k_adjoint,
# then the nsys stage breakdowns and the ncu source pages.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
E=$R2/engines/ne-50112deac5be
RUN=$R2/runs/perf2; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code/COMMIT) engine=$(head -1 $E/ENGINE_COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $R2/code/timing/nabla_runs.sh $R2/code/bptt/clariden/perf2_nm.txt $SNAP/
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
source $R2/env.sh && export DK_FP64=0 HP_ENGINE=$E PYTHONPATH=$E/src:\$HP_CODE DK_CACHE_DIR=$R2/cache/dk-50112deac5be
cd \$HP_CODE
ARMS=\"\$(grep -v '^#' $SNAP/perf2_nm.txt)\" TASK_OVERRIDE='task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true' PREBUILD_SCENES=none RUN=$RUN NSYS=$NSYS bash $SNAP/nabla_runs.sh
for n in p_cyl p_cyld p_cap; do
  [ -f $RUN/\$n.nsys-rep ] || continue
  $NSYS export --type sqlite -o $RUN/\$n.sqlite --force-overwrite true $RUN/\$n.nsys-rep > /dev/null 2>&1
  python $R2/code/timing/nsys_breakdown.py $RUN/\$n.sqlite --json $RUN/\${n}_nsys.json --top 25 > $RUN/\${n}_nsys.txt; echo \"breakdown \$n rc=\$?\"
done
for n in cyl cap; do
  K=$RUN/src_\$n; [ -f $RUN/ncu_\$n.ncu-rep ] || continue
  ncu --import $RUN/ncu_\$n.ncu-rep --page source --csv --print-source cuda,sass --resolve-source-file \$(ls \$K/build_*/*.cu 2>/dev/null | head -1) > $RUN/ncu_\${n}_src.csv 2> $RUN/ncu_\${n}_src.err
  ncu --import $RUN/ncu_\$n.ncu-rep --page source --csv --print-source cuda --source-folders \$(ls -d \$K/build_* | tr '\n' ',' | sed 's/,\$//') > $RUN/ncu_\${n}_srcf.csv 2>> $RUN/ncu_\${n}_src.err
  ncu --import $RUN/ncu_\$n.ncu-rep --page details > $RUN/ncu_\${n}_details.txt 2>&1
  echo \"ncu export \$n \$(wc -l < $RUN/ncu_\${n}_src.csv) \$(wc -l < $RUN/ncu_\${n}_srcf.csv)\"
done
" < /dev/null
echo PERF2_DONE $(date +%T)
