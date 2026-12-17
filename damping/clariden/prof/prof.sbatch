#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# Low-level profile of today's default on 1,200 tools (prof/arms.txt): nsys with GPU metrics, nsys of the host side, plain
# timing with and without the engine's CUDA graphs, and Nsight Compute on the largest kernels. HP_TREE fixed at submission.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; RUN=$R3/runs/${OUT:-prof}; mkdir -p $RUN; P=$HP_TREE/damping/clariden/prof
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $HP_TREE/COMMIT)"
( while sleep 5; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem --format=csv,noheader,nounits | tr '\n' ';')"; done ) > $RUN/smi.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "export HP_TREE=$HP_TREE && source $HP_TREE/damping/clariden/env.sh && cd \$HP_CODE && nvidia-smi -q | grep -iE 'Product Name|Driver Version|CUDA Version' | head -3 &&
   CONFIG=configs/p2p_tools.toml ARMS=\"\$(grep -v '^#' $P/${ARMSF:-arms.txt})\" TASK_OVERRIDE=' ' PREBUILD_SCENES=none PROF_START=30 PROF_N=4 NSYS=$P/wrap.sh RUN=$RUN bash $HP_TREE/timing/nabla_runs.sh
   NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys; cd $RUN
   for r in sys host; do [ -s \$r.nsys-rep ] || continue; \$NSYS export --type sqlite --force-overwrite true -o \$r.sqlite \$r.nsys-rep > /dev/null 2>&1 &&
     python $P/analyze.py \$r.sqlite > \${r}_prof.json 2> \${r}_prof.err && echo \"\$r analysed\"; done
   for r in ncu_*.ncu-rep; do [ -s \$r ] || continue; n=\${r%.ncu-rep}; ncu --import \$r --csv --page details > \$n.csv 2>&1; ncu --import \$r --csv --page raw > \${n}_raw.csv 2>&1; echo \"\$n exported\"; done" < /dev/null 2>&1 | grep -v skybox
ls -la $RUN | head -60
echo "PROF_DONE $(date +%T)"
