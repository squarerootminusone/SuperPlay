#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcol2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Hand self-contact pairs: three 20-min trainings on GPUs 0-2 (ARMS, default selfcol2_arms.txt) and on GPU 3 the
# engine against MuJoCo C with and without the pairs (p2pcheck float64, smoke's MuJoCo check on the training config).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/${RUNDIR:-selfcol2}; OUT=$R2/out/selfcol; mkdir -p $RUN $OUT
ARMS_FILE=${ARMS:-$R2/selfcol2_arms.txt}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT) arms=$ARMS_FILE"
ARMS=$(grep -v '^#' $ARMS_FILE)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
if [ "${CHECK:-1}" = 1 ]; then
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && cd \$HP_CODE && export CUDA_VISIBLE_DEVICES=3
  for sp in '' p2p; do t=\${sp:-off}
    DK_FP64=1 timeout 600 python tools/p2pcheck.py $OUT/pc_\$t.json --arm --hand sharpa --table p2p --self_pairs \"\$sp\" --cyl 1 --per 4 --steps 45 --grad 16 --grad_free --mjnative > $OUT/pc_\$t.log 2>&1; echo \"p2pcheck \$t rc=\$? \$(date +%T)\"
    DK_FP64=0 timeout 400 python tools/smoke.py configs/p2p_tools.toml --out $OUT/smoke_\$t --checks mujoco --set task.self_pairs=\$sp > $OUT/smoke_\$t.log 2>&1; echo \"smoke \$t rc=\$? \$(date +%T)\"
  done" < /dev/null 2>&1 | grep -v skybox &
fi
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
wait
echo "SELFCOL2_DONE $(date +%T)"
