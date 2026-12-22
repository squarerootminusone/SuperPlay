#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcolf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:00:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Final self-contact validation: one training per GPU (ARMS file, nabla_runs.sh lines), then each arm's final policy
# recorded on 20 evaluation starts on its GPU (runs/selfcolf_rec/NAME) for the overlap count (tools/selfgeom.py).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc3; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/${RUNDIR:-selfcolf}; REC=$R2/runs/${RUNDIR:-selfcolf}_rec
mkdir -p $RUN $REC
ARMS_FILE=${ARMS:-$R2/selfcolf_arms.txt}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT) arms=$ARMS_FILE"
ARMS=$(grep -v '^#' $ARMS_FILE)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "TRAIN_DONE $(date +%T)"
for line in $(grep -v '^#' $ARMS_FILE | awk '{print $1 ":" $2}'); do
  g=${line%%:*}; n=${line##*:}
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
    source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    timeout 400 python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e[1-9]*.mjb" < /dev/null 2>&1 | grep -v skybox &
done
wait
echo "SELFCOLF_DONE $(date +%T)"
