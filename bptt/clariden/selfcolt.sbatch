#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcolt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:40:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Shorter physics steps (task.timestep): four 20-min trainings (GPUs 0-3, selfcolt_arms.txt), each final policy
# recorded on 20 evaluation starts, then the float64 check against MuJoCo C with 1 mm padding.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc5; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcolt; REC=$R2/runs/selfcolt_rec; OUT=$R2/out/selfcol
mkdir -p $REC $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
ARMS=$(grep -v '^#' $CODE/bptt/clariden/selfcolt_arms.txt)
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "TRAIN_DONE $(date +%T)"
g=0
for n in t150 t200 t250 t300; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    timeout 300 python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e[1-9]*.mjb" < /dev/null 2>&1 | grep -v skybox &
  g=$((g+1))
done
wait
echo "SELFCOLT_DONE $(date +%T)"
