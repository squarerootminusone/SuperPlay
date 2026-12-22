#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcolh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Convex-hull self pairs: three 20-min trainings (GPUs 0-2, selfcolh_arms.txt) and the float64 check against MuJoCo C
# (one step, contacts, gradients; GPU 3), then each training's final policy recorded on 20 evaluation starts.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc5; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcolh; REC=$R2/runs/selfcolh_rec; OUT=$R2/out/selfcol
mkdir -p $REC $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
ARMS=$(grep -v '^#' $CODE/bptt/clariden/selfcolh_arms.txt)
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export CUDA_VISIBLE_DEVICES=3 DK_FP64=1 && cd \$HP_CODE &&
  timeout 1000 python tools/p2pcheck.py $OUT/ph_env.json --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --cyl 1 --per 4 --steps 45 --invweight per_world_mass --grad 24 --grad_free --grad_ref_tight --mjnative --tolfloor > $OUT/ph_env.log 2>&1; echo \"p2pcheck rc=\$? \$(date +%T)\"" < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "TRAIN_DONE $(date +%T)"
g=0
for n in h_s0 h_s1 h_clear; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    timeout 300 python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e[1-9]*.mjb" < /dev/null 2>&1 | grep -v skybox &
  g=$((g+1))
done
wait
echo "SELFCOLH_DONE $(date +%T)"
