#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcoly
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:15:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Final validation of the default config with a 1/250 s physics step: three 60-min trainings (GPUs 0-2), each
# final policy recorded on 20 evaluation starts; GPU 3 runs the float64 check against MuJoCo C (no tight reference).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc5; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcoly; REC=$R2/runs/selfcoly_rec; OUT=$R2/out/selfcol
mkdir -p $REC $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
ARMS=$(grep -v '^#' $CODE/bptt/clariden/selfcoly_arms.txt)
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export CUDA_VISIBLE_DEVICES=3 DK_FP64=1 && cd \$HP_CODE &&
  timeout 2400 python tools/p2pcheck.py $OUT/py_2.json --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --hand_pad 0.002 --timestep 0.004 --cyl 1 --per 4 --steps 45 --invweight per_world_mass --grad 24 --grad_free --mjnative --tolfloor > $OUT/py_2.log 2>&1; echo \"p2pcheck rc=\$? \$(date +%T)\"" < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "TRAIN_DONE $(date +%T)"
g=0
for n in y_s0 y_s1 y_s2; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    timeout 300 python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e[1-9]*.mjb" < /dev/null 2>&1 | grep -v skybox &
  g=$((g+1))
done
wait
echo "SELFCOLY_DONE $(date +%T)"
