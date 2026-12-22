#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-checkm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:25:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The float64 check against MuJoCo C (one step, contacts, gradients) of the default scene with the hand's contact
# margin (task.hand_margin 1 and 2 mm; GPUs 0, 1) and without (GPU 2), on m15 with the margin fixes (env-m15mg.sh).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc5; ENVF=$CODE/bptt/clariden/env-m15mg.sh; OUT=$R2/out/selfcol
mkdir -p $OUT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
g=0
for hm in 0.001 0.002 0; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export CUDA_VISIBLE_DEVICES=$g DK_FP64=1 && cd \$HP_CODE &&
    timeout 1300 python tools/p2pcheck.py $OUT/pm_$hm.json --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --hand_margin $hm --cyl 1 --per 4 --steps 45 --invweight per_world_mass --grad 24 --grad_free --grad_ref_tight --mjnative --tolfloor > $OUT/pm_$hm.log 2>&1; echo \"p2pcheck $hm rc=\$? \$(date +%T)\"" < /dev/null 2>&1 | grep -v skybox &
  g=$((g+1))
done
wait
echo "CHECKM_DONE $(date +%T)"
