#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcol3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Round 3: two 20-min trainings (GPUs 0-1, selfcol3_arms.txt); GPU 2 records round 2's final policies (20 episodes
# each) for the overlap count; GPU 3 the engine against MuJoCo C (float64, with the accepted check's tight reference)
# for no pairs and for self_pairs=env with a 2 mm margin.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc2; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcol3; OUT=$R2/out/selfcol; REC=$R2/runs/selfcol_rec
mkdir -p $RUN $OUT $REC
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
ARMS=$(grep -v '^#' $R2/selfcol3_arms.txt)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && cd \$HP_CODE && export DK_FP64=0 CUDA_VISIBLE_DEVICES=2
  for n in sp_off sp_p2p sp_p2p_s1; do
    timeout 600 python tools/record.py rollout $R2/runs/selfcol2/\$n $REC/\$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/\$n.log 2>&1
    echo \"REC \$n rc=\$? \$(date +%T)\"; rm -f $REC/\$n/model_e[1-9]*.mjb
  done" < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && cd \$HP_CODE && export CUDA_VISIBLE_DEVICES=3
  for v in off:: env:0.002; do t=\${v%%:*}; mg=\${v#*:}; sp=\${t/off/}
    DK_FP64=1 timeout 700 python tools/p2pcheck.py $OUT/pt_\$t.json --arm --hand sharpa --table p2p --self_pairs \"\$sp\" \${mg:+--self_margin \$mg} --cyl 1 --per 4 --steps 45 --grad 24 --grad_free --grad_ref_tight --mjnative --tolfloor > $OUT/pt_\$t.log 2>&1; echo \"p2pcheck \$t rc=\$? \$(date +%T)\"
  done" < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
wait
echo "SELFCOL3_DONE $(date +%T)"
