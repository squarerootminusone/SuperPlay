#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcol4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Round 4: self_pairs=env with a 2 mm margin on the patched engine (env-sc.sh: m15 + feat/margin-planebox), two seeds
# (GPUs 0-1, selfcol4_arms.txt); GPU 2 records round 3's se_m0 for the overlap count; GPU 3 the engine against MuJoCo C
# (float64, the accepted check's tight reference) without pairs and with env at 2 mm.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc2; ENVF=$CODE/bptt/clariden/env-sc.sh; RUN=$R2/runs/selfcol4; OUT=$R2/out/selfcol; REC=$R2/runs/selfcol_rec
mkdir -p $RUN $OUT $REC
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
ARMS=$(grep -v '^#' $R2/selfcol4_arms.txt)
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && cd \$HP_CODE && export DK_FP64=0 CUDA_VISIBLE_DEVICES=2
  for n in se_m0; do
    timeout 600 python tools/record.py rollout $R2/runs/selfcol3/\$n $REC/\$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/\$n.log 2>&1
    echo \"REC \$n rc=\$? \$(date +%T)\"; rm -f $REC/\$n/model_e[1-9]*.mjb
  done" < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && cd \$HP_CODE && export CUDA_VISIBLE_DEVICES=3
  DK_FP64=1 timeout 700 python tools/p2pcheck.py $OUT/pt_off.json --arm --hand sharpa --table p2p --cyl 1 --per 4 --steps 45 --grad 24 --grad_free --grad_ref_tight --mjnative --tolfloor > $OUT/pt_off.log 2>&1; echo \"p2pcheck off rc=\$? \$(date +%T)\"
  DK_FP64=1 timeout 700 python tools/p2pcheck.py $OUT/pt_env.json --arm --hand sharpa --table p2p --self_pairs env --self_margin 0.002 --cyl 1 --per 4 --steps 45 --grad 24 --grad_free --grad_ref_tight --mjnative --tolfloor > $OUT/pt_env.log 2>&1; echo \"p2pcheck env rc=\$? \$(date +%T)\"
  " < /dev/null 2>&1 | grep -v skybox &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
wait
echo "SELFCOL4_DONE $(date +%T)"
