#!/bin/bash
#SBATCH --account=ab037
#SBATCH --job-name=p2p-selfcolr
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:15:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Records the final job's (selfcolf, cut at the 1 h limit) last checkpoints on 20 evaluation starts, one per GPU.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
CODE=$R2/code-sc3; ENVF=$CODE/bptt/clariden/env-m15.sh; RUN=$R2/runs/selfcolf; REC=$R2/runs/selfcolf_rec; mkdir -p $REC
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
g=0
for n in f_off f_env f_enc f_enc_s1; do
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
    source $ENVF && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    timeout 600 python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 19) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e[1-9]*.mjb" < /dev/null 2>&1 | grep -v skybox &
  g=$((g+1))
done
wait
echo "SELFCOLR_DONE $(date +%T)"
