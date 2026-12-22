#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Do Play2Perfect's rewards cause the stalls? The checks of task.reward=p2p in both progress modes, then p2pstall.txt (68 min
# per arm), each final policy recorded on the 256 evaluation starts and scored by tools/p2pstall.py and tools/stat56.py.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=${CODE:?}; C=$R2/$CODE; RUN=$R2/runs/p2pstall; REC=$RUN/rec; mkdir -p $REC
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m15.sh && export DK_FP64=0 && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/rewardcheck.py configs/p2p_tools.toml --which p2p > $RUN/check_p2p.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/rewardcheck.py configs/p2p_tools.toml --which p2pstep > $RUN/check_p2pstep.log 2>&1 &
  wait" < /dev/null 2>&1 | grep -v skybox
for w in p2p p2pstep; do grep -a '^{"check"' $RUN/check_$w.log; grep -qa '"pass": true' $RUN/check_$w.log || { echo "CHECK FAILED $w"; tail -8 $RUN/check_$w.log; exit 1; }; done
ARMS=$(grep -v '^#' $C/bptt/clariden/p2pstall.txt | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m15.sh && export DK_FP64=0 && cd \$HP_CODE &&
  CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
echo "TRAIN_DONE $(date +%T)"
for line in $(grep -v '^#' $C/bptt/clariden/p2pstall.txt | awk '{print $1 ":" $2}'); do
  g=${line%%:*}; n=${line##*:}
  [ -e $RUN/$n/DONE ] || { echo "$n not done"; continue; }
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
    source $C/bptt/clariden/env-m15.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=$g && cd \$HP_CODE &&
    python tools/record.py rollout $RUN/$n $REC/$n --envs 256 --seed 1 --pick \$(seq -s ' ' 0 255) > $REC/$n.log 2>&1;
    echo \"REC $n rc=\$? \$(date +%T)\"; rm -f $REC/$n/model_e*.mjb" < /dev/null 2>&1 | grep -v skybox &
done
wait
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m15.sh && cd \$HP_CODE && D=\$(ls -d $REC/*/ | xargs -n1 basename) &&
  python tools/p2pstall.py \$(ls -d $REC/*/) > $RUN/p2pstall.jsonl && python tools/stat56.py $REC \$D > $RUN/stat56.txt 2>&1" < /dev/null 2>&1 | grep -v skybox
cat $RUN/p2pstall.jsonl $RUN/stat56.txt
echo "ALL_DONE $(date +%T)"
