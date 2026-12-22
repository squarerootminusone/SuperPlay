#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before the reward-variant runs: tools/rewardcheck.py --which variants (sphere12 and sphere6) on NablaEngine m17, and
# tools/rewardvariants.py on the 2 h default recordings (runs/absabl_rec/h2_base_s*).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/varcheck; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/rewardcheck.py configs/p2p_tools.toml --which variants > $O/check12.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/rewardcheck.py configs/p2p_tools.toml --which variants --set task.reward_kp=sphere6 > $O/check6.log 2>&1 &
  python tools/rewardvariants.py $R2/runs/absabl_rec/h2_base_s0 $R2/runs/absabl_rec/h2_base_s1 > $O/variants.jsonl 2> $O/variants.err; wait" < /dev/null 2>&1 | grep -v skybox
bad=0
for f in check12 check6; do grep -a '^{"check"' $O/$f.log || tail -15 $O/$f.log; grep -qa '"pass": true' $O/$f.log || bad=1; done
cat $O/variants.jsonl; tail -5 $O/variants.err; [ -s $O/variants.jsonl ] || bad=1
echo "VARCHECK_DONE bad=$bad $(date +%T)"; exit $bad
