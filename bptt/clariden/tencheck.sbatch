#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before the 10 h runs (ten_a.txt, ten_b.txt): tools/rewardcheck.py for the three options on NablaEngine m15, and one minute
# of training of each of the four setups with the arms' own switches.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=${CODE:?}; C=$R2/$CODE; O=$R2/runs/tencheck; rm -rf $O; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
ARMS=$(grep -v '^#' $C/bptt/clariden/ten_a.txt | sed -e 's/ t10_/ c_/' -e 's/ bench 600/ bench 1/')
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m15.sh && export DK_FP64=0 && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  g=1; for w in p2p curve friction; do CUDA_VISIBLE_DEVICES=\$g XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/rewardcheck.py configs/p2p_tools.toml --which \$w > $O/check_\$w.log 2>&1 & g=\$((g+1)); done
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/armcheck.py configs/p2p_tools.toml > $O/check_arm.log 2>&1 &
  CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $C/timing/nabla_runs.sh; wait" < /dev/null 2>&1 | grep -v skybox
bad=0
for w in arm p2p curve friction; do grep -a '^{"check"' $O/check_$w.log; grep -qa '"pass": true' $O/check_$w.log || { bad=1; tail -5 $O/check_$w.log; }; done
for n in c_base_s0 c_p2p_s0 c_near_s0 c_fric_s0; do echo "$n DONE=$(cat $O/$n/DONE 2>/dev/null) $(tail -1 $O/$n/log.jsonl 2>/dev/null | cut -c1-230)"; [ -s $O/$n/DONE ] || bad=1; done
echo "TENCHECK_DONE bad=$bad $(date +%T)"; exit $bad
