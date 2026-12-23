#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs3/%x-%j.out
# grip3 scoring the storage outage cut off: every arm at the 6.67 ms training step (rattle_final_train_step.json), and
# the two baselines at their 18,000-update checkpoint (rattle_eq18k*.json), near the r0 arms' ~17,300 final updates.
set -uo pipefail
R2=${ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-m28d.sh}
RUN=$R2/runs/grip3
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:-/iopsstor/scratch/cscs/wkim/.uenv-images} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  R() { CUDA_VISIBLE_DEVICES=\$1 python tools/rattle.py $RUN/\$2 $RUN/\$2 \$3 --repeat 2 \${@:4} > $RUN/\$2/rattle_\$3.log 2>&1; echo \"scored \$2 \$3 rc=\$? \$(date +%T)\"; }
  ( R 0 g3_base_s0 final_train_step --set task.play_timestep=0; R 0 g3_base_s0 eq18k --update 18000
    R 0 g3_base_s0 eq18k_train_step --update 18000 --set task.play_timestep=0 ) &
  ( R 1 g3_base_s1 final_train_step --set task.play_timestep=0; R 1 g3_base_s1 eq18k --update 18000
    R 1 g3_base_s1 eq18k_train_step --update 18000 --set task.play_timestep=0 ) &
  ( for a in g3_r5w4_s0 g3_r10w4_s0 g3_r20w4_s0; do R 2 \$a final_train_step --set task.play_timestep=0; done ) &
  ( for a in g3_r5w8_s0 g3_r10w8_s0 g3_r20w8_s0; do R 3 \$a final_train_step --set task.play_timestep=0; done ) &
  wait" < /dev/null 2>&1 | grep -v skybox
echo "SCORE_DONE $(date +%T)"
