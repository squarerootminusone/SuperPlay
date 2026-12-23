#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# tools/gripneed.py on two default policies (RUNS, seeds 0 and 1, under ROOT/runs): the squeeze scaled down at the play step,
# the training step (default and soft contact) and 1 ms, and at a tenth and ten times every tool's mass. Three per GPU.
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}; OUT=$R2/runs/${OUTDIR:-gripneed}; mkdir -p $OUT
set -- $RUNS; A=$R2/runs/$1; B=$R2/runs/$2
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  G() { g=\$1; r=\$2; n=\$3; shift 3; CUDA_VISIBLE_DEVICES=\$g python tools/gripneed.py \$r $OUT \$n \"\$@\" > $OUT/\$n.log 2>&1; echo \"\$n rc=\$? \$(date +%T)\"; }
  SOFT='--set task.play_timestep=0 --set task.obj_solimp=0,0.97,0.001,0.5,2 --set task.obj_solref=0.02,1 --set task.obj_solmix=10000'
  G 0 $A s0_p333 & G 1 $B s1_p333 & G 2 $A s0_t667 --set task.play_timestep=0 & G 3 $B s1_t667 --set task.play_timestep=0 &
  G 2 $A s0_p100 --set task.play_timestep=0.001 & G 3 $B s1_p100 --set task.play_timestep=0.001 &
  G 0 $A s0_soft667 \$SOFT --play-scales 1 0.25 & G 1 $B s1_soft667 \$SOFT --play-scales 1 0.25 &
  G 0 $A s0_mass01 --set task.obj_mass_scale=0.1 --play-scales 1 & G 1 $B s1_mass01 --set task.obj_mass_scale=0.1 --play-scales 1 &
  G 2 $A s0_mass10 --set task.obj_mass_scale=10 --play-scales 1 & G 3 $B s1_mass10 --set task.obj_mass_scale=10 --play-scales 1 &
  wait" < /dev/null 2>&1 | grep -v skybox
echo "GRIPNEED_DONE $(date +%T)"
