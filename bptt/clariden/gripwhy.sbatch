#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
# tools/gripwhy.py on two default policies (RUNS, seeds 0 and 1) and one trained to grip lighter (LIGHTRUN), all under
# ROOT/runs: which of the pushes, the noise, the friction, the weight and the squeeze's steady part cost a lighter grip.
set -uo pipefail
R2=${ROOT:?}; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/${ENVSH:-env-cap28.sh}; OUT=$R2/runs/${OUTDIR:-gripwhy}; mkdir -p $OUT
set -- $RUNS; A=$R2/runs/$1; B=$R2/runs/$2; C=$R2/runs/${LIGHTRUN:?}
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo ${UENV_REPO:?} run pytorch/v2.9.1:v2 --view=default --"
H="1,1,1;0.5,1,1;0.25,1,1;0.12,1,1;1,0,0;0.5,0,0;0.25,0,0;0.12,0,0;0.25,1,0;0.25,0,1;0.12,1,0;0.12,0,1"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  G() { g=\$1; r=\$2; n=\$3; shift 3; CUDA_VISIBLE_DEVICES=\$g python tools/gripwhy.py \$r $OUT \$n \"\$@\" > $OUT/\$n.log 2>&1; echo \"\$n rc=\$? \$(date +%T)\"; }
  Q='--set task.delay_act=0 --set task.delay_obs=0 --set task.delay_obj=0 --set task.noise_obj_pos=0 --set task.noise_obj_rot=0'
  g=0; for x in s0:$A s1:$B; do s=\${x%%:*}; r=\${x#*:}
    G \$g \$r \${s}_hold --hold-variants '$H' &
    G \$((g+1)) \$r \${s}_part --play-variants '1,1,1,1;0.5,0.5,1,1;0.25,0.25,1,1;0.5,1,1,1;0.25,1,1,1;1,0.5,1,1;1,0.25,1,1' &
    G \$g \$r \${s}_push --play-variants '1,1,0,0;0.5,0.5,0,0;0.25,0.25,0,0;0.25,0.25,1,0;0.25,0.25,0,1' &
    G \$((g+1)) \$r \${s}_quiet \$Q --play-variants '1,1,1,1;0.5,0.5,1,1;0.25,0.25,1,1;1,1,0,0;0.5,0.5,0,0;0.25,0.25,0,0' &
    G \$g \$r \${s}_mu2 --set task.mu_tip=2 --set task.mu_rest=1 --play-variants '1,1,1,1;0.5,0.5,1,1;0.25,0.25,1,1' &
    G \$((g+1)) \$r \${s}_mass01 --set task.obj_mass_scale=0.1 --play-variants '1,1,1,1;0.5,0.5,1,1;0.25,0.25,1,1;0.25,1,1,1' &
    g=2; done
  G 0 $C r5_all --hold-variants '1,1,1;0.5,1,1;0.25,1,1;1,0,0;0.25,0,0' --play-variants '1,1,1,1;0.5,0.5,1,1;0.25,0.25,1,1;0.5,1,1,1' &
  wait" < /dev/null 2>&1 | grep -v skybox
echo "GRIPWHY_DONE $(date +%T)"
