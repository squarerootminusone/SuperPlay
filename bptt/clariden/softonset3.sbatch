#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Soft contact onset against the grasp rattle (20 Dec): the tool's contacts with its own solimp (priority 1, as
# task.obj_solimp sets) ramping from d0 = 0 over 1, 2 or 5 mm of penetration. (a) tools/kinkcause.py, MuJoCo C on the
# CPUs, three held windows of the brush clip; (b) tools/rattle.py on the six policies (two 60 min, four 10 h), every
# tool from 2 starts, at 6.67 ms and the 2 mm ramp also at the 3.33 ms play step. Outputs runs/softonset.
set -uo pipefail
# round 3: rounds 1-2 gave the tool priority, which also hands it the friction (0.5 for the fingertips' 1.0); here
# solmix 1e4 (task.obj_solmix) instead: hand-tool pairs take the tool's solref/solimp, friction stays the larger.
# sm = the default pairs' own values that way (control: only tool-table contacts change); s0_W = the onset over W mm.
OUTDIR=softonset3; TAB='base sm s0_1 s0_2 s0_5 dt3 s0_2_dt3'
KCV='base sm smsi0_1 smsi0_2 smsi0_5 dt3.333333 smsi0_2+dt3.333333'
X=task.obj_solref=0.0125,1+task.obj_solmix=10000
RATTLE_SETS="sm:task.obj_solimp=0.7,0.97,0.00055,0.5,2+$X s0_1:task.obj_solimp=0,0.97,0.001,0.5,2+$X s0_2:task.obj_solimp=0,0.97,0.002,0.5,2+$X s0_5:task.obj_solimp=0,0.97,0.005,0.5,2+$X s0_2_dt3:task.obj_solimp=0,0.97,0.002,0.5,2+$X+task.play_timestep=0.0033333333333333335"
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; O=$R2/runs/${OUTDIR:-softonset}; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  KC_VARIANTS=\"${KCV:-base pri si0_1 si0_2 si0_5 si0p5_2 si0_2+imp1 dt3.333333 si0_2+dt3.333333 si0_5+dt3.333333}\" python tools/kinkcause.py $R2/runs/clips/nl10_clean_s0/type 0 50 100 400 700" < /dev/null > $O/kinkcause.log 2>&1 &
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  R() { g=\$1; shift; for rr in \"\$@\"; do run=\${rr##*/}; mkdir -p $O/\$run; cp $R2/runs/rattle4/\$run/rattle_base.json $R2/runs/rattle4/\$run/rattle_dt3.json $O/\$run/ 2>/dev/null
        for spec in \$A; do name=\${spec%%:*}; sets=\${spec#*:}; a=''; for s in \${sets//+/ }; do a=\"\$a --set \$s\"; done
          CUDA_VISIBLE_DEVICES=\$g python tools/rattle.py $R2/runs/\$rr $O/\$run \$name --repeat 2 \$a > $O/\$run/\$name.log 2>&1; done; done; }
  A=\"${RATTLE_SETS:-pri:task.obj_solimp=0.9,0.95,0.001,0.5,2 si0_1:task.obj_solimp=0,0.95,0.001,0.5,2 si0_2:task.obj_solimp=0,0.95,0.002,0.5,2 si0_5:task.obj_solimp=0,0.95,0.005,0.5,2 si0_2_dt3:task.obj_solimp=0,0.95,0.002,0.5,2+task.play_timestep=0.0033333333333333335}\"
  R 0 kinkfix/kf2_base_s0 kinkfix/kf2_base_s1 & R 1 absabl/nl10_clean_s0 absabl/nl10_clean_s1 & R 2 absabl/nl10_noisy_s0 & R 3 absabl/nl10_noisy_s1 & wait" < /dev/null 2>&1 | grep -v skybox
wait
echo "== kinkcause (MuJoCo C, brush, 3 held windows)"; grep -av -i warn $O/kinkcause.log | tail -24 | cut -c1-260
for run in kf2_base_s0 kf2_base_s1 nl10_clean_s0 nl10_clean_s1 nl10_noisy_s0 nl10_noisy_s1; do echo "== $run"; (cd $O/$run && python3 $R2/ana/rattletab.py ${TAB:-base pri si0_1 si0_2 si0_5 dt3 si0_2_dt3}); done
echo "SOFTONSET_DONE $(date +%T)"
