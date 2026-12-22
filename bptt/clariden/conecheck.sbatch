#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Elliptic cone on m25 without the cooperative contact adjoint (DK_FOREST_CONTACT_COOP=0): the float64 check against
# MuJoCo C at impratio 1 and 3 (GPUs 0, 1) and 8 minutes of training, pyramidal and elliptic (GPUs 2, 3), for the speed.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m25d.sh
RUN=$R2/runs/conecheck; O=$RUN/p2pcheck-$SLURM_JOB_ID; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $SNAP/
ARMS=$(grep -v '^#' $CODE/bptt/clariden/conecheck_nm.txt)
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FOREST_CONTACT_COOP=0 && cd \$HP_CODE
  for i in 1 3; do g=\$((i/2)); (CUDA_VISIBLE_DEVICES=\$g DK_FP64=1 timeout 900 python tools/p2pcheck.py $O/elliptic_i\$i.json --cone elliptic --impratio \$i --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --cyl 1 --per 4 --steps 30 --invweight per_world_mass --grad 8 --grad_free --mjnative --tolfloor > $O/elliptic_i\$i.log 2>&1; echo \"p2pcheck elliptic i\$i rc=\$? \$(date +%T)\") & done
  (export DK_FP64=0; CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh > $RUN/train-$SLURM_JOB_ID.log 2>&1; echo \"train rc=\$? \$(date +%T)\") &
  wait" < /dev/null 2>&1 | grep -v skybox
for i in 1 3; do f=$O/elliptic_i$i.json; [ -f $f ] && python3 -c "
import json; r=json.load(open('$f')); print('CONECHECK elliptic i$i pass', r['verdict']['pass'], 'grad', r['verdict'].get('grad'), 'pos p99 %.2e m' % r['all']['pos'][1], 'hand pos p99 %.2e m' % (r['hand'] or {}).get('pos',[0,0])[1])" || { echo "CONECHECK elliptic i$i no result"; tail -3 $O/elliptic_i$i.log; }; done
for n in cc_pyr_i1_nocoop cc_ell_i1_nocoop; do python3 -c "
import json
L=[json.loads(l) for l in open('$RUN/$n/log.jsonl') if l.strip()]
a=L[min(3,len(L)-1)]; d=L[-1]; print('CONECHECK $n updates', d['update'], 'rate %.2f/s' % ((d['update']-a['update'])/max(1e-9,d['wall_s']-a['wall_s'])))" 2>&1 | tail -1; done
echo "CONECHECK_DONE $(date +%T)"
