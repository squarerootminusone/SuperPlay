#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# tools/contactparams.py: the contact parameters the engine gives fingertip-tool, hand-tool and table-tool pairs, for the
# 10 h default's config, with fingertip friction 1.5, Play2Perfect's friction, a softer tool contact and condim 4.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; D=$R3/runs/h10/h10_def_s0
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 && cd \$HP_CODE
  python tools/contactparams.py $D
  python tools/contactparams.py $D --set task.mu_rest=1 task.mu_tip=1.5
  python tools/contactparams.py $D --set task.mu_rest=0.5 task.mu_tip=1.0
  python tools/contactparams.py $D --set task.obj_solref=0.04,1
  python tools/contactparams.py $D --set task.obj_condim=4" < /dev/null 2>&1 | grep -a -e CONTACTPARAMS -e Error -e Traceback
echo "CP_DONE $(date +%T)"
