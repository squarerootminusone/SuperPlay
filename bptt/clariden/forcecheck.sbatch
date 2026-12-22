#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/forcecheck.py on the default (reach_to=surface, w_ftrack, grip_ctrl, contact_cut), on the learner copy NablaPO-asm.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-asm.sh && export DK_FP64=0 && cd \$HP_CODE &&
  python -c 'import nablapo; print(nablapo.__file__)' && grep -c 'contact_cut\|anchor' \$(python -c 'import nablapo,os; print(os.path.dirname(nablapo.__file__))')/core/*.py | grep -v ':0' | head -3;
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python tools/forcecheck.py configs/p2p_tools.toml" < /dev/null 2>&1 | grep -v skybox | tail -12
