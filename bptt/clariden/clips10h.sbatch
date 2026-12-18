#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# Replay clips of the 10-hour runs (runs/h10) for the bench page, first 20 s (1000 steps), one recording per GPU:
#   def, noisy: h10_def_s0 and h10_noisy_s0 on the evaluator's 256 starts (seed 1), all 256 kept for the 20 s score
#     (stat56.py), the first 20 exported (the same starts as the older clips);
#   fail_def, fail_noisy: h10_def_s1 and h10_noisy_s0 on liftfail's 2,400 starts (seed 1), only the worlds that never
#     lifted the tool there (runs/h10_lift), to watch the two kinds of failure.
# CODE: the code copy (R3/codes/<commit> of main). Outputs runs/h10_clips/<name>/{rec,replay}.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; O=$R3/runs/h10_clips; mkdir -p $O
STAT=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/code-n2/bptt/tools/stat56.py
FD="123 270 362 699 872 1060 1484 2120"
FN="86 362 698 1126 1418 1421 1445 1546 1595 1650 1717 1866 1974 1978 2084"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  one() {  # gpu name run envs picks...
    g=\$1 n=\$2 r=\$3 e=\$4; shift 4
    CUDA_VISIBLE_DEVICES=\$g python tools/record.py rollout $R3/runs/h10/\$r $O/\$n/rec --envs \$e --seed 1 --steps 1000 --pick \$@ &&
    if [ \$e = 256 ]; then python $STAT x $O/\$n/rec 2>&1 | tail -12; python - $O/\$n/rec $O/\$n/rep20 <<'P'
import json, shutil, sys
from pathlib import Path
import numpy as np
rec, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
z = np.load(rec / 'record.npz'); m = json.loads((rec / 'record.json').read_text())
np.savez_compressed(out / 'record.npz', **{k: (z[k][:20] if k in ('kpts_e', 'env') else z[k] if k == 'kpts' else z[k][:, :20]) for k in z.files})
m['episodes'] = m['episodes'][:20]; (out / 'record.json').write_text(json.dumps(m))
for f in ['model.mjb', 'model_vis.mjb'] + [f'model_e{k}.mjb' for k in range(20)]: shutil.copy(rec / f, out / f)
P
      python tools/record.py export $O/\$n/rep20 | tail -2
    else python tools/record.py export $O/\$n/rec | tail -2; fi
  }
  one 0 def h10_def_s0 256 \$(seq -s ' ' 0 255) > $O/def.log 2>&1 &
  one 1 noisy h10_noisy_s0 256 \$(seq -s ' ' 0 255) > $O/noisy.log 2>&1 &
  one 2 fail_def h10_def_s1 2400 $FD > $O/fail_def.log 2>&1 &
  one 3 fail_noisy h10_noisy_s0 2400 $FN > $O/fail_noisy.log 2>&1 &
  wait" < /dev/null 2>&1 | grep -v skybox
for n in def noisy fail_def fail_noisy; do echo "== $n"; grep -v skybox $O/$n.log | tail -16; done
echo "CLIPS10H_DONE $(date +%T)"
